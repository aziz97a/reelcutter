"""Stage 1 - download the video, its metadata and the YouTube heatmap.

Uses yt-dlp's Python API for URLs and accepts a local video file path instead
of a URL (no copy is made; the original file is referenced in ``source.json``).

Cache layout for a video::

    work/<video_id>/
        source.json     # where the video came from (url + original url, or local path)
        info.json       # trimmed metadata (id, title, duration, width, height, ...)
        heatmap.json    # list of {start_time, end_time, value} or null when absent
        source.mp4      # downloaded media (URL sources only)
"""

from __future__ import annotations

from .progress import report

import hashlib
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .config import Config
from .utils import (
    StageError,
    ffprobe_info,
    fmt_bytes,
    fmt_time,
    get_logger,
    now_iso,
    read_json,
    sanitize_filename,
    write_json,
)

#: File extensions treated as a source video.
VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".ts", ".flv", ".mpg", ".mpeg", ".wmv"}


@dataclass
class DownloadResult:
    """Outcome of the download stage."""

    video_id: str
    work_dir: Path
    video_path: Path
    info: dict[str, Any]
    heatmap: list[dict[str, float]] | None
    downloaded: bool = False  # media was fetched/registered in this run
    cached: bool = False  # result was loaded from disk without network access


# --------------------------------------------------------------------------- #
# Paths & small helpers
# --------------------------------------------------------------------------- #
def is_url(source: str) -> bool:
    """Return True when ``source`` looks like an http(s) URL."""
    text = (source or "").strip()
    return bool(re.match(r"^https?://", text, re.IGNORECASE)) or text.lower().startswith("www.")


def source_json_path(work_dir: Path) -> Path:
    """Path of ``source.json`` inside a work directory."""
    return Path(work_dir) / "source.json"


def info_json_path(work_dir: Path) -> Path:
    """Path of ``info.json`` inside a work directory."""
    return Path(work_dir) / "info.json"


def heatmap_json_path(work_dir: Path) -> Path:
    """Path of ``heatmap.json`` inside a work directory."""
    return Path(work_dir) / "heatmap.json"


def local_video_id(path: Path) -> str:
    """Build a stable, filesystem-safe video id for a local file.

    The id combines a sanitised file stem with a short hash of the absolute
    path, so the same file always maps to the same cache directory.
    """
    resolved = str(Path(path).resolve()).lower()
    digest = hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:8]
    stem = re.sub(r"\s+", "_", sanitize_filename(Path(path).stem, 40, "video").strip())
    return f"{stem}_{digest}"


def normalize_heatmap(raw: Any) -> list[dict[str, float]] | None:
    """Validate and normalise yt-dlp's ``heatmap`` list.

    Accepts a list of mappings with ``start_time``, ``end_time`` and ``value``.
    Returns a sorted list of clean dicts, or ``None`` when nothing usable is
    present (the caller then stores ``null`` in ``heatmap.json``).
    """
    if not raw or not isinstance(raw, (list, tuple)):
        return None
    cleaned: list[dict[str, float]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item.get("start_time"))
            end = float(item.get("end_time"))
            value = float(item.get("value"))
        except (TypeError, ValueError):
            continue
        if end <= start or value < 0:
            continue
        cleaned.append({"start_time": start, "end_time": end, "value": value})
    if not cleaned:
        return None
    cleaned.sort(key=lambda item: item["start_time"])
    return cleaned


def _find_source_video(work_dir: Path) -> Path | None:
    """Find the downloaded media file (``source.<ext>``) in a work directory."""
    candidates = [
        p for p in Path(work_dir).glob("source.*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ]
    if not candidates:
        return None
    # Prefer mp4, then the largest file.
    candidates.sort(key=lambda p: (p.suffix.lower() != ".mp4", -p.stat().st_size))
    return candidates[0]


def _cleanup_source_media(work_dir: Path) -> None:
    """Remove previously downloaded media and yt-dlp temp files (used by --force)."""
    temp_exts = {".part", ".ytdl", ".tmp"}
    for path in Path(work_dir).iterdir():
        if not path.is_file() or not path.name.startswith("source."):
            continue
        if path.suffix.lower() in VIDEO_EXTS or path.suffix.lower() in temp_exts:
            try:
                path.unlink()
            except OSError:
                pass


# --------------------------------------------------------------------------- #
# yt-dlp wrappers
# --------------------------------------------------------------------------- #
def _download_hint(message: str) -> str:
    """Turn a yt-dlp error message into an actionable hint."""
    low = message.lower()
    if "sign in" in low or "bot" in low or "cookies" in low:
        return (
            "YouTube asked for a signed-in session. Set download.cookies_from_browser: chrome "
            "(or firefox/edge) in config.yaml, or download.cookies_file, then retry. "
            "As a quick alternative pass a local video file instead of the URL."
        )
    if "not available" in low or "private" in low or "removed" in low:
        return "Check that the URL opens in a browser without logging in, or use a local video file."
    if "format" in low:
        return "Set download.format back to null in config.yaml, or update yt-dlp: pip install -U yt-dlp"
    if "timed out" in low or "connection" in low or "network" in low or "resolve" in low:
        return "Check your internet connection and retry; finished stages are cached, so resuming is safe."
    return "Update yt-dlp (pip install -U yt-dlp) and check the URL; or pass a local video file instead."


def _parse_browser_spec(spec: str) -> tuple[str, str | None, None, None]:
    """Parse ``"chrome"`` or ``"chrome:Default"`` into yt-dlp's cookies tuple."""
    parts = [part.strip() for part in str(spec).split(":", 1)]
    browser = parts[0]
    profile = parts[1] if len(parts) > 1 and parts[1] else None
    return (browser, profile, None, None)


def _ytdlp_base_opts(cfg: Config, logger: logging.Logger) -> dict[str, Any]:
    """Common yt-dlp options (quiet, cookies, verbose logging in debug mode)."""
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "noprogress": True,
        "socket_timeout": 30,
    }
    browser = cfg.get("download.cookies_from_browser")
    if browser:
        opts["cookiesfrombrowser"] = _parse_browser_spec(str(browser))
    cookies_file = cfg.get("download.cookies_file")
    if cookies_file:
        cpath = Path(str(cookies_file)).expanduser()
        if not cpath.is_file():
            raise StageError(
                "download",
                f"download.cookies_file does not exist: {cpath}",
                hint="Fix the path in config.yaml or set download.cookies_file to null.",
            )
        opts["cookiefile"] = str(cpath)
    if logger.isEnabledFor(logging.DEBUG):
        opts["verbose"] = True
        opts["logger"] = logging.getLogger("reelcutter.ytdlp")
    return opts


def _extract_info(url: str, cfg: Config, logger: logging.Logger) -> dict[str, Any]:
    """Fetch metadata (and the heatmap) for a URL without downloading media."""
    import yt_dlp

    opts = _ytdlp_base_opts(cfg, logger)
    opts["skip_download"] = True
    logger.debug("yt-dlp: extracting info for %s", url)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as exc:
        text = str(exc)
        raise StageError("download", f"yt-dlp could not read the URL: {text}", hint=_download_hint(text)) from exc
    except OSError as exc:
        raise StageError("download", f"Network error while reading the URL: {exc}", hint=_download_hint(str(exc))) from exc
    if not isinstance(info, dict):
        raise StageError("download", "yt-dlp returned no information for this URL.", hint=_download_hint("not available"))
    if info.get("_type") in ("playlist", "multi_video"):
        entries = [entry for entry in (info.get("entries") or []) if isinstance(entry, dict)]
        if not entries:
            raise StageError("download", "The URL is a playlist without playable videos.", hint="Pass a single video URL.")
        info = entries[0]
    return info


def _make_progress_hook(logger: logging.Logger, title: str) -> Callable[[dict[str, Any]], None]:
    """Create a yt-dlp progress hook that logs roughly every 25% (and every 20 s)."""
    state = {"bucket": -1, "last": 0.0, "announced": False}

    def hook(data: dict[str, Any]) -> None:
        status = data.get("status")
        now = time.monotonic()
        if status == "downloading":
            total = data.get("total_bytes") or data.get("total_bytes_estimate")
            done = data.get("downloaded_bytes") or 0
            if data.get("fragment_count") and data.get("fragment_index"):
                report(data["fragment_index"], data["fragment_count"])
            elif total:
                report(done, float(total))
            if not total:
                if not state["announced"]:
                    state["announced"] = True
                    logger.info("Downloading '%s' ...", title)
                return
            pct = min(100.0, done / float(total) * 100.0)
            bucket = int(pct // 25)
            if bucket > state["bucket"] or (now - state["last"] >= 20 and pct < 100):
                state["bucket"] = bucket
                state["last"] = now
                state["announced"] = True
                speed = data.get("speed")
                speed_txt = f"{fmt_bytes(speed)}/s" if speed else "?"
                eta = data.get("eta")
                eta_txt = fmt_time(eta) if isinstance(eta, (int, float)) else "?"
                logger.info(
                    "Downloading '%s': %3d%% (%s / %s, %s, ETA %s)",
                    title,
                    int(pct),
                    fmt_bytes(done),
                    fmt_bytes(total),
                    speed_txt,
                    eta_txt,
                )
        elif status == "finished":
            logger.info("Download stream finished; merging with FFmpeg if needed...")

    return hook


def _download_video(url: str, work_dir: Path, cfg: Config, logger: logging.Logger, title: str) -> dict[str, Any] | None:
    """Download the best video (<= max height) + audio into ``work_dir/source.mp4``.

    Returns yt-dlp's info dict when available (it may contain the heatmap).
    """
    import yt_dlp

    opts = _ytdlp_base_opts(cfg, logger)
    custom_format = cfg.get("download.format")
    max_height = int(cfg.get("download.max_height", 1080) or 0)
    if custom_format:
        fmt = str(custom_format)
    elif max_height > 0:
        # Best video up to max_height + best audio; vertical videos taller than
        # max_height (e.g. 1080x1920 Shorts) fall through to the uncapped branch.
        fmt = (
            f"bv*[height<={max_height}]+ba/b[height<={max_height}]/bv*+ba/b"
        )
    else:
        fmt = "bv*+ba/b"
    opts.update(
        {
            "format": fmt,
            "outtmpl": {"default": str(Path(work_dir) / "source.%(ext)s")},
            "merge_output_format": "mp4",
            "windowsfilenames": True,
            "overwrites": True,
            "retries": 5,
            "fragment_retries": 5,
            "concurrent_fragment_downloads": 4,
            "progress_hooks": [_make_progress_hook(logger, title)],
        }
    )
    if not custom_format:
        opts["format_sort"] = ["res", "ext"]
    logger.debug("yt-dlp: downloading with format selector %r", fmt)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as exc:
        text = str(exc)
        raise StageError("download", f"yt-dlp failed to download the video: {text}", hint=_download_hint(text)) from exc
    except OSError as exc:
        raise StageError("download", f"Network error while downloading: {exc}", hint=_download_hint(str(exc))) from exc
    return info if isinstance(info, dict) else None


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
def _build_info(
    raw: dict[str, Any] | None,
    video_id: str,
    title: str,
    media: dict[str, Any],
    heatmap: list[dict[str, float]] | None,
    url: str | None,
) -> dict[str, Any]:
    """Build the trimmed ``info.json`` payload."""
    raw = raw or {}
    duration = media.get("duration") or raw.get("duration")
    try:
        duration_val = round(float(duration), 3) if duration is not None else None
    except (TypeError, ValueError):
        duration_val = None
    description = str(raw.get("description") or "")
    info: dict[str, Any] = {
        "id": video_id,
        "title": title,
        "duration": duration_val,
        "width": media.get("width") or raw.get("width"),
        "height": media.get("height") or raw.get("height"),
        "fps": media.get("fps") or raw.get("fps"),
        "video_codec": media.get("video_codec"),
        "audio_codec": media.get("audio_codec"),
        "has_audio": media.get("has_audio"),
        "size_bytes": media.get("size_bytes") or 0,
        "uploader": raw.get("uploader") or raw.get("channel"),
        "upload_date": raw.get("upload_date"),
        "webpage_url": raw.get("webpage_url") or url,
        "view_count": raw.get("view_count"),
        "description": description[:1500],
        "heatmap_available": bool(heatmap),
        "source_type": "url" if url else "local",
        "saved_at": now_iso(),
    }
    return info


def _save_metadata(work_dir: Path, info: dict[str, Any], heatmap: list[dict[str, float]] | None) -> None:
    """Write ``info.json`` and ``heatmap.json`` (null when there is no heatmap)."""
    write_json(info_json_path(work_dir), info)
    write_json(heatmap_json_path(work_dir), heatmap)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def download(source: str, cfg: Config, *, force: bool = False, logger: logging.Logger | None = None) -> DownloadResult:
    """Download a video by URL, or register a local file, with per-video caching.

    Args:
        source: YouTube (or other yt-dlp supported) URL, or a path to a local video file.
        cfg: Effective configuration.
        force: If True, re-download URL sources and rewrite metadata.
        logger: Optional logger.

    Raises:
        StageError: On network errors, missing local files or yt-dlp failures.
    """
    logger = logger or get_logger()
    text = (source or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    if not text:
        raise StageError(
            "download",
            "No URL or file path was given.",
            hint='Example: python main.py download "https://www.youtube.com/watch?v=..."',
        )
    if is_url(text):
        return _download_url(text, cfg, force=force, logger=logger)
    return _register_local(text, cfg, force=force, logger=logger)


def _download_url(url: str, cfg: Config, *, force: bool, logger: logging.Logger) -> DownloadResult:
    """Download (or reuse) a URL source."""
    root = cfg.work_dir
    root.mkdir(parents=True, exist_ok=True)
    logger.info("Reading video info from %s ...", url)
    probe = _extract_info(url, cfg, logger)
    video_id = sanitize_filename(str(probe.get("id") or "video"), 60, "video")
    title = re.sub(r"\s+", " ", str(probe.get("title") or video_id)).strip() or video_id
    work_dir = root / video_id
    work_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        source_json_path(work_dir),
        {"type": "url", "url": url, "video_id": video_id, "title": title, "saved_at": now_iso()},
    )

    existing = _find_source_video(work_dir)
    if existing is not None and not force:
        heatmap = normalize_heatmap(probe.get("heatmap"))
        if heatmap is None and heatmap_json_path(work_dir).is_file():
            heatmap = normalize_heatmap(read_json(heatmap_json_path(work_dir)))
        media = ffprobe_info(existing, stage="download")
        info = _build_info(probe, video_id, title, media, heatmap, url)
        _save_metadata(work_dir, info, heatmap)
        logger.info(
            "Using cached download: %s (%s, %sx%s, %s)",
            existing,
            fmt_time(media.get("duration")),
            media.get("width") or "?",
            media.get("height") or "?",
            fmt_bytes(existing.stat().st_size),
        )
        return DownloadResult(video_id, work_dir, existing, info, heatmap, downloaded=False, cached=True)

    _cleanup_source_media(work_dir)
    logger.info("Downloading '%s' (video id: %s) ...", title, video_id)
    started = time.monotonic()
    info_down = _download_video(url, work_dir, cfg, logger, title)
    video_path = _find_source_video(work_dir)
    if video_path is None:
        raise StageError(
            "download",
            f"yt-dlp finished but no video file was found in {work_dir}.",
            hint="Re-run with --verbose to inspect yt-dlp output; try setting download.format to null in config.yaml.",
        )
    media = ffprobe_info(video_path, stage="download")
    heatmap = normalize_heatmap((info_down or {}).get("heatmap")) or normalize_heatmap(probe.get("heatmap"))
    info = _build_info(info_down or probe, video_id, title, media, heatmap, url)
    _save_metadata(work_dir, info, heatmap)
    elapsed = time.monotonic() - started
    logger.info(
        "Downloaded '%s' in %.1f s: %sx%s, %s, %s -> %s",
        title,
        elapsed,
        info.get("width") or "?",
        info.get("height") or "?",
        fmt_time(info.get("duration")),
        fmt_bytes(video_path.stat().st_size),
        video_path,
    )
    if heatmap is None:
        logger.info("No heatmap available for this video (heatmap.json = null); the heatmap signal will be skipped.")
    else:
        logger.info("Heatmap saved: %d points -> %s", len(heatmap), heatmap_json_path(work_dir))
    return DownloadResult(video_id, work_dir, video_path, info, heatmap, downloaded=True, cached=False)


def _register_local(source: str, cfg: Config, *, force: bool, logger: logging.Logger) -> DownloadResult:
    """Register a local video file as a source (no copying)."""
    path = Path(source).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path)
    try:
        path = path.resolve()
    except OSError:
        pass
    if not path.is_file():
        raise StageError(
            "download",
            f"Local video file not found: {path}",
            hint='Check the path (put paths with spaces in quotes), or pass a YouTube URL instead.',
        )
    if path.suffix.lower() not in VIDEO_EXTS:
        logger.warning("Unusual video extension '%s' - trying anyway.", path.suffix or "(none)")
    video_id = local_video_id(path)
    work_dir = cfg.work_dir / video_id
    work_dir.mkdir(parents=True, exist_ok=True)
    title = re.sub(r"\s+", " ", path.stem).strip() or video_id
    logger.info("Probing local file %s ...", path)
    media = ffprobe_info(path, stage="download")
    if not media.get("has_video"):
        raise StageError("download", f"No video stream found in {path}.", hint="Pass a video file (with a picture), not an audio file.")
    if not media.get("has_audio"):
        logger.warning("No audio stream found in %s; transcription will produce an empty transcript.", path)
    heatmap = None
    if heatmap_json_path(work_dir).is_file() and not force:
        heatmap = normalize_heatmap(read_json(heatmap_json_path(work_dir)))
    info = _build_info({}, video_id, title, media, heatmap, None)
    info["local_path"] = str(path)
    write_json(
        source_json_path(work_dir),
        {"type": "local", "local_path": str(path), "video_id": video_id, "title": title, "saved_at": now_iso()},
    )
    _save_metadata(work_dir, info, heatmap)
    logger.info(
        "Local source ready: '%s' (%sx%s, %s, %s) -> work id %s",
        title,
        info.get("width") or "?",
        info.get("height") or "?",
        fmt_time(info.get("duration")),
        fmt_bytes(path.stat().st_size),
        video_id,
    )
    return DownloadResult(video_id, work_dir, path, info, heatmap, downloaded=True, cached=False)


def load_download(work_dir: Path) -> DownloadResult:
    """Load a cached download (``info.json``, ``heatmap.json``, media path) from disk.

    Raises:
        StageError: If the work directory has no download metadata or the media is missing.
    """
    work_dir = Path(work_dir)
    info_path = info_json_path(work_dir)
    if not info_path.is_file():
        raise StageError(
            "download",
            f"No cached download in {work_dir} (missing info.json).",
            hint='Run the download stage first: python main.py download "<url_or_file>"',
        )
    info = read_json(info_path)
    heatmap = None
    if heatmap_json_path(work_dir).is_file():
        try:
            heatmap = normalize_heatmap(read_json(heatmap_json_path(work_dir)))
        except (OSError, ValueError):
            heatmap = None

    source_path = source_json_path(work_dir)
    source = read_json(source_path) if source_path.is_file() else {}
    source_type = source.get("type") or info.get("source_type") or "url"
    if source_type == "local":
        local = source.get("local_path") or info.get("local_path")
        video_path = Path(local) if local else None
        if video_path is None or not video_path.is_file():
            raise StageError(
                "download",
                f"The local source file is no longer available: {video_path}",
                hint='Re-register it with: python main.py download "<path_to_video>"',
            )
    else:
        found = _find_source_video(work_dir)
        if found is None:
            raise StageError(
                "download",
                f"Downloaded video file is missing in {work_dir}.",
                hint='Re-download with: python main.py download "<url>" --force',
            )
        video_path = found
    video_id = str(info.get("id") or work_dir.name)
    return DownloadResult(video_id, work_dir, video_path, info, heatmap, downloaded=False, cached=True)


def resolve_target(target: str, cfg: Config, *, force: bool = False, logger: logging.Logger | None = None) -> DownloadResult:
    """Resolve a stage-command argument to a cached download.

    ``target`` may be:

    * a work directory name (``<video_id>``) or a path to a work directory
    * a URL (downloaded if not cached yet)
    * a path to a local video file (registered if not cached yet)
    """
    logger = logger or get_logger()
    text = (target or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    if not text:
        raise StageError("download", "No video id, URL or file path was given.")

    direct = cfg.work_dir / text
    if (direct / "info.json").is_file():
        return load_download(direct)
    as_path = Path(text).expanduser()
    if as_path.is_dir() and (as_path / "info.json").is_file():
        return load_download(as_path)
    return download(text, cfg, force=force, logger=logger)
