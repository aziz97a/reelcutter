"""Stage 9 - encode the reframed 9:16 clips into the final output files.

Reads ``reframes.json`` from the reframe stage and encodes every reframed
clip (``reframed/clip_NNN.mp4``) to
``output/<sanitised video title>/<index>_<sanitised clip title>.mp4`` (file
names are sanitised for Windows).

* ``render.encoder = auto``: try ``h264_nvenc`` and fall back to ``libx264``
  automatically when NVENC fails.
* ``render.encoder = nvenc``: NVENC only (an NVENC failure is a stage error).
* ``render.encoder = libx264``: CPU encoding only.

NVENC uses ``-preset p5 -rc vbr -cq 23 -b:v 0``; libx264 uses
``-preset veryfast -crf 21``. Audio is AAC 128k, pixel format ``yuv420p`` and
``+faststart`` is enabled for streaming. Every value comes from the
``render`` section of the config.

The clips are already in 9:16 framing (1080x1920 by default) from the
reframe stage; burned-in captions and the optional hook title overlay are
applied with libass. ``renders.json`` records what was rendered so a
re-run skips unchanged clips unless ``--force`` is given; the input
fingerprint is the reframed clip, so reframing a clip invalidates its render.
"""

from __future__ import annotations

from .progress import report

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from .captions import prepare_overlays
from .config import Config
from .reframe import reframes_path
from .utils import (
    StageError,
    console,
    ffprobe_info,
    file_signature,
    get_logger,
    now_iso,
    read_json,
    run_ffmpeg,
    sanitize_filename,
    write_json,
)

#: Name of the render manifest inside a work directory.
RENDERS_FILE = "renders.json"
#: Concrete H.264 encoders used by this stage.
NVENC_CODEC = "h264_nvenc"
X264_CODEC = "libx264"
#: Accepted values for ``render.encoder``.
ENCODERS = ("auto", "nvenc", "libx264")


@dataclass
class RenderResult:
    """Outcome of the render stage."""

    data: dict[str, Any]  # payload written to renders.json
    path: Path  # renders.json
    outputs: list[Path]  # final mp4 files for the current approved clips
    output_dir: Path  # output/<video_title>/
    rendered: int = 0  # clips encoded in this run
    reused: int = 0  # clips reused from cache in this run
    removed: int = 0  # stale output files removed in this run

    @property
    def encoder(self) -> str:
        """Encoder label stored in the manifest (``h264_nvenc``, ``libx264``, ``mixed``)."""
        return str((self.data.get("stats") or {}).get("encoder") or "?")

    @property
    def cached(self) -> bool:
        """True when every clip was reused from a previous run."""
        return self.rendered == 0 and self.reused > 0


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def renders_path(work_dir: Path) -> Path:
    """Path of ``renders.json`` inside a work directory."""
    return Path(work_dir) / RENDERS_FILE


# --------------------------------------------------------------------------- #
# Settings & pure helpers
# --------------------------------------------------------------------------- #
def _as_int_setting(value: Any, key: str, low: int, high: int) -> int:
    """Convert a config value to an int inside ``[low, high]`` or raise a config error."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise StageError("config", f"Setting '{key}' must be a number (got {value!r}).") from exc
    if not number.is_integer() or not low <= number <= high:
        raise StageError("config", f"Setting '{key}' must be an integer between {low} and {high} (got {value!r}).")
    return int(number)


def render_settings(cfg: Config) -> dict[str, Any]:
    """Return the validated final-encode settings from the ``render`` config section."""
    raw_encoder = str(cfg.get("render.encoder", "auto")).strip().lower()
    if raw_encoder not in ENCODERS:
        raise StageError(
            "config",
            f"Invalid render.encoder '{cfg.get('render.encoder')}'. Valid values: {', '.join(ENCODERS)}.",
            hint="Set render.encoder to auto, nvenc or libx264 in config.yaml (or pass --encoder).",
        )
    nvenc_preset = str(cfg.get("render.nvenc_preset", "p5")).strip()
    x264_preset = str(cfg.get("render.x264_preset", "veryfast")).strip()
    audio_bitrate = str(cfg.get("render.audio_bitrate", "128k")).strip()
    if not nvenc_preset or not x264_preset:
        raise StageError("config", "render.nvenc_preset and render.x264_preset must not be empty.")
    if not audio_bitrate:
        raise StageError("config", "render.audio_bitrate must not be empty.")
    return {
        "encoder": raw_encoder,
        "nvenc_preset": nvenc_preset,
        "nvenc_cq": _as_int_setting(cfg.get("render.nvenc_cq", 23), "render.nvenc_cq", 0, 51),
        "x264_preset": x264_preset,
        "x264_crf": _as_int_setting(cfg.get("render.x264_crf", 21), "render.x264_crf", 0, 51),
        "audio_bitrate": audio_bitrate,
    }


def video_folder_name(title: str, video_id: str) -> str:
    """Sanitised folder name under ``output_dir`` for a video title."""
    fallback = sanitize_filename(str(video_id or "video"), max_length=40, fallback="video")
    name = sanitize_filename(str(title or ""), max_length=80, fallback=fallback)
    if len(video_id) > 40:
        # Local IDs end in the path hash, preserve it when shortening.
        fallback = sanitize_filename(video_id[-40:], max_length=40, fallback="video")
    return f"{name} [{fallback}]"


def output_filename(index: int, title: str) -> str:
    """Final reel file name: ``<index>_<sanitised clip title>.mp4``."""
    clean = sanitize_filename(str(title or ""), max_length=60, fallback=f"clip_{int(index)}")
    return f"{int(index)}_{clean}.mp4"


def build_encode_args(
    input_path: Path,
    output_path: Path,
    *,
    codec: str,
    settings: Mapping[str, Any],
) -> list[str]:
    """FFmpeg arguments for the final encode of one reframed clip.

    Args:
        input_path: Reframed 9:16 clip produced by the reframe stage.
        output_path: Destination mp4 path.
        codec: Concrete H.264 encoder, ``h264_nvenc`` or ``libx264``.
        settings: Mapping returned by :func:`render_settings`.
    """
    if codec == NVENC_CODEC:
        video_args = [
            "-c:v", NVENC_CODEC,
            "-preset", str(settings["nvenc_preset"]),
            "-rc", "vbr",
            "-cq", str(settings["nvenc_cq"]),
            "-b:v", "0",
        ]
    elif codec == X264_CODEC:
        video_args = [
            "-c:v", X264_CODEC,
            "-preset", str(settings["x264_preset"]),
            "-crf", str(settings["x264_crf"]),
        ]
    else:
        raise StageError("render", f"Unsupported video encoder '{codec}'.")
    return [
        "-i", str(input_path),
        "-map", "0:v:0",
        "-map", "0:a:0?",
        *video_args,
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", str(settings["audio_bitrate"]),
        "-movflags", "+faststart",
        "-sn",
        "-dn",
        str(output_path),
    ]


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _remove_quietly(path: Path) -> None:
    """Delete a file, ignoring errors (used for temp/stale files)."""
    try:
        Path(path).unlink()
    except OSError:
        pass


def _load_old_manifest(work_dir: Path) -> dict[str, Any]:
    """Read a previous ``renders.json``; return an empty dict when unusable."""
    path = renders_path(work_dir)
    if not path.is_file():
        return {}
    try:
        data = read_json(path)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _is_within(path: Path, parent: Path) -> bool:
    """True if ``path`` resolves to a location inside ``parent``."""
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
    except (ValueError, OSError):
        return False
    return True


def _encoder_label(entries: Sequence[Mapping[str, Any]]) -> str:
    """Human-readable encoder summary for the manifest (single codec or ``mixed``)."""
    codecs = {str(entry.get("encoder")) for entry in entries if entry.get("encoder")}
    if not codecs:
        return "?"
    return codecs.pop() if len(codecs) == 1 else "mixed"


def _can_reuse(entry: Mapping[str, Any] | None, item: Mapping[str, Any]) -> bool:
    """True if a previous render entry still matches the planned output."""
    if not entry:
        return False
    if entry.get("plan") != item["plan"]:
        return False
    if str(entry.get("output")) != str(item["out_path"]):
        return False
    if entry.get("encoder") not in (NVENC_CODEC, X264_CODEC):
        return False
    out_path = Path(item["out_path"])
    try:
        size = out_path.stat().st_size
    except OSError:
        return False
    return size > 0 and size == entry.get("size_bytes")


def load_reframes(work_dir: Path) -> dict[str, Any]:
    """Read ``reframes.json`` written by the reframe stage.

    Raises:
        StageError: If the manifest is missing or malformed.
    """
    path = reframes_path(work_dir)
    if not path.is_file():
        raise StageError(
            "render",
            f"No reframed clips found in {work_dir} (missing reframes.json).",
            hint='Run the reframe stage first: python main.py reframe "<video>"  (or python main.py run "<url_or_file>").',
        )
    try:
        data = read_json(path)
    except (OSError, ValueError) as exc:
        raise StageError(
            "render",
            f"Could not read {path}: {exc}",
            hint='Re-run the reframe stage to rebuild it: python main.py reframe "<video>" --force',
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("clips"), list):
        raise StageError(
            "render",
            f"{path} is malformed (expected an object with a 'clips' list).",
            hint='Re-run the reframe stage to rebuild it: python main.py reframe "<video>" --force',
        )
    return data


def _build_plan(
    work_dir: Path,
    reframed_clips: Sequence[Any],
    output_dir: Path,
) -> list[dict[str, Any]]:
    """Validate the reframe manifest entries and map them to output paths."""
    plan: list[dict[str, Any]] = []
    seen: set[int] = set()
    for position, clip in enumerate(reframed_clips, start=1):
        if not isinstance(clip, Mapping):
            raise StageError("render", f"reframes.json entry #{position} is not an object.", hint="Re-run the reframe stage.")
        try:
            index = int(clip.get("index") or position)
            relpath = str(clip["path"])
        except (KeyError, TypeError, ValueError) as exc:
            raise StageError(
                "render",
                f"reframes.json entry #{position} is malformed: {exc}",
                hint='Re-run the reframe stage to rebuild reframes.json: python main.py reframe "<video>" --force',
            ) from exc
        if index in seen:
            raise StageError(
                "render",
                f"Clip index {index} appears more than once in reframes.json.",
                hint='Re-run the reframe stage to rebuild reframes.json: python main.py reframe "<video>" --force',
            )
        seen.add(index)
        input_path = work_dir / relpath
        if not input_path.is_file():
            raise StageError(
                "render",
                f"Reframed clip file is missing: {input_path}",
                hint='Re-run the reframe stage: python main.py reframe "<video>" (add --force to rebuild every clip).',
            )
        title = str(clip.get("title") or f"clip {index}")
        out_path = output_dir / output_filename(index, title)
        input_fp = file_signature(input_path)
        plan.append(
            {
                "index": index,
                "candidate_id": clip.get("candidate_id"),
                "title": title,
                "input_path": input_path,
                "out_path": out_path,
                "plan": {
                    "candidate_id": clip.get("candidate_id"),
                    "title": title,
                    "input": input_fp,
                    "output": str(out_path),
                    "settings": None,  # filled by render() once settings are known
                },
            }
        )
    return plan


def _manifest_payload(
    *,
    video_id: str,
    video_title: str,
    output_dir: Path,
    settings: Mapping[str, Any],
    ordered: Sequence[Mapping[str, Any]],
    planned_count: int,
    rendered_count: int,
    reused_count: int,
    removed: Sequence[str],
) -> dict[str, Any]:
    """Build the ``renders.json`` payload from the entries finished so far."""
    return {
        "video_id": video_id,
        "title": video_title,
        "created_at": now_iso(),
        "output_dir": str(output_dir),
        "settings": dict(settings),
        "stats": {
            "clips": len(ordered),
            "planned": planned_count,
            "rendered": rendered_count,
            "reused": reused_count,
            "removed_stale": len(removed),
            "encoder": _encoder_label(ordered),
        },
        "clips": list(ordered),
        "removed_stale": list(removed),
    }


# --------------------------------------------------------------------------- #
# Stage entry point
# --------------------------------------------------------------------------- #
def render(
    work_dir: Path,
    cfg: Config,
    *,
    force: bool = False,
    logger: logging.Logger | None = None,
    show_progress: bool = True,
) -> RenderResult:
    """Encode the reframed 9:16 clips into ``output/<video_title>/<index>_<clip_title>.mp4``.

    Args:
        work_dir: Per-video work directory (reads ``reframes.json`` and the
            reframed clips; writes the final files and ``renders.json``).
        cfg: Loaded configuration.
        force: Re-render every clip even when a valid cached output exists.
        logger: Optional logger.
        show_progress: Show a rich progress bar while encoding.

    Raises:
        StageError: On missing reframed clips, invalid settings or FFmpeg errors.
    """
    logger = logger or get_logger()
    work_dir = Path(work_dir).resolve()
    manifest = load_reframes(work_dir)
    reframed_clips = manifest.get("clips") or []
    if not reframed_clips:
        raise StageError(
            "render",
            "reframes.json contains no clips to render.",
            hint='Re-run the reframe stage: python main.py reframe "<video>"',
        )
    settings = render_settings(cfg)
    video_id = str(manifest.get("video_id") or work_dir.name)
    video_title = str(manifest.get("title") or video_id)
    output_dir = cfg.output_dir / video_folder_name(video_title, video_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    plan = _build_plan(work_dir, reframed_clips, output_dir)
    overlays = prepare_overlays(work_dir, reframed_clips, cfg, force)
    for item in plan:
        if item["index"] in overlays:
            item["plan"]["ass_sha256"] = overlays[item["index"]][1]
        item["plan"]["settings"] = dict(settings)

    # -- reuse matching renders from a previous run ------------------------ #
    old = _load_old_manifest(work_dir)
    old_by_index: dict[int, dict[str, Any]] = {}
    if not force:
        for entry in old.get("clips") or []:
            if isinstance(entry, dict):
                try:
                    old_by_index[int(entry.get("index"))] = entry
                except (TypeError, ValueError):
                    continue

    entries: dict[int, dict[str, Any]] = {}
    to_render: list[dict[str, Any]] = []
    reused = 0
    for item in plan:
        old_entry = None if force else old_by_index.get(int(item["index"]))
        if _can_reuse(old_entry, item):
            entries[int(item["index"])] = dict(old_entry)  # type: ignore[arg-type]
            reused += 1
        else:
            to_render.append(item)

    path = renders_path(work_dir)
    rendered = 0

    def _write_manifest(removed: Sequence[str] = ()) -> dict[str, Any]:
        ordered = [entries[int(item["index"])] for item in plan if int(item["index"]) in entries]
        payload = _manifest_payload(
            video_id=video_id,
            video_title=video_title,
            output_dir=output_dir,
            settings=settings,
            ordered=ordered,
            planned_count=len(plan),
            rendered_count=rendered,
            reused_count=reused,
            removed=removed,
        )
        write_json(path, payload)
        return payload

    def _encode_one(item: Mapping[str, Any], codec: str) -> dict[str, Any]:
        out_path = Path(item["out_path"])
        part_path = out_path.with_name(out_path.stem + ".part" + out_path.suffix)
        args = build_encode_args(Path(item["input_path"]), part_path, codec=codec, settings=settings)
        try:
            overlay = overlays.get(item["index"])
            if overlay:
                script = overlay[0]
                args[-1:-1] = ["-vf", f"ass={script.name}:shaping=complex"]
                run_ffmpeg(args, stage="render", cwd=script.parent)
            else:
                run_ffmpeg(args, stage="render")
            if not part_path.is_file() or part_path.stat().st_size <= 0:
                raise StageError(
                    "render",
                    f"FFmpeg did not produce a file for clip {item['index']} ({out_path.name}).",
                    hint="Re-run with --verbose to see the full FFmpeg command line.",
                )
            os.replace(part_path, out_path)
        except BaseException:
            _remove_quietly(part_path)
            raise
        probe = ffprobe_info(out_path, stage="render")
        probed_duration = probe.get("duration")
        return {
            "index": item["index"],
            "candidate_id": item["candidate_id"],
            "title": item["title"],
            "output": str(out_path),
            "encoder": codec,
            "size_bytes": out_path.stat().st_size,
            "duration": round(float(probed_duration), 3) if probed_duration is not None else None,
            "width": probe.get("width"),
            "height": probe.get("height"),
            "video_codec": probe.get("video_codec"),
            "audio_codec": probe.get("audio_codec"),
            "audio_bitrate": settings["audio_bitrate"],
            "rendered_at": now_iso(),
            "plan": dict(item["plan"]),
        }

    # -- encode the pending clips (persist after every clip) --------------- #
    requested = str(settings["encoder"])
    active_codec = X264_CODEC if requested == "libx264" else NVENC_CODEC
    auto_fallback = requested == "auto"

    def _render_item(item: Mapping[str, Any]) -> None:
        nonlocal rendered, active_codec
        codec = active_codec
        try:
            entry = _encode_one(item, codec)
        except StageError as exc:
            if codec != NVENC_CODEC:
                raise
            if not auto_fallback:
                raise StageError(
                    "render",
                    f"h264_nvenc failed for clip {item['index']}: {exc.message}",
                    hint="Set render.encoder: auto in config.yaml to fall back to libx264 automatically, or use render.encoder: libx264.",
                ) from exc
            first_line = exc.message.splitlines()[0] if exc.message else "unknown error"
            logger.warning("h264_nvenc failed (%s); falling back to libx264 for the remaining clip(s).", first_line)
            active_codec = X264_CODEC
            entry = _encode_one(item, X264_CODEC)
        entries[int(item["index"])] = entry
        rendered += 1
        _write_manifest()

    if to_render:
        progress = Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            transient=True,
        )

        def _run_pending(task_id: Any) -> None:
            for number, item in enumerate(to_render, 1):
                try:
                    _render_item(item)
                    report(number, len(to_render))
                finally:
                    if task_id is not None:
                        progress.advance(task_id, 1.0)

        if show_progress:
            with progress:
                task_id = progress.add_task("Rendering clips", total=float(len(to_render)))
                _run_pending(task_id)
        else:
            _run_pending(None)

    # -- remove outputs from previous runs that are no longer wanted ------- #
    outputs = [Path(item["out_path"]) for item in plan]
    current = {str(out.resolve()).lower() for out in outputs}
    removed: list[str] = []
    output_root = output_dir
    for old_entry in old.get("clips") or []:
        if not isinstance(old_entry, dict) or not old_entry.get("output"):
            continue
        old_path = Path(str(old_entry["output"]))
        if str(old_path.resolve()).lower() in current:
            continue
        if old_path.suffix.lower() != ".mp4" or not old_path.is_file():
            continue
        if not _is_within(old_path, output_root):
            continue
        _remove_quietly(old_path)
        removed.append(str(old_path))

    payload = _write_manifest(removed)
    logger.info(
        "Render done: %d clip(s) (%d new, %d reused, encoder %s) -> %s",
        len(payload["clips"]),
        rendered,
        reused,
        payload["stats"]["encoder"],
        output_dir,
    )
    return RenderResult(
        payload,
        path,
        outputs=outputs,
        output_dir=output_dir,
        rendered=rendered,
        reused=reused,
        removed=len(removed),
    )
