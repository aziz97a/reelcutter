"""Stage 5 - cut the approved clips out of the source video.

Every approved clip is trimmed from the source video with FFmpeg, re-encoding
for frame-accurate cuts (no keyframe snapping). A small padding is added at
the start and end (``render.pad_start`` / ``render.pad_end``, clamped to the
video bounds) so clips never start or end mid-word.

Intermediate files are written to ``work/<video_id>/clips/clip_001.mp4`` ...
and recorded in ``cuts.json``. A re-run reuses finished cuts (same clip, same
range, same source file, same cut settings) unless ``--force`` is given, and
the manifest is rewritten after every clip so a crash mid-stage is resumable.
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

from .config import Config
from .download import load_download
from .review import approved_clips_path
from .utils import (
    StageError,
    console,
    ffprobe_info,
    file_signature,
    get_logger,
    now_iso,
    read_json,
    run_ffmpeg,
    write_json,
)

#: Name of the cut manifest inside a work directory.
CUTS_FILE = "cuts.json"
#: Folder (inside a work directory) that holds the intermediate clip files.
CLIPS_DIR = "clips"


@dataclass
class CutResult:
    """Outcome of the cut stage."""

    data: dict[str, Any]  # payload written to cuts.json
    path: Path  # cuts.json
    cut: int = 0  # clips encoded in this run
    reused: int = 0  # clips reused from cache in this run

    @property
    def cached(self) -> bool:
        """True when every clip was reused from a previous run."""
        return self.cut == 0 and self.reused > 0


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def clips_dir(work_dir: Path) -> Path:
    """Folder holding the intermediate cut clips."""
    return Path(work_dir) / CLIPS_DIR


def cuts_path(work_dir: Path) -> Path:
    """Path of ``cuts.json`` inside a work directory."""
    return Path(work_dir) / CUTS_FILE


def clip_filename(index: int) -> str:
    """File name of the cut clip for a 1-based clip ``index`` (e.g. ``clip_001.mp4``)."""
    return f"clip_{int(index):03d}.mp4"


def clip_relpath(index: int) -> str:
    """Relative POSIX-style path of a cut clip, stored in ``cuts.json``."""
    return (Path(CLIPS_DIR) / clip_filename(index)).as_posix()


# --------------------------------------------------------------------------- #
# Settings & pure helpers
# --------------------------------------------------------------------------- #
def _as_float(value: Any, key: str) -> float:
    """Convert a config value to float or raise a clear config StageError."""
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise StageError("config", f"Setting '{key}' must be a number (got {value!r}).") from exc


def cut_settings(cfg: Config) -> dict[str, Any]:
    """Return the validated cut settings (padding + intermediate x264 encode)."""
    pad_start = _as_float(cfg.get("render.pad_start", 0.2), "render.pad_start")
    pad_end = _as_float(cfg.get("render.pad_end", 0.2), "render.pad_end")
    crf = _as_float(cfg.get("cut.crf", 16), "cut.crf")
    preset = str(cfg.get("cut.preset", "veryfast")).strip()
    audio_bitrate = str(cfg.get("cut.audio_bitrate", "192k")).strip()
    if pad_start < 0 or pad_end < 0:
        raise StageError("config", "render.pad_start and render.pad_end must be >= 0 (seconds).")
    if not 0 <= crf <= 51:
        raise StageError("config", f"cut.crf must be between 0 and 51 (got {crf:g}).")
    if not preset:
        raise StageError("config", "cut.preset must not be empty.")
    if not audio_bitrate:
        raise StageError("config", "cut.audio_bitrate must not be empty.")
    return {
        "pad_start": round(pad_start, 3),
        "pad_end": round(pad_end, 3),
        "preset": preset,
        "crf": int(crf) if crf.is_integer() else round(crf, 2),
        "audio_bitrate": audio_bitrate,
    }


def pad_range(
    start: float,
    end: float,
    *,
    pad_start: float,
    pad_end: float,
    video_duration: float | None = None,
) -> tuple[float, float]:
    """Return the padded ``(start, end)`` of a clip, clamped to ``[0, video_duration]``.

    Raises:
        ValueError: If the resulting range is empty (``end <= start``).
    """
    low = max(0.0, float(start) - max(0.0, float(pad_start)))
    high = float(end) + max(0.0, float(pad_end))
    if video_duration is not None and float(video_duration) > 0:
        high = min(high, float(video_duration))
    low = round(low, 3)
    high = round(high, 3)
    if high <= low:
        raise ValueError(f"empty range after padding ({low:g}-{high:g} s)")
    return low, high


def build_cut_args(
    source: Path,
    output: Path,
    *,
    cut_start: float,
    cut_duration: float,
    settings: Mapping[str, Any],
) -> list[str]:
    """FFmpeg arguments for one frame-accurate, re-encoded cut.

    ``-ss`` before ``-i`` seeks quickly; re-encoding afterwards decodes up to
    the requested timestamp, so the cut is frame-accurate and never snaps to a
    keyframe. Video and audio are both re-encoded so the streams start at 0.
    """
    return [
        "-ss", f"{float(cut_start):.3f}",
        "-i", str(source),
        "-t", f"{float(cut_duration):.3f}",
        "-map", "0:v:0",
        "-map", "0:a:0?",
        "-c:v", "libx264",
        "-preset", str(settings["preset"]),
        "-crf", str(settings["crf"]),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", str(settings["audio_bitrate"]),
        "-movflags", "+faststart",
        "-sn",
        "-dn",
        str(output),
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
    """Read a previous ``cuts.json``; return an empty dict when unusable."""
    path = cuts_path(work_dir)
    if not path.is_file():
        return {}
    try:
        data = read_json(path)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _same_number(old: Any, new: float) -> bool:
    """Compare a stored number with a planned value at millisecond precision."""
    try:
        return round(float(old), 3) == round(float(new), 3)
    except (TypeError, ValueError):
        return False


def _can_reuse(entry: Mapping[str, Any] | None, plan: Mapping[str, Any], work_dir: Path) -> bool:
    """True if a previous manifest entry still matches the planned cut."""
    if not entry:
        return False
    if entry.get("candidate_id") != plan["candidate_id"]:
        return False
    for key in ("start", "end", "cut_start", "cut_end"):
        if not _same_number(entry.get(key), plan[key]):
            return False
    target = work_dir / plan["path"]
    try:
        size = target.stat().st_size
    except OSError:
        return False
    return size > 0 and size == entry.get("size_bytes")


def load_approved(work_dir: Path) -> dict[str, Any]:
    """Read the reviewed clip list (``approved_clips.json``).

    Raises:
        StageError: If the file is missing or malformed.
    """
    path = approved_clips_path(work_dir)
    if not path.is_file():
        raise StageError(
            "cut",
            f"No approved clips found in {work_dir} (missing approved_clips.json).",
            hint='Run scoring and review first: python main.py score "<video>"  (or python main.py run "<url_or_file>").',
        )
    try:
        data = read_json(path)
    except (OSError, ValueError) as exc:
        raise StageError(
            "cut",
            f"Could not read {path}: {exc}",
            hint='Re-run the scoring/review stage to rebuild it: python main.py score "<video>" --force',
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("clips"), list):
        raise StageError(
            "cut",
            f"{path} is malformed (expected an object with a 'clips' list).",
            hint='Re-run the scoring/review stage to rebuild it: python main.py score "<video>" --force',
        )
    return data


def _video_duration(info: Mapping[str, Any], video_path: Path) -> float | None:
    """Video duration from ``info.json``, falling back to ffprobe."""
    try:
        duration = float(info.get("duration"))
        if duration > 0:
            return duration
    except (TypeError, ValueError):
        pass
    try:
        probed = ffprobe_info(video_path, stage="cut").get("duration")
    except StageError:
        return None
    return float(probed) if probed and float(probed) > 0 else None


def _plan_cut(
    work_dir: Path,
    approved_clips: Sequence[Any],
    settings: Mapping[str, Any],
    video_duration: float | None,
) -> list[dict[str, Any]]:
    """Turn approved clips into a validated list of planned cuts."""
    planned: list[dict[str, Any]] = []
    seen: set[int] = set()
    for position, clip in enumerate(approved_clips, start=1):
        if not isinstance(clip, Mapping):
            raise StageError("cut", f"Approved clip #{position} is not an object.", hint="Re-run the review step.")
        try:
            index = int(clip.get("index") or position)
            start = float(clip["start"])
            end = float(clip["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise StageError(
                "cut",
                f"Approved clip #{position} has an invalid index/start/end: {exc}",
                hint="Re-run the review step to rebuild approved_clips.json.",
            ) from exc
        title = str(clip.get("title") or f"clip {index}")
        if index in seen:
            raise StageError(
                "cut",
                f"Approved clip index {index} appears more than once in approved_clips.json.",
                hint="Re-run the review step to renumber the clips.",
            )
        seen.add(index)
        try:
            cut_start, cut_end = pad_range(
                start,
                end,
                pad_start=float(settings["pad_start"]),
                pad_end=float(settings["pad_end"]),
                video_duration=video_duration,
            )
        except ValueError as exc:
            raise StageError(
                "cut",
                f"Approved clip #{index} ('{title}') has an invalid time range: {exc}.",
                hint="Check the clip start/end in approved_clips.json (the trim may have removed everything).",
            ) from exc
        planned.append(
            {
                "index": index,
                "candidate_id": clip.get("candidate_id"),
                "rank_index": clip.get("rank_index"),
                "title": title,
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(end - start, 3),
                "cut_start": cut_start,
                "cut_end": cut_end,
                "cut_duration": round(cut_end - cut_start, 3),
                "path": clip_relpath(index),
            }
        )
    return planned


def _manifest_payload(
    approved: Mapping[str, Any],
    dl: Any,
    *,
    source_fp: Mapping[str, Any],
    video_duration: float | None,
    settings: Mapping[str, Any],
    ordered: Sequence[Mapping[str, Any]],
    approved_count: int,
    cut_count: int,
    reused_count: int,
    removed_stale: int = 0,
) -> dict[str, Any]:
    """Build the ``cuts.json`` payload from the entries finished so far."""
    return {
        "video_id": approved.get("video_id") or dl.video_id,
        "title": approved.get("title") or str(dl.info.get("title") or dl.video_id),
        "created_at": now_iso(),
        "source": dict(source_fp),
        "video_duration": video_duration,
        "settings": dict(settings),
        "stats": {
            "approved": approved_count,
            "cut": cut_count,
            "reused": reused_count,
            "removed_stale": removed_stale,
        },
        "clips": list(ordered),
    }


# --------------------------------------------------------------------------- #
# Stage entry point
# --------------------------------------------------------------------------- #
def cut(
    work_dir: Path,
    cfg: Config,
    *,
    force: bool = False,
    logger: logging.Logger | None = None,
    show_progress: bool = True,
) -> CutResult:
    """Cut every approved clip out of the source video (frame-accurate re-encode).

    Args:
        work_dir: Per-video work directory (reads ``approved_clips.json`` and
            the cached source; writes ``clips/`` and ``cuts.json``).
        cfg: Loaded configuration.
        force: Re-cut every clip even when a valid cached cut exists.
        logger: Optional logger.
        show_progress: Show a rich progress bar while cutting.

    Raises:
        StageError: On missing approved clips/source, invalid settings or FFmpeg errors.
    """
    logger = logger or get_logger()
    work_dir = Path(work_dir)

    approved = load_approved(work_dir)
    approved_clips = approved.get("clips") or []
    if not approved_clips:
        raise StageError(
            "cut",
            "No approved clips to cut (approved_clips.json contains 0 clips).",
            hint='Re-run `python main.py score "<video>"` and keep at least one clip.',
        )
    try:
        dl = load_download(work_dir)
    except StageError as exc:
        raise StageError("cut", f"Cannot cut clips: {exc.message}", hint=exc.hint) from exc
    video_path = Path(dl.video_path)
    source_fp = file_signature(video_path)
    settings = cut_settings(cfg)
    video_duration = _video_duration(dl.info, video_path)
    planned = _plan_cut(work_dir, approved_clips, settings, video_duration)

    out_dir = clips_dir(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -- reuse matching cuts from a previous run --------------------------- #
    old = _load_old_manifest(work_dir)
    old_clips: dict[int, dict[str, Any]] = {}
    if (
        not force
        and old.get("source") == source_fp
        and old.get("settings") == settings
        and isinstance(old.get("clips"), list)
    ):
        for entry in old["clips"]:
            if isinstance(entry, dict):
                try:
                    old_clips[int(entry.get("index"))] = entry
                except (TypeError, ValueError):
                    continue

    entries: dict[int, dict[str, Any]] = {}
    to_cut: list[dict[str, Any]] = []
    reused = 0
    for plan in planned:
        old_entry = None if force else old_clips.get(int(plan["index"]))
        if _can_reuse(old_entry, plan, work_dir):
            entries[int(plan["index"])] = dict(old_entry)  # type: ignore[arg-type]
            reused += 1
        else:
            to_cut.append(plan)

    path = cuts_path(work_dir)
    cut_count = 0

    def _write_manifest(removed_stale: int = 0) -> dict[str, Any]:
        ordered = [entries[int(plan["index"])] for plan in planned if int(plan["index"]) in entries]
        payload = _manifest_payload(
            approved,
            dl,
            source_fp=source_fp,
            video_duration=video_duration,
            settings=settings,
            ordered=ordered,
            approved_count=len(approved_clips),
            cut_count=cut_count,
            reused_count=reused,
            removed_stale=removed_stale,
        )
        write_json(path, payload)
        return payload

    def _cut_one(plan: Mapping[str, Any]) -> dict[str, Any]:
        final_path = work_dir / str(plan["path"])
        part_path = final_path.with_name(final_path.stem + ".part" + final_path.suffix)
        args = build_cut_args(
            video_path,
            part_path,
            cut_start=float(plan["cut_start"]),
            cut_duration=float(plan["cut_duration"]),
            settings=settings,
        )
        try:
            run_ffmpeg(args, stage="cut")
            if not part_path.is_file() or part_path.stat().st_size <= 0:
                raise StageError(
                    "cut",
                    f"FFmpeg did not produce a file for clip {plan['index']} ({final_path.name}).",
                    hint="Re-run with --verbose to see the full FFmpeg command line.",
                )
            os.replace(part_path, final_path)
        except BaseException:
            _remove_quietly(part_path)
            raise
        probe = ffprobe_info(final_path, stage="cut")
        probed_duration = probe.get("duration")
        return {
            "index": plan["index"],
            "candidate_id": plan["candidate_id"],
            "rank_index": plan["rank_index"],
            "title": plan["title"],
            "start": plan["start"],
            "end": plan["end"],
            "duration": plan["duration"],
            "cut_start": plan["cut_start"],
            "cut_end": plan["cut_end"],
            "cut_duration": plan["cut_duration"],
            "path": plan["path"],
            "size_bytes": final_path.stat().st_size,
            "probed_duration": round(float(probed_duration), 3) if probed_duration is not None else None,
            "width": probe.get("width"),
            "height": probe.get("height"),
            "video_codec": probe.get("video_codec"),
            "audio_codec": probe.get("audio_codec"),
            "cut_at": now_iso(),
        }

    # -- cut the pending clips (persist after every clip for resumability) -- #
    if to_cut:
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
            nonlocal cut_count
            for plan in to_cut:
                entry = _cut_one(plan)
                entries[int(plan["index"])] = entry
                cut_count += 1
                _write_manifest()
                report(cut_count, len(to_cut))
                if task_id is not None:
                    progress.advance(task_id, 1.0)

        if show_progress:
            with progress:
                task_id = progress.add_task("Cutting approved clips", total=float(len(to_cut)))
                _run_pending(task_id)
        else:
            _run_pending(None)

    # -- remove stale clips from older runs -------------------------------- #
    planned_names = {(work_dir / str(plan["path"])).name for plan in planned}
    removed_stale = 0
    for child in out_dir.iterdir():
        if not child.is_file() or child.name in planned_names:
            continue
        if child.name.startswith("clip_") and child.name.endswith(".mp4"):
            _remove_quietly(child)
            removed_stale += 1

    payload = _write_manifest(removed_stale=removed_stale)
    logger.info(
        "Cut done: %d clip(s) (%d new, %d reused) -> %s",
        len(payload["clips"]),
        cut_count,
        reused,
        path,
    )
    return CutResult(payload, path, cut=cut_count, reused=reused)
