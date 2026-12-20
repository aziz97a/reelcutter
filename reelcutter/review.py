"""Stage 5 - interactive review of the ranked clips.

Shows the selected clips in a rich table, lets the user drop clips by number
and optionally adjust each clip's start/end with trim offsets, then writes the
final list to ``work/<video_id>/approved_clips.json``.

Trim syntax (one or more specs separated by spaces or ``;``)::

    clip:start_offset,end_offset

Offsets are seconds added to the clip boundaries: positive values trim the
clip shorter, negative values extend it (clamped to the video bounds):

* ``2:1.5,-2``   clip 2 starts 1.5 s later and ends 2 s earlier
* ``3:,-1.5``    only the end is trimmed
* ``4:-2,``      only the start is extended 2 s earlier
* ``5:2``        start offset only (same as ``5:2,``)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from rich import box
from rich.markup import escape
from rich.table import Table

from .utils import StageError, console, fmt_time, get_logger, now_iso, write_json

#: Minimum length of an approved clip after trimming (seconds).
MIN_CLIP_SECONDS = 1.0

#: One trim spec token: ``<clip number>:<offsets>``.
_TRIM_SPEC = re.compile(r"^(\d+):(.*)$")
#: One drop token: a single number or an inclusive ``a-b`` range.
_DROP_RANGE = re.compile(r"^(\d+)-(\d+)$")


@dataclass
class ReviewResult:
    """Outcome of the review stage."""

    data: dict[str, Any]  # payload written to approved_clips.json
    path: Path
    reviewed: bool = False  # True when the user was actually prompted

    @property
    def clips(self) -> list[dict[str, Any]]:
        """Approved clips in playback/output order."""
        return list(self.data.get("clips") or [])


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def approved_clips_path(work_dir: Path) -> Path:
    """Path of ``approved_clips.json`` inside a work directory."""
    return Path(work_dir) / "approved_clips.json"


# --------------------------------------------------------------------------- #
# Table rendering
# --------------------------------------------------------------------------- #
def _format_signal(value: Any) -> str:
    """Format a 0-1 signal for the table (``--`` when missing)."""
    if value is None:
        return "--"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "--"


def render_ranked_table(
    clips: Sequence[Mapping[str, Any]],
    *,
    out_console: Any = None,
    title: str | None = None,
) -> None:
    """Print the ranked clips as a sorted rich table, with reasons listed below it."""
    out = out_console or console
    if not clips:
        out.print("[yellow]No clips passed the score threshold.[/]")
        out.print(
            "[dim]Try lowering scoring.min_score in config.yaml, or use a longer video "
            "(fewer, stronger moments are normal for short videos).[/]"
        )
        return
    table = Table(title=title or f"Ranked clips ({len(clips)} selected)", box=box.SIMPLE_HEAVY)
    table.add_column("#", justify="right", style="bold", no_wrap=True)
    table.add_column("Start", justify="right", no_wrap=True)
    table.add_column("End", justify="right", no_wrap=True)
    table.add_column("Dur", justify="right", no_wrap=True)
    table.add_column("Score", justify="right", no_wrap=True)
    table.add_column("LLM", justify="right", no_wrap=True, style="dim")
    table.add_column("Heat", justify="right", no_wrap=True, style="dim")
    table.add_column("Audio", justify="right", no_wrap=True, style="dim")
    table.add_column("Title", overflow="fold", max_width=48)
    reasons: list[tuple[str, str, str]] = []
    for clip in clips:
        signals = clip.get("signals") or {}
        try:
            score = float(clip.get("score", 0.0) or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        style = "green" if score >= 0.65 else ("yellow" if score >= 0.55 else "")
        score_text = f"[{style}]{score:.2f}[/]" if style else f"{score:.2f}"
        try:
            duration = float(clip.get("duration", 0.0) or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
        title_text = " ".join(str(clip.get("title") or "").split())
        reason_text = " ".join(str(clip.get("reason") or "").split())
        table.add_row(
            str(clip.get("index", "")),
            fmt_time(clip.get("start")),
            fmt_time(clip.get("end")),
            f"{duration:.0f}s",
            score_text,
            _format_signal(signals.get("llm")),
            _format_signal(signals.get("heatmap")),
            _format_signal(signals.get("audio")),
            escape(title_text),
        )
        if reason_text:
            reasons.append((str(clip.get("index", "")), title_text, reason_text))
    out.print(table)
    if reasons:
        out.print("[bold]Why these clips[/]")
        for number, title_text, reason_text in reasons:
            label = f"  [bold]{escape(number)}.[/]"
            if title_text:
                label += f" [bold]{escape(title_text)}[/]"
            out.print(f"{label} [dim]— {escape(reason_text)}[/]", highlight=False)
    out.print(
        "[dim]Score is 0-1 (weighted LLM, heatmap and audio signals; weights are renormalised when a signal is missing).[/]"
    )


# --------------------------------------------------------------------------- #
# Parsing user input
# --------------------------------------------------------------------------- #
def parse_drop_list(text: str | None) -> set[int]:
    """Parse a drop list such as ``"2, 4-5"`` into a set of 1-based clip numbers.

    Raises:
        ValueError: On malformed tokens, zero, or reversed ranges.
    """
    result: set[int] = set()
    for token in re.split(r"[\s,;]+", (text or "").strip()):
        if not token:
            continue
        range_match = _DROP_RANGE.match(token)
        if range_match:
            start, end = int(range_match.group(1)), int(range_match.group(2))
            if start < 1 or end < 1:
                raise ValueError("Clip numbers start at 1.")
            if end < start:
                raise ValueError(f"Range '{token}' is reversed (write {end}-{start}).")
            result.update(range(start, end + 1))
            continue
        if token.isdigit():
            number = int(token)
            if number < 1:
                raise ValueError("Clip numbers start at 1.")
            result.add(number)
            continue
        raise ValueError(f"'{token}' is not a clip number. Use numbers and ranges like 2, 4-5.")
    return result


def parse_trim_spec(text: str | None) -> dict[int, tuple[float | None, float | None]]:
    """Parse trim specs into ``{clip_number: (start_offset, end_offset)}``.

    Specs are separated by spaces or ``;`` and look like
    ``clip:start_offset,end_offset`` (see the module docstring). Missing
    offsets and a missing second offset are allowed (``3:,-1.5``, ``5:2``).

    Raises:
        ValueError: On malformed specs or non-numeric offsets.
    """
    specs: dict[int, tuple[float | None, float | None]] = {}
    for token in re.split(r"[\s;]+", (text or "").strip()):
        if not token:
            continue
        match = _TRIM_SPEC.match(token)
        if not match:
            raise ValueError(
                f"Invalid trim '{token}'. Use clip:start_offset,end_offset, e.g. 2:1.5,-2 or 3:,-1.5."
            )
        index = int(match.group(1))
        if index < 1:
            raise ValueError("Clip numbers start at 1.")
        parts = match.group(2).split(",")
        if len(parts) > 2:
            raise ValueError(f"Invalid trim '{token}': use at most two offsets (start,end).")
        values: list[float | None] = []
        for part in parts:
            part = part.strip()
            if not part:
                values.append(None)
                continue
            try:
                values.append(float(part))
            except ValueError:
                raise ValueError(f"Invalid number '{part}' in trim '{token}'.") from None
        start_offset = values[0]
        end_offset = values[1] if len(values) > 1 else None
        if start_offset is None and end_offset is None:
            raise ValueError(f"Trim '{token}' has no offsets.")
        specs[index] = (start_offset, end_offset)
    return specs


# --------------------------------------------------------------------------- #
# Trimming & approval
# --------------------------------------------------------------------------- #
def apply_trim(
    clip: Mapping[str, Any],
    start_offset: float | None = None,
    end_offset: float | None = None,
    *,
    video_duration: float | None = None,
) -> dict[str, Any]:
    """Return a copy of ``clip`` with the offsets applied to its boundaries.

    Positive offsets trim the clip, negative offsets extend it. The result is
    clamped to ``[0, video_duration]`` and must stay at least
    :data:`MIN_CLIP_SECONDS` long.

    Raises:
        ValueError: When the trim leaves the clip too short.
    """
    original_start = float(clip.get("start", 0.0))
    original_end = float(clip.get("end", 0.0))
    start = original_start + float(start_offset or 0.0)
    end = original_end + float(end_offset or 0.0)
    if video_duration is not None:
        end = min(end, float(video_duration))
    start = max(0.0, start)
    length = end - start
    if length < MIN_CLIP_SECONDS:
        raise ValueError(
            f"Trim leaves clip {clip.get('index', '?')} only {max(0.0, length):.1f} s long "
            f"(minimum {MIN_CLIP_SECONDS:.0f} s)."
        )
    trimmed = dict(clip)
    trimmed["start"] = round(start, 3)
    trimmed["end"] = round(end, 3)
    trimmed["duration"] = round(length, 3)
    trimmed["original_start"] = round(original_start, 3)
    trimmed["original_end"] = round(original_end, 3)
    trimmed["trim"] = {
        "start_offset": float(start_offset or 0.0),
        "end_offset": float(end_offset or 0.0),
    }
    return trimmed


def build_approved(
    clips: Sequence[Mapping[str, Any]],
    *,
    dropped: set[int] | None = None,
    trims: Mapping[int, tuple[float | None, float | None]] | None = None,
    video_duration: float | None = None,
    source: str = "review",
) -> list[dict[str, Any]]:
    """Build the approved clip list: drop clips, apply trims, renumber 1..N.

    ``index`` becomes the new output number (rank order); ``rank_index`` keeps
    the number shown in the ranked table. ``source`` is recorded on the clip
    as ``approval_source``.
    """
    dropped = set(dropped or ())
    trims = dict(trims or {})
    approved: list[dict[str, Any]] = []
    for position, clip in enumerate(clips, start=1):
        try:
            rank_index = int(clip.get("index", position))
        except (TypeError, ValueError):
            rank_index = position
        if rank_index in dropped:
            continue
        start_offset, end_offset = trims.get(rank_index, (None, None))
        if start_offset is not None or end_offset is not None:
            new_clip = apply_trim(clip, start_offset, end_offset, video_duration=video_duration)
        else:
            new_clip = dict(clip)
        new_clip["rank_index"] = rank_index
        new_clip["index"] = len(approved) + 1
        new_clip["approval_source"] = source
        approved.append(new_clip)
    return approved


# --------------------------------------------------------------------------- #
# Interactive review
# --------------------------------------------------------------------------- #
def _default_ask(prompt: str) -> str:
    """Read one line from stdin (the builtin ``input`` prints plain text)."""
    return input(prompt)


def _ask(ask: Callable[[str], str], prompt: str) -> str:
    """Call ``ask``; treat EOF (Ctrl+Z / piped input end) as an empty answer."""
    try:
        answer = ask(prompt)
    except EOFError:
        return ""
    return "" if answer is None else str(answer)


def review(
    work_dir: Path,
    ranked_data: Mapping[str, Any],
    *,
    enabled: bool = True,
    input_fn: Callable[[str], str] | None = None,
    logger: logging.Logger | None = None,
    out_console: Any = None,
) -> ReviewResult:
    """Show the ranked clips, ask what to drop/trim, and save the approved list.

    Args:
        work_dir: Per-video work directory (receives ``approved_clips.json``).
        ranked_data: Payload of ``ranked_clips.json``.
        enabled: When False, approve every selected clip without prompting.
        input_fn: Function used to read answers (defaults to builtin ``input``);
            injected in tests.
        logger: Optional logger.
        out_console: Rich console for output (defaults to the shared console).

    Raises:
        StageError: If ``approved_clips.json`` cannot be written.
    """
    out = out_console or console
    logger = logger or get_logger()
    work_dir = Path(work_dir)
    clips = [dict(c) for c in (ranked_data.get("clips") or []) if isinstance(c, Mapping)]

    raw_duration = ranked_data.get("video_duration")
    try:
        video_duration = float(raw_duration) if raw_duration is not None else None
    except (TypeError, ValueError):
        video_duration = None

    render_ranked_table(clips, out_console=out)

    dropped: set[int] = set()
    trims: dict[int, tuple[float | None, float | None]] = {}
    reviewed = False
    if not enabled:
        out.print(f"[dim]Review skipped: all {len(clips)} clip(s) approved.[/]")
    elif not clips:
        out.print("[yellow]Nothing to review (no clips were selected).[/]")
    else:
        reviewed = True
        ask = input_fn or _default_ask
        valid_indexes: list[int] = []
        for position, clip in enumerate(clips, start=1):
            try:
                valid_indexes.append(int(clip.get("index", position)))
            except (TypeError, ValueError):
                valid_indexes.append(position)
        valid_set = set(valid_indexes)

        out.print("[bold]Review[/]: drop clips by number, or press Enter to keep all.")
        while True:
            raw = _ask(ask, "Numbers of clips to DROP (e.g. 2 or 2, 4-5; Enter = keep all): ")
            try:
                parsed = parse_drop_list(raw)
            except ValueError as exc:
                out.print(f"[red]{escape(str(exc))}[/] Please try again.")
                continue
            unknown = sorted(number for number in parsed if number not in valid_set)
            if unknown:
                out.print(
                    f"[red]Unknown clip number(s): {', '.join(str(n) for n in unknown)}. "
                    f"Valid numbers: {min(valid_set)}-{max(valid_set)}.[/]"
                )
                continue
            dropped = parsed
            break

        kept = [clip for position, clip in enumerate(clips, start=1) if valid_indexes[position - 1] not in dropped]
        if kept:
            kept_set = {valid_indexes[i] for i in range(len(clips)) if valid_indexes[i] not in dropped}
            out.print(
                "[bold]Trim[/] (optional): clip:start_offset,end_offset in seconds. "
                "Positive trims, negative extends. Examples: 2:1.5,-2  3:,-1.5"
            )
            while True:
                raw = _ask(ask, "Trim offsets (Enter = none): ")
                try:
                    parsed_trims = parse_trim_spec(raw)
                except ValueError as exc:
                    out.print(f"[red]{escape(str(exc))}[/] Please try again.")
                    continue
                unknown = sorted(number for number in parsed_trims if number not in kept_set)
                if unknown:
                    out.print(
                        f"[red]Trim refers to dropped or unknown clip number(s): {', '.join(str(n) for n in unknown)}.[/]"
                    )
                    continue
                try:
                    build_approved(
                        clips,
                        dropped=dropped,
                        trims=parsed_trims,
                        video_duration=video_duration,
                        source="review",
                    )
                except ValueError as exc:
                    out.print(f"[red]{escape(str(exc))}[/] Please try again.")
                    continue
                trims = parsed_trims
                break
        else:
            out.print("[yellow]All clips were dropped.[/]")

    source = "review" if enabled else "auto"
    try:
        approved = build_approved(
            clips,
            dropped=dropped,
            trims=trims,
            video_duration=video_duration,
            source=source,
        )
    except ValueError as exc:  # pragma: no cover - validated above
        raise StageError("review", str(exc), hint="Run the score stage again and retry the review.") from exc

    payload: dict[str, Any] = {
        "video_id": ranked_data.get("video_id") or work_dir.name,
        "title": ranked_data.get("title"),
        "created_at": now_iso(),
        "source": source,
        "reviewed": reviewed,
        "video_duration": video_duration,
        "ranked_at": ranked_data.get("created_at"),
        "clips": approved,
        "dropped": sorted(dropped),
        "stats": {
            "selected": len(clips),
            "approved": len(approved),
            "dropped": len(clips) - len(approved),
            "trimmed": sum(1 for clip in approved if clip.get("trim")),
        },
    }
    path = approved_clips_path(work_dir)
    try:
        write_json(path, payload)
    except OSError as exc:
        raise StageError("review", f"Could not write {path}: {exc}") from exc
    if approved:
        out.print(f"[green]{len(approved)} clip(s) approved[/] -> {path}")
    else:
        out.print(f"[yellow]No clips approved.[/] -> {path}")
    logger.info(
        "Review done: %d selected, %d approved, %d dropped, %d trimmed -> %s",
        len(clips),
        len(approved),
        len(clips) - len(approved),
        payload["stats"]["trimmed"],
        path,
    )
    return ReviewResult(payload, path, reviewed=reviewed)
