"""Stage 3-4 - candidate windows, scoring and selection.

Builds candidate windows from the transcript (stage 3), then combines three
normalised (0-1) signals for every candidate window (stage 4):

* LLM score     : local Ollama model rates hook / standalone / emotion_or_value / ending
* heatmap score : mean YouTube heatmap value inside the window (skipped when absent)
* audio score   : normalised RMS loudness + loudness variation inside the window

``final_score = sum(weight_i * signal_i)`` over the available signals; missing
signals are dropped and the remaining weights renormalised. Candidates are then
sorted by score and the best non-overlapping, well-separated windows are
selected (``max_clips``, ``min_score``, ``min_gap_seconds``).

Cache files in ``work/<video_id>/``::

    candidates.json     # sentences + candidate windows (rebuilt when settings change)
    audio_energy.json   # per-window loudness stats (null when audio is unavailable)
    llm_scores.json     # incremental LLM cache keyed by model + text hash
    ranked_clips.json   # selected clips with scores, titles and reasons
"""

from __future__ import annotations

from .progress import report

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from . import transcribe as transcribe_stage
from .audio_energy import analyze_audio
from .config import Config
from .download import load_download, normalize_heatmap
from .llm import (
    LLM_SUBSCORES,
    PROMPT_VERSION,
    LLMError,
    LLMFormatError,
    OllamaClient,
    clean_reason,
    clean_title,
    combine_llm_scores,
    score_cache_key,
    score_clip_with_retries,
    text_hash,
)
from .segments import build_candidates_payload, candidate_settings, candidates_path
from .utils import StageError, console, fmt_time, get_logger, now_iso, read_json, write_json


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def audio_energy_path(work_dir: Path) -> Path:
    """Path of ``audio_energy.json`` inside a work directory."""
    return Path(work_dir) / "audio_energy.json"


def llm_scores_path(work_dir: Path) -> Path:
    """Path of ``llm_scores.json`` inside a work directory."""
    return Path(work_dir) / "llm_scores.json"


def ranked_path(work_dir: Path) -> Path:
    """Path of ``ranked_clips.json`` inside a work directory."""
    return Path(work_dir) / "ranked_clips.json"


@dataclass
class ScoreResult:
    """Outcome of the scoring stage."""

    data: dict[str, Any]
    path: Path
    calls: int = 0  # LLM HTTP requests made in this run
    reused: int = 0  # LLM scores loaded from cache in this run
    cached: bool = False  # ranked_clips.json existed and no LLM call was needed


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp ``value`` into ``[low, high]``."""
    return max(low, min(high, float(value)))


def _read_optional_json(path: Path) -> Any:
    """Read JSON, returning None when the file is missing or unreadable."""
    try:
        return read_json(path)
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Signal 1: YouTube heatmap
# --------------------------------------------------------------------------- #
def heatmap_scores(
    candidates: Sequence[Mapping[str, Any]],
    heatmap: Sequence[Mapping[str, Any]] | None,
) -> dict[str, float | None]:
    """Mean heatmap value inside each candidate window (normalised to 0-1).

    The mean is weighted by how much each heatmap point overlaps the window.
    Values are rescaled by the peak when the heatmap uses a range above 1.
    Returns ``None`` for windows that do not overlap any heatmap point, and
    for every window when there is no heatmap at all.
    """
    result: dict[str, float | None] = {str(c["id"]): None for c in candidates}
    if not heatmap:
        return result
    raw: dict[str, float] = {}
    for cand in candidates:
        c_start = float(cand["start"])
        c_end = float(cand["end"])
        weighted = 0.0
        weight = 0.0
        for point in heatmap:
            try:
                p_start = float(point["start_time"])
                p_end = float(point["end_time"])
                value = float(point["value"])
            except (KeyError, TypeError, ValueError):
                continue
            overlap = min(c_end, p_end) - max(c_start, p_start)
            if overlap > 0:
                weighted += overlap * value
                weight += overlap
        if weight > 0:
            raw[str(cand["id"])] = weighted / weight
    if not raw:
        return result
    peak_values = list(raw.values())
    for point in heatmap:
        try:
            peak_values.append(float(point["value"]))
        except (KeyError, TypeError, ValueError):
            continue
    peak = max(peak_values) if peak_values else 0.0
    scale = peak if peak > 1.0 else 1.0
    for cid, value in raw.items():
        result[cid] = round(_clamp(value / scale), 4)
    return result


# --------------------------------------------------------------------------- #
# Signal combination
# --------------------------------------------------------------------------- #
def normalized_weights(
    signals: Mapping[str, float | None],
    weights: Mapping[str, Any],
) -> dict[str, float]:
    """Weights of the available signals, renormalised to sum to 1.

    Signals whose value is ``None`` are dropped. If all available signals have
    zero weight, they get equal weights instead.
    """
    available: dict[str, float] = {}
    for name, value in signals.items():
        if value is None:
            continue
        try:
            weight = max(0.0, float(weights.get(name, 0.0) or 0.0))
        except (TypeError, ValueError):
            weight = 0.0
        available[name] = weight
    total = sum(available.values())
    if total <= 0.0:
        if not available:
            return {}
        equal = 1.0 / len(available)
        return {name: equal for name in available}
    return {name: weight / total for name, weight in available.items()}


def weighted_total(signals: Mapping[str, float | None], weights: Mapping[str, Any]) -> float:
    """Weighted sum (0-1) of the available signals; missing signals are dropped."""
    effective = normalized_weights(signals, weights)
    total = 0.0
    for name, weight in effective.items():
        value = signals.get(name)
        if value is None:
            continue
        total += weight * _clamp(float(value))
    return round(_clamp(total), 4)


# --------------------------------------------------------------------------- #
# Pre-filter for the LLM
# --------------------------------------------------------------------------- #
def select_for_llm(
    candidates: Sequence[Mapping[str, Any]],
    *,
    heat_scores: Mapping[str, float | None] | None = None,
    audio_scores: Mapping[str, float | None] | None = None,
    weights: Mapping[str, Any] | None = None,
    max_candidates: int = 60,
    min_speech_density: float = 0.35,
) -> list[dict[str, Any]]:
    """Choose which candidates are sent to the LLM (cheap pre-filter).

    Windows with ``speech_density < min_speech_density`` are dropped (unless
    that would drop everything). The rest are ranked by a preliminary score
    from the heatmap and audio signals (falling back to speech density when
    neither exists) and the top ``max_candidates`` are kept, in video order.
    """
    heat_scores = heat_scores or {}
    audio_scores = audio_scores or {}
    weight_map = weights or {}
    ordered = [dict(c) for c in candidates]
    if not ordered:
        return []
    dense = [c for c in ordered if float(c.get("speech_density", 1.0)) >= float(min_speech_density)]
    eligible = dense or ordered

    def preliminary(cand: Mapping[str, Any]) -> float:
        cid = str(cand["id"])
        heat = heat_scores.get(cid)
        audio = audio_scores.get(cid)
        if heat is None and audio is None:
            return float(cand.get("speech_density", 0.0) or 0.0)
        return weighted_total({"heatmap": heat, "audio": audio}, weight_map)

    ranked = sorted(
        eligible,
        key=lambda c: (-preliminary(c), -float(c.get("speech_density", 0.0) or 0.0), float(c.get("start", 0.0))),
    )
    limit = max(1, int(max_candidates))
    chosen_ids = {str(c["id"]) for c in ranked[:limit]}
    return [c for c in ordered if str(c["id"]) in chosen_ids]


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def clips_conflict(a: Mapping[str, Any], b: Mapping[str, Any], min_gap_seconds: float) -> bool:
    """Return True when two clips overlap or are closer than ``min_gap_seconds``."""
    a_start, a_end = float(a["start"]), float(a["end"])
    b_start, b_end = float(b["start"]), float(b["end"])
    if a_start < b_end and b_start < a_end:
        return True
    gap = max(a_start, b_start) - min(a_end, b_end)
    return gap < float(min_gap_seconds)


def select_clips(
    scored_clips: Sequence[Mapping[str, Any]],
    *,
    max_clips: int = 8,
    min_score: float = 0.45,
    min_gap_seconds: float = 60.0,
) -> list[dict[str, Any]]:
    """Greedily pick the best non-conflicting clips.

    Clips are considered in descending score order. A clip is kept when its
    score is at least ``min_score``, it does not overlap a kept clip and it is
    at least ``min_gap_seconds`` away from every kept clip. Stops at
    ``max_clips``. Returns copies with ``index`` set to 1..N (rank order).
    """
    ordered = sorted(
        (dict(c) for c in scored_clips),
        key=lambda c: (-float(c.get("score", 0.0)), float(c.get("start", 0.0)), str(c.get("candidate_id", ""))),
    )
    chosen: list[dict[str, Any]] = []
    limit = max(0, int(max_clips))
    if limit == 0:
        return []
    for clip in ordered:
        if float(clip.get("score", 0.0)) < float(min_score):
            break
        if any(clips_conflict(clip, kept, min_gap_seconds) for kept in chosen):
            continue
        chosen.append(clip)
        if len(chosen) >= limit:
            break
    for index, clip in enumerate(chosen, start=1):
        clip["index"] = index
    return chosen


# --------------------------------------------------------------------------- #
# Cache helpers
# --------------------------------------------------------------------------- #
def _load_or_build_candidates(
    work_dir: Path,
    transcript: Mapping[str, Any],
    cfg: Config,
    video_id: str,
    *,
    force: bool,
    logger: logging.Logger,
) -> tuple[dict[str, Any], bool]:
    """Load ``candidates.json`` when still valid, else rebuild and save it."""
    path = candidates_path(work_dir)
    settings = candidate_settings(cfg)
    if path.is_file() and not force:
        cached = _read_optional_json(path)
        if (
            isinstance(cached, dict)
            and cached.get("settings") == settings
            and cached.get("transcript_created_at") == transcript.get("created_at")
            and isinstance(cached.get("candidates"), list)
            and any(isinstance(c, dict) for c in cached["candidates"])
        ):
            logger.debug("Using cached candidates: %d window(s) from %s", len(cached["candidates"]), path)
            return cached, False

    try:
        payload = build_candidates_payload(transcript, cfg, video_id=video_id)
    except ValueError as exc:
        raise StageError(
            "score",
            str(exc),
            hint="Check the video has speech, or re-run the transcription with --force.",
        ) from exc
    stats = payload["stats"]
    candidates = payload["candidates"]
    if not candidates:
        min_len = settings["min_len"]
        max_len = settings["max_len"]
        raise StageError(
            "score",
            f"No candidate windows of {min_len:.0f}-{max_len:.0f} s could be built: speech spans "
            f"{fmt_time(stats.get('speech_start'))} to {fmt_time(stats.get('speech_end'))} "
            f"({float(stats.get('speech_span', 0.0)):.0f} s in {stats.get('sentence_count', 0)} sentence(s)).",
            hint=(
                f"The video is shorter than segments.min_len ({min_len:.0f} s) or has very little speech. "
                "Use a longer video, or lower segments.min_len in config.yaml."
            ),
        )
    write_json(path, payload)
    logger.info(
        "Candidates built: %d words -> %d sentences -> %d window(s) of %.0f-%.0f s -> %s",
        stats["word_count"],
        stats["sentence_count"],
        len(candidates),
        settings["min_len"],
        settings["max_len"],
        path,
    )
    return payload, True


def _audio_cache_matches(payload: Any, candidates: Sequence[Mapping[str, Any]], stat: Any) -> bool:
    """Check whether a cached ``audio_energy.json`` still matches the WAV and candidates."""
    if not isinstance(payload, dict):
        return False
    if payload.get("audio_mtime") != stat.st_mtime or payload.get("audio_size") != stat.st_size:
        return False
    windows = payload.get("windows")
    if not isinstance(windows, list) or len(windows) != len(candidates):
        return False
    for window, cand in zip(windows, candidates):
        if not isinstance(window, dict):
            return False
        if str(window.get("candidate_id")) != str(cand["id"]):
            return False
        try:
            if abs(float(window.get("start", -1e9)) - float(cand["start"])) > 1e-6:
                return False
            if abs(float(window.get("end", -1e9)) - float(cand["end"])) > 1e-6:
                return False
        except (TypeError, ValueError):
            return False
    return True


def _load_or_build_audio(
    work_dir: Path,
    candidates: Sequence[Mapping[str, Any]],
    *,
    force: bool,
    logger: logging.Logger,
) -> tuple[dict[str, Any] | None, bool]:
    """Load or compute the audio energy payload (``None`` when unavailable)."""
    path = audio_energy_path(work_dir)
    wav = transcribe_stage.audio_path(work_dir)
    if not wav.is_file():
        try:
            download = load_download(work_dir)
            transcribe_stage.extract_audio(download.video_path, wav)
            logger.info("Extracted audio for the audio-energy signal: %s", wav)
        except StageError as exc:
            logger.warning("Audio-energy signal skipped: %s", exc.message)
            write_json(path, None)
            return None, False
    try:
        stat = wav.stat()
    except OSError as exc:
        logger.warning("Audio-energy signal skipped: %s", exc)
        write_json(path, None)
        return None, False
    if not force and path.is_file():
        cached = _read_optional_json(path)
        if _audio_cache_matches(cached, candidates, stat):
            logger.debug("Using cached audio energy: %s", path)
            return cached, False
    try:
        payload = analyze_audio(wav, candidates)
    except StageError as exc:
        logger.warning("Audio-energy signal skipped: %s", exc.message)
        write_json(path, None)
        return None, False
    payload["audio_file"] = wav.name
    payload["audio_mtime"] = stat.st_mtime
    payload["audio_size"] = stat.st_size
    write_json(path, payload)
    logger.info(
        "Audio energy computed: %d frame(s), %.1f s of audio, %d window(s) -> %s",
        payload["overall"].get("frame_count", 0),
        float(payload["overall"].get("audio_seconds", 0.0) or 0.0),
        len(candidates),
        path,
    )
    return payload, True


def _valid_cached_entry(entry: Any, model: str) -> bool:
    """Return True when an ``llm_scores.json`` entry is complete and usable."""
    if not isinstance(entry, dict) or entry.get("model") != model:
        return False
    scores = entry.get("scores")
    if not isinstance(scores, dict):
        return False
    for name in LLM_SUBSCORES:
        value = scores.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not (1.0 <= float(value) <= 10.0):
            return False
    return isinstance(entry.get("title", ""), str) and isinstance(entry.get("reason", ""), str)


def fallback_title(text: str, max_words: int = 8) -> str:
    """Build a title from the first words of a candidate when the LLM gave none."""
    words = re.sub(r"\s+", " ", text or "").strip().split()
    if not words:
        return "Untitled clip"
    keep = max(1, int(max_words))
    title = " ".join(words[:keep]).rstrip(" .,;:-–—")
    if len(words) > keep:
        title += "…"
    return (title[:1].upper() + title[1:]) if title else "Untitled clip"


# --------------------------------------------------------------------------- #
# Main stage entry point
# --------------------------------------------------------------------------- #
def score(
    work_dir: Path,
    cfg: Config,
    *,
    force: bool = False,
    client: Any = None,
    logger: logging.Logger | None = None,
    show_progress: bool = True,
    on_phase: Callable[[str], None] | None = None,
) -> ScoreResult:
    """Score the candidates of a cached video, select the best clips and save.

    Args:
        work_dir: Per-video work directory (needs ``transcript.json``).
        cfg: Effective configuration.
        force: Ignore cached candidates, audio energy and LLM answers.
        client: Optional LLM client (anything with ``model_available``,
            ``chat_json`` and ``unload``); defaults to :class:`OllamaClient`.
        logger: Optional logger.
        show_progress: Show a rich progress bar while the LLM is working.
        on_phase: Optional callback invoked with ``"candidates"`` once the
            candidate windows exist and with ``"scoring"`` right before the
            LLM step starts (used by the CLI to print stage headers).

    Raises:
        StageError: Missing transcript, no usable candidate windows, or LLM
            failures that leave no scored clip.
    """
    logger = logger or get_logger()
    work_dir = Path(work_dir)

    # -- inputs ----------------------------------------------------------- #
    transcript_path = work_dir / "transcript.json"
    if not transcript_path.is_file():
        raise StageError(
            "score",
            f"No transcript found in {work_dir} (missing transcript.json).",
            hint='Run the transcription stage first: python main.py transcribe "<url_or_file>"',
        )
    try:
        transcript = read_json(transcript_path)
    except (OSError, ValueError) as exc:
        raise StageError(
            "score",
            f"Could not read {transcript_path}: {exc}",
            hint="Re-run the transcription stage with --force.",
        ) from exc
    if not isinstance(transcript, dict):
        raise StageError("score", f"{transcript_path} does not contain a transcript object.", hint="Re-run the transcription stage with --force.")

    info = _read_optional_json(work_dir / "info.json")
    info = info if isinstance(info, dict) else {}
    video_id = str(info.get("id") or transcript.get("video_id") or work_dir.name)
    video_title = str(info.get("title") or video_id)
    duration_raw = info.get("duration") if info.get("duration") is not None else transcript.get("duration")
    try:
        video_duration: float | None = float(duration_raw) if duration_raw is not None else None
    except (TypeError, ValueError):
        video_duration = None

    scoring_cfg = cfg.section("scoring")
    weights = dict(scoring_cfg.get("weights") or {})
    llm_weights = dict(scoring_cfg.get("llm_weights") or {})
    model = str(scoring_cfg.get("llm_model") or "gemma4:e2b-it-q4_K_M")
    max_llm_candidates = max(1, int(scoring_cfg.get("max_llm_candidates", 60) or 60))
    min_speech_density = float(scoring_cfg.get("min_speech_density", 0.35) or 0.0)
    max_title_words = max(1, int(scoring_cfg.get("max_title_words", 8) or 8))
    max_clips = max(0, int(scoring_cfg.get("max_clips", 8) if scoring_cfg.get("max_clips", 8) is not None else 8))
    min_score = float(scoring_cfg.get("min_score", 0.45) or 0.0)
    min_gap_seconds = float(scoring_cfg.get("min_gap_seconds", 60) or 0.0)
    temperature = float(scoring_cfg.get("llm_temperature", 0.1) or 0.0)
    num_ctx = int(scoring_cfg.get("llm_num_ctx", 4096) or 4096)
    num_predict = int(scoring_cfg.get("llm_max_tokens", 220) or 220)
    max_retries = max(0, int(scoring_cfg.get("llm_max_retries", 2) or 0))

    # -- 1. candidate windows --------------------------------------------- #
    cand_payload, candidates_built = _load_or_build_candidates(
        work_dir, transcript, cfg, video_id, force=force, logger=logger
    )
    candidates = [c for c in cand_payload.get("candidates") or [] if isinstance(c, dict)]
    if on_phase is not None:
        on_phase("candidates")

    # -- 2. heatmap signal ------------------------------------------------- #
    heatmap_raw = _read_optional_json(work_dir / "heatmap.json")
    heatmap = normalize_heatmap(heatmap_raw)
    heat_signal = heatmap_scores(candidates, heatmap)

    # -- 3. audio energy signal -------------------------------------------- #
    audio_payload, audio_built = _load_or_build_audio(work_dir, candidates, force=force, logger=logger)
    audio_signal: dict[str, float | None] = {str(c["id"]): None for c in candidates}
    if audio_payload:
        for window in audio_payload.get("windows") or []:
            if isinstance(window, dict):
                cid = str(window.get("candidate_id"))
                if cid in audio_signal:
                    value = window.get("score")
                    audio_signal[cid] = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    # -- 4. LLM signal ------------------------------------------------------ #
    if on_phase is not None:
        on_phase("scoring")
    llm_candidates = select_for_llm(
        candidates,
        heat_scores=heat_signal,
        audio_scores=audio_signal,
        weights=weights,
        max_candidates=max_llm_candidates,
        min_speech_density=min_speech_density,
    )

    llm_path = llm_scores_path(work_dir)
    entries: dict[str, Any] = {}
    if not force and llm_path.is_file():
        cached_scores = _read_optional_json(llm_path)
        if isinstance(cached_scores, dict) and isinstance(cached_scores.get("entries"), dict):
            entries = {str(k): v for k, v in cached_scores["entries"].items() if isinstance(v, dict)}

    llm_results: dict[str, dict[str, Any]] = {}
    pending: list[tuple[dict[str, Any], str]] = []
    reused = 0
    for cand in llm_candidates:
        key = score_cache_key(model, str(cand.get("text") or ""))
        entry = entries.get(key)
        if _valid_cached_entry(entry, model):
            llm_results[str(cand["id"])] = {
                "cache_key": key,
                "scores": {name: int(entry["scores"][name]) for name in LLM_SUBSCORES},
                "title": str(entry.get("title") or ""),
                "reason": str(entry.get("reason") or ""),
                "reused": True,
            }
            reused += 1
        else:
            pending.append((cand, key))

    calls = 0
    failed: list[str] = []
    if pending:
        active_client = client if client is not None else OllamaClient.from_config(cfg)
        if not active_client.model_available(model):
            raise LLMError(
                f"Model '{model}' is not installed in Ollama ({getattr(active_client, 'base_url', '?')}).",
                hint=f"Pull it with:  ollama pull {model}  (or pass --llm-model with an installed model).",
            )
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
            nonlocal calls
            for number, (cand, key) in enumerate(pending, 1):
                cid = str(cand["id"])
                started = time.monotonic()
                try:
                    validated, attempts = score_clip_with_retries(
                        active_client,
                        model,
                        cand,
                        temperature=temperature,
                        num_ctx=num_ctx,
                        num_predict=num_predict,
                        max_retries=max_retries,
                        max_title_words=max_title_words,
                        logger=logger,
                    )
                except LLMFormatError as exc:
                    calls += int(getattr(exc, "attempts", 0) or 0)
                    failed.append(cid)
                    logger.warning("LLM scoring failed for candidate %s (%s); it will be skipped.", cid, exc.message)
                else:
                    elapsed = time.monotonic() - started
                    calls += attempts
                    entries[key] = {
                        "model": model,
                        "text_hash": text_hash(str(cand.get("text") or "")),
                        "scores": validated["scores"],
                        "title": validated["title"],
                        "reason": validated["reason"],
                        "elapsed": round(elapsed, 2),
                        "scored_at": now_iso(),
                    }
                    # Persist after every answer so an interrupted run resumes here.
                    write_json(
                        llm_path,
                        {"prompt_version": PROMPT_VERSION, "updated_at": now_iso(), "entries": entries},
                    )
                    llm_results[cid] = {
                        "cache_key": key,
                        "scores": validated["scores"],
                        "title": validated["title"],
                        "reason": validated["reason"],
                        "reused": False,
                    }
                finally:
                    report(number, len(pending))
                    if task_id is not None:
                        progress.advance(task_id, 1.0)

        try:
            if show_progress:
                with progress:
                    task_id = progress.add_task(f"LLM scoring with {model}", total=float(len(pending)))
                    _run_pending(task_id)
            else:
                _run_pending(None)
        finally:
            if calls > 0:
                unloaded = bool(active_client.unload(model))
                logger.debug("Ollama model '%s' unloaded (keep_alive=0): %s", model, unloaded)

        if not llm_results:
            raise LLMFormatError(
                f"The LLM returned invalid answers for all {len(pending)} candidate(s) (model '{model}').",
                hint="Try another model (--llm-model), or re-run with --verbose; valid answers are cached.",
                attempts=calls,
            )
        if failed:
            logger.warning(
                "%d of %d LLM candidate(s) failed after retries and were skipped: %s",
                len(failed),
                len(pending),
                ", ".join(failed),
            )

    # -- 5. combine signals ------------------------------------------------- #
    scored: list[dict[str, Any]] = []
    for cand in llm_candidates:
        cid = str(cand["id"])
        result = llm_results.get(cid)
        if result is None:
            continue
        llm_score = combine_llm_scores(result["scores"], llm_weights)
        signals: dict[str, float | None] = {
            "llm": llm_score,
            "heatmap": heat_signal.get(cid),
            "audio": audio_signal.get(cid),
        }
        effective = normalized_weights(signals, weights)
        final_score = weighted_total(signals, weights)
        title = clean_title(result["title"], max_title_words) or fallback_title(str(cand.get("text") or ""), max_title_words)
        reason = clean_reason(result["reason"])
        start = float(cand["start"])
        end = float(cand["end"])
        scored.append(
            {
                "candidate_id": cid,
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(end - start, 3),
                "score": final_score,
                "signals": {name: (round(float(value), 4) if value is not None else None) for name, value in signals.items()},
                "weights_used": {name: round(float(weight), 4) for name, weight in effective.items()},
                "llm_scores": result["scores"],
                "title": title,
                "reason": reason,
                "text": str(cand.get("text") or ""),
                "speech_density": cand.get("speech_density"),
                "sentence_start": cand.get("sentence_start"),
                "sentence_end": cand.get("sentence_end"),
            }
        )

    selected = select_clips(
        scored,
        max_clips=max_clips,
        min_score=min_score,
        min_gap_seconds=min_gap_seconds,
    )
    above_min = sum(1 for clip in scored if float(clip["score"]) >= min_score)
    cand_stats = cand_payload.get("stats") or {}
    payload: dict[str, Any] = {
        "video_id": video_id,
        "title": video_title,
        "created_at": now_iso(),
        "video_duration": video_duration,
        "settings": {
            "llm_model": model,
            "max_clips": max_clips,
            "min_score": min_score,
            "min_gap_seconds": min_gap_seconds,
            "max_llm_candidates": max_llm_candidates,
            "min_speech_density": min_speech_density,
            "max_title_words": max_title_words,
            "llm_temperature": temperature,
            "llm_num_ctx": num_ctx,
            "llm_max_tokens": num_predict,
            "llm_max_retries": max_retries,
            "weights": {str(k): float(v) for k, v in weights.items()},
            "llm_weights": {str(k): float(v) for k, v in llm_weights.items()},
            "segments": cand_payload.get("settings"),
        },
        "stats": {
            "word_count": cand_stats.get("word_count"),
            "sentence_count": cand_stats.get("sentence_count"),
            "candidate_count": len(candidates),
            "llm_candidates": len(llm_candidates),
            "llm_scored": len(llm_results),
            "llm_reused": reused,
            "llm_requests": calls,
            "llm_failed": failed,
            "scored_count": len(scored),
            "best_score": max((c["score"] for c in scored), default=None),
            "above_min_score": above_min,
            "selected_count": len(selected),
            "heatmap_available": bool(heatmap),
            "audio_available": audio_payload is not None,
            "candidates_rebuilt": candidates_built,
            "audio_rebuilt": audio_built,
        },
        "clips": selected,
    }
    out_path = ranked_path(work_dir)
    had_ranked = out_path.is_file()
    write_json(out_path, payload)
    logger.info(
        "Scoring done: %d candidate(s), %d sent to LLM (%d reused, %d request(s), %d failed) -> "
        "%d scored, %d above %.2f -> %d selected -> %s",
        len(candidates),
        len(llm_candidates),
        reused,
        calls,
        len(failed),
        len(scored),
        above_min,
        min_score,
        len(selected),
        out_path,
    )
    cached = (not force) and had_ranked and calls == 0
    return ScoreResult(payload, out_path, calls=calls, reused=reused, cached=cached)
