"""Stage 2 - transcription with faster-whisper (word timestamps -> transcript.json).

Design notes:

* Audio is first extracted to a 16 kHz mono WAV with FFmpeg (faster than
  letting Whisper decode the video container).
* GPU (``cuda``) is tried first with the configured compute type. ANY failure
  (missing CUDA 12 DLLs, cuDNN mismatch, out of memory, ...) automatically
  falls back to CPU with ``int8`` and logs a clear warning.
* The model is deleted and ``gc.collect()`` is called afterwards so VRAM is
  free before the LLM scoring stage starts (stages run strictly sequentially).
* ``transcript.json`` is written atomically; a crash never leaves a broken file.
"""

from __future__ import annotations

from .progress import report

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich import box
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from .config import Config
from .download import load_download
from .utils import (
    file_signature,
    StageError,
    console,
    fmt_time,
    free_memory,
    get_logger,
    now_iso,
    prepare_cuda_dlls,
    read_json,
    run_ffmpeg,
    write_json,
)

#: Friendly language names accepted on the CLI / config.
_LANGUAGE_ALIASES = {
    "english": "en",
    "arabic": "ar",
    "turkish": "tr",
    "french": "fr",
    "spanish": "es",
    "german": "de",
    "auto": None,
    "detect": None,
}


@dataclass
class TranscriptResult:
    """Outcome of the transcription stage."""

    data: dict[str, Any]
    path: Path
    cached: bool = False


def transcript_path(work_dir: Path) -> Path:
    """Path of ``transcript.json`` inside a work directory."""
    return Path(work_dir) / "transcript.json"


def audio_path(work_dir: Path) -> Path:
    """Path of the 16 kHz mono WAV used for transcription."""
    return Path(work_dir) / "audio_16k.wav"


def normalize_language(value: str | None) -> str | None:
    """Normalise a language override (``"Arabic"`` -> ``"ar"``; ``"auto"`` -> ``None``)."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[text]
    return text


def extract_audio(video_path: Path, wav_path: Path, *, force: bool = False, stage: str = "transcribe") -> Path:
    """Extract 16 kHz mono PCM audio from a video file with FFmpeg.

    Reuses an existing WAV when it is newer than the video (unless ``force``).
    """
    video_path = Path(video_path)
    wav_path = Path(wav_path)
    if not force and wav_path.is_file() and wav_path.stat().st_size > 44:
        try:
            if wav_path.stat().st_mtime >= video_path.stat().st_mtime:
                get_logger().debug("Reusing extracted audio: %s", wav_path)
                return wav_path
        except OSError:
            pass
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = wav_path.with_name(f"{wav_path.stem}.tmp{wav_path.suffix}")
    try:
        run_ffmpeg(
            [
                "-i", str(video_path),
                "-vn",
                "-ac", "1",
                "-ar", "16000",
                "-c:a", "pcm_s16le",
                "-f", "wav",
                str(tmp),
            ],
            stage=stage,
        )
        os.replace(tmp, wav_path)
    except StageError:
        raise
    except OSError as exc:
        raise StageError(stage, f"Could not extract audio from {video_path}: {exc}") from exc
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return wav_path


def _word_to_dict(word: Any) -> dict[str, Any] | None:
    """Convert a faster-whisper word into a JSON-friendly dict (or None to skip)."""
    text = (getattr(word, "word", "") or "").strip()
    if not text:
        return None
    start = getattr(word, "start", None)
    end = getattr(word, "end", None)
    if start is None or end is None:
        return None
    try:
        entry = {
            "start": round(float(start), 3),
            "end": round(max(float(end), float(start)), 3),
            "word": text,
        }
        prob = getattr(word, "probability", None)
        if prob is not None:
            entry["probability"] = round(float(prob), 4)
    except (TypeError, ValueError):
        return None
    return entry


def _segment_to_dict(segment: Any) -> dict[str, Any]:
    """Convert a faster-whisper segment (with words) into a JSON-friendly dict."""
    words: list[dict[str, Any]] = []
    for word in getattr(segment, "words", None) or []:
        entry = _word_to_dict(word)
        if entry is not None:
            words.append(entry)
    start = round(float(segment.start), 3)
    end = round(float(max(segment.end, segment.start)), 3)
    return {
        "id": int(getattr(segment, "id", len(words))),
        "start": start,
        "end": end,
        "text": (getattr(segment, "text", "") or "").strip(),
        "words": words,
    }


def _transcribe_with_model(
    model_cls: Any,
    model_name: str,
    device: str,
    compute_type: str,
    wav_path: Path,
    cfg: Config,
    *,
    language: str | None,
    cpu_threads: int,
    model_root: str | None,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Load the model and transcribe the WAV; returns the transcript payload."""
    logger.info("Loading faster-whisper '%s' on %s (%s) ...", model_name, device, compute_type)
    if device == "cuda":
        import ctranslate2

        count = int(ctranslate2.get_cuda_device_count())
        if count < 1:
            raise RuntimeError("CUDA device not available to CTranslate2")
    model = None
    try:
        model = model_cls(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads if device == "cpu" else 0,
            download_root=model_root,
        )
        segments_iter, info = model.transcribe(
            str(wav_path),
            language=language,
            beam_size=int(cfg.get("transcribe.beam_size", 5)),
            word_timestamps=True,
            vad_filter=bool(cfg.get("transcribe.vad_filter", True)),
        )
        total = float(getattr(info, "duration", 0.0) or 0.0)
        segments: list[dict[str, Any]] = []
        progress = Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        )
        with progress:
            task = progress.add_task(f"Transcribing [{device}/{compute_type}]", total=total or None)
            reached = 0.0
            for segment in segments_iter:
                segments.append(_segment_to_dict(segment))
                if total > 0:
                    target = min(float(segment.end), total)
                    if target > reached:
                        progress.update(task, advance=target - reached)
                        reached = target
                        report(reached, total)
                else:
                    progress.advance(task, 1.0)
        return {
            "video_id": Path(wav_path).parent.name,
            "language": getattr(info, "language", None) or language,
            "language_probability": round(float(getattr(info, "language_probability", 0.0) or 0.0), 4),
            "duration": round(total, 3),
            "model": model_name,
            "device": device,
            "compute_type": compute_type,
            "word_timestamps": True,
            "vad_filter": bool(cfg.get("transcribe.vad_filter", True)),
            "created_at": now_iso(),
            "segments": segments,
        }
    finally:
        # Free VRAM / RAM before the next stage (LLM scoring) starts.
        del model
        free_memory()


def transcribe(
    work_dir: Path,
    cfg: Config,
    *,
    force: bool = False,
    language: str | None = None,
    logger: logging.Logger | None = None,
) -> TranscriptResult:
    """Transcribe the cached download of ``work_dir`` and write ``transcript.json``.

    Args:
        work_dir: Per-video work directory (must contain a cached download).
        cfg: Effective configuration.
        force: Ignore an existing ``transcript.json`` and re-run.
        language: Optional language code override (else ``transcribe.language``, else auto-detect).
        logger: Optional logger.

    Raises:
        StageError: If no download exists or transcription fails on every device.
    """
    logger = logger or get_logger()
    work_dir = Path(work_dir)
    out_path = transcript_path(work_dir)
    video_path = load_download(work_dir).video_path
    source = file_signature(video_path)
    model_name = str(cfg.get("transcribe.model", "small"))
    lang = normalize_language(language if language is not None else cfg.get("transcribe.language"))
    settings = cfg.section("transcribe").copy()
    settings["language"] = lang
    key = {"source": source, "settings": settings}
    previous = read_json(out_path) if out_path.is_file() and not force else {}
    if previous.get("cache_key") == key and isinstance(previous.get("segments"), list):
        logger.info("Using cached transcript: %s", out_path)
        return TranscriptResult(previous, out_path, cached=True)

    # Re-extract even for backdated replacements and interrupted previous runs.
    wav_path = extract_audio(video_path, audio_path(work_dir), force=True)
    preferred_device = str(cfg.get("transcribe.device", "cuda")).strip().lower() or "cuda"
    cuda_compute = str(cfg.get("transcribe.compute_type", "int8_float16"))
    cpu_compute = str(cfg.get("transcribe.cpu_compute_type", "int8"))
    cpu_threads = int(cfg.get("transcribe.cpu_threads", 0) or 0)
    model_root = cfg.get("transcribe.download_root")
    model_root_str = str(Path(str(model_root)).expanduser()) if model_root else None

    if preferred_device == "cpu":
        attempts: list[tuple[str, str]] = [("cpu", cpu_compute)]
    else:
        attempts = [(preferred_device, cuda_compute), ("cpu", cpu_compute)]

    if any(device == "cuda" for device, _ in attempts):
        dll_dirs = prepare_cuda_dlls()
        if dll_dirs:
            logger.debug("CUDA DLL folders registered: %s", ", ".join(str(d) for d in dll_dirs))

    # Import after DLL folders are registered: ctranslate2 loads its CUDA
    # backend lazily and needs to find cublas/cudnn DLLs.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from faster_whisper import WhisperModel

    result: dict[str, Any] | None = None
    errors: list[str] = []
    for index, (device, compute_type) in enumerate(attempts):
        is_last = index == len(attempts) - 1
        try:
            result = _transcribe_with_model(
                WhisperModel,
                model_name,
                device,
                compute_type,
                wav_path,
                cfg,
                language=lang,
                cpu_threads=cpu_threads,
                model_root=model_root_str,
                logger=logger,
            )
            break
        except Exception as exc:  # noqa: BLE001 - any backend failure should trigger the fallback
            errors.append(f"{device}/{compute_type}: {type(exc).__name__}: {exc}")
            if device == "cuda" and not is_last:
                logger.warning(
                    "CUDA transcription failed (%s: %s). Falling back to CPU '%s' automatically...",
                    type(exc).__name__,
                    exc,
                    cpu_compute,
                )
                continue
            hint = (
                "First run downloads the model from Hugging Face, so check your internet connection. "
                "Try a smaller model (--whisper-model base) or force CPU (set transcribe.device: cpu in config.yaml)."
            )
            raise StageError(
                "transcribe",
                f"Transcription failed on {device}/{compute_type}: {type(exc).__name__}: {exc}",
                hint=hint,
            ) from exc
        finally:
            free_memory()

    if result is None:
        raise StageError("transcribe", "Transcription failed: " + "; ".join(errors))

    result["cache_key"] = key
    write_json(out_path, result)
    segments = result["segments"]
    word_count = sum(len(seg.get("words") or []) for seg in segments)
    logger.info(
        "Transcription done on %s (%s): language=%s (p=%.2f), %d segments, %d words, %s audio -> %s",
        result["device"],
        result["compute_type"],
        result["language"],
        result["language_probability"],
        len(segments),
        word_count,
        fmt_time(result["duration"]),
        out_path,
    )
    logger.info("Whisper model unloaded; GPU/CPU memory freed.")
    return TranscriptResult(result, out_path, cached=False)


def render_transcript_preview(
    data: dict[str, Any],
    path: Path | None = None,
    *,
    max_segments: int = 12,
    out_console: Any = None,
) -> None:
    """Print a rich summary of a transcript and the first ``max_segments`` segments."""
    out = out_console or console
    segments = data.get("segments") or []
    word_count = sum(len(seg.get("words") or []) for seg in segments)
    language = data.get("language") or "?"
    prob = data.get("language_probability")
    prob_txt = f" (p={float(prob):.2f})" if isinstance(prob, (int, float)) else ""
    out.print(
        f"[bold]Transcript[/]: {len(segments)} segments, {word_count} words, "
        f"language [cyan]{language}[/]{prob_txt}, duration {fmt_time(data.get('duration'))} "
        f"[dim]({data.get('device', '?')}/{data.get('compute_type', '?')}, model {data.get('model', '?')})[/]"
    )
    if not segments:
        out.print("[yellow]No speech was recognised in this video.[/]")
        return
    shown = min(max_segments, len(segments))
    table = Table(box=box.SIMPLE_HEAVY, title=f"First {shown} of {len(segments)} segments")
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    table.add_column("Start", justify="right", no_wrap=True)
    table.add_column("End", justify="right", no_wrap=True)
    table.add_column("Text", overflow="fold")
    for seg in segments[:shown]:
        table.add_row(
            str(seg.get("id", "")),
            fmt_time(seg.get("start")),
            fmt_time(seg.get("end")),
            str(seg.get("text") or ""),
        )
    out.print(table)
    if len(segments) > shown:
        out.print(f"[dim]... {len(segments) - shown} more segments[/]")
    if path is not None:
        out.print(f"[dim]Full transcript: {path}[/]")
