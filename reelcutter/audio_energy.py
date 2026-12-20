"""Audio energy signal: short-time loudness and loudness variation per window.

The 16 kHz mono WAV extracted for transcription is read in chunks with the
standard ``wave`` module and numpy. The signal is the classic RMS energy per
``FRAME_SECONDS`` frame. For each candidate window we measure the mean RMS
(loud, engaged delivery, laughter) and the RMS standard deviation (dynamic
variation), normalise both across the windows of the video (percentile based)
and combine them into one 0-1 score:

    audio_score = 0.7 * normalised(mean RMS) + 0.3 * normalised(std of RMS)

Everything here is pure except :func:`compute_frame_rms` (reads the WAV) and
:func:`analyze_audio` (builds the JSON-ready payload).
"""

from __future__ import annotations

import math
import wave
from typing import Any, Mapping, Sequence

import numpy as np

from .utils import StageError, now_iso

#: Length of one RMS analysis frame in seconds.
FRAME_SECONDS = 0.5
#: Share of the mean-loudness component in the audio score.
MEAN_WEIGHT = 0.7
#: Share of the loudness-variation component in the audio score.
STD_WEIGHT = 0.3
#: Percentiles used to normalise RMS values across the windows of one video.
LOW_PERCENTILE = 10.0
HIGH_PERCENTILE = 90.0
#: Neutral score used when a normalisation range cannot be computed.
NEUTRAL_SCORE = 0.5


def _decode_pcm(raw: bytes, sample_width: int) -> np.ndarray:
    """Convert raw little-endian PCM bytes to float32 samples in [-1, 1]."""
    if sample_width == 1:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if sample_width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sample_width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    raise StageError(
        "score",
        f"Unsupported WAV sample width: {sample_width} bytes.",
        hint="Re-run the transcribe stage so audio_16k.wav is regenerated as 16-bit PCM.",
    )


def compute_frame_rms(
    wav_path: Any,
    *,
    frame_seconds: float = FRAME_SECONDS,
    chunk_seconds: float = 60.0,
) -> list[float]:
    """Return the RMS loudness of every ``frame_seconds`` frame of a WAV file.

    Reads the file in chunks (constant memory) and averages multi-channel
    audio to mono. The final partial frame, if any, is included.

    Raises:
        StageError: If the file cannot be read or uses an unsupported format.
    """
    frames: list[float] = []
    try:
        with wave.open(str(wav_path), "rb") as handle:
            sample_rate = handle.getframerate()
            channels = max(1, handle.getnchannels())
            sample_width = handle.getsampwidth()
            if sample_rate <= 0:
                raise StageError("score", f"Invalid sample rate in {wav_path}: {sample_rate}")
            frame_samples = max(1, int(round(sample_rate * float(frame_seconds))))
            chunk_frames = max(frame_samples, int(sample_rate * float(chunk_seconds)))
            carry = np.zeros(0, dtype=np.float32)
            while True:
                raw = handle.readframes(chunk_frames)
                if not raw:
                    break
                data = _decode_pcm(raw, sample_width)
                if channels > 1:
                    usable = (data.size // channels) * channels
                    data = data[:usable].reshape(-1, channels).mean(axis=1)
                if carry.size:
                    data = np.concatenate([carry, data])
                full = data.size // frame_samples
                if full:
                    blocks = data[: full * frame_samples].reshape(full, frame_samples)
                    rms = np.sqrt(np.mean(blocks.astype(np.float64) ** 2, axis=1))
                    frames.extend(float(v) for v in rms)
                carry = data[full * frame_samples :]
            if carry.size:
                frames.append(float(np.sqrt(np.mean(carry.astype(np.float64) ** 2))))
    except StageError:
        raise
    except (wave.Error, OSError, EOFError) as exc:
        raise StageError(
            "score",
            f"Could not read audio file {wav_path}: {type(exc).__name__}: {exc}",
            hint="Delete audio_16k.wav and re-run the transcribe stage to extract it again.",
        ) from exc
    return frames


def percentile_normalize(
    values: Sequence[float],
    *,
    low_pct: float = LOW_PERCENTILE,
    high_pct: float = HIGH_PERCENTILE,
) -> list[float]:
    """Scale values to 0-1 using the ``low_pct``..``high_pct`` percentile range.

    Values below the low percentile become 0 and values above the high
    percentile become 1. Degenerate input (fewer than two values, or all values
    equal) returns :data:`NEUTRAL_SCORE` for every entry so the signal stays
    neutral instead of inventing a ranking.
    """
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return [NEUTRAL_SCORE] * int(arr.size)
    low = float(np.percentile(arr, low_pct))
    high = float(np.percentile(arr, high_pct))
    span = high - low
    if span < 1e-9:
        return [NEUTRAL_SCORE] * int(arr.size)
    return [float(min(1.0, max(0.0, (v - low) / span))) for v in arr]


def window_stats(
    frame_rms: Sequence[float],
    start: float,
    end: float,
    *,
    frame_seconds: float = FRAME_SECONDS,
) -> dict[str, Any] | None:
    """Mean/std RMS of the frames overlapping ``[start, end]``.

    Returns ``None`` when the window has no frames (e.g. empty audio).
    """
    if not frame_rms or end <= start:
        return None
    i0 = max(0, int(math.floor(start / frame_seconds)))
    i1 = min(len(frame_rms), int(math.ceil(end / frame_seconds)))
    if i1 <= i0:
        return None
    chunk = np.asarray(frame_rms[i0:i1], dtype=np.float64)
    if chunk.size == 0:
        return None
    return {"mean": float(chunk.mean()), "std": float(chunk.std()), "frames": int(chunk.size), "i0": i0, "i1": i1}


def score_audio_windows(
    candidates: Sequence[Mapping[str, Any]],
    frame_rms: Sequence[float],
    *,
    frame_seconds: float = FRAME_SECONDS,
) -> dict[str, dict[str, Any]]:
    """Compute the normalised audio score for every candidate window.

    Returns a dict keyed by candidate id with ``mean``, ``std``, ``frames``,
    ``mean_norm``, ``std_norm`` and ``score`` (``None`` when no frames overlap).
    """
    stats: dict[str, dict[str, Any] | None] = {}
    for cand in candidates:
        cid = str(cand["id"])
        stats[cid] = window_stats(frame_rms, float(cand["start"]), float(cand["end"]), frame_seconds=frame_seconds)

    ids = [cid for cid, st in stats.items() if st is not None]
    result: dict[str, dict[str, Any]] = {}
    if not ids:
        for cid in stats:
            result[cid] = {"mean": None, "std": None, "frames": 0, "mean_norm": None, "std_norm": None, "score": None}
        return result

    mean_norm = percentile_normalize([float(stats[cid]["mean"]) for cid in ids])
    std_norm = percentile_normalize([float(stats[cid]["std"]) for cid in ids])
    for cid, m_norm, s_norm in zip(ids, mean_norm, std_norm):
        st = stats[cid]
        assert st is not None
        score = MEAN_WEIGHT * m_norm + STD_WEIGHT * s_norm
        result[cid] = {
            "mean": round(float(st["mean"]), 6),
            "std": round(float(st["std"]), 6),
            "frames": int(st["frames"]),
            "mean_norm": round(m_norm, 4),
            "std_norm": round(s_norm, 4),
            "score": round(max(0.0, min(1.0, score)), 4),
        }
    for cid, st in stats.items():
        if st is None:
            result[cid] = {"mean": None, "std": None, "frames": 0, "mean_norm": None, "std_norm": None, "score": None}
    return result


def analyze_audio(
    wav_path: Any,
    candidates: Sequence[Mapping[str, Any]],
    *,
    frame_seconds: float = FRAME_SECONDS,
) -> dict[str, Any]:
    """Compute the full ``audio_energy.json`` payload for a WAV and candidates."""
    frame_rms = compute_frame_rms(wav_path, frame_seconds=frame_seconds)
    per_window = score_audio_windows(candidates, frame_rms, frame_seconds=frame_seconds)
    windows: list[dict[str, Any]] = []
    for cand in candidates:
        cid = str(cand["id"])
        entry: dict[str, Any] = {
            "candidate_id": cid,
            "start": float(cand["start"]),
            "end": float(cand["end"]),
        }
        entry.update(per_window.get(cid, {"score": None}))
        windows.append(entry)
    overall: dict[str, Any] = {"frame_count": len(frame_rms)}
    if frame_rms:
        arr = np.asarray(frame_rms, dtype=np.float64)
        overall.update(
            {
                "audio_seconds": round(len(frame_rms) * float(frame_seconds), 3),
                "mean_rms": round(float(arr.mean()), 6),
                "max_rms": round(float(arr.max()), 6),
                "p10": round(float(np.percentile(arr, LOW_PERCENTILE)), 6),
                "p90": round(float(np.percentile(arr, HIGH_PERCENTILE)), 6),
            }
        )
    return {
        "created_at": now_iso(),
        "frame_seconds": float(frame_seconds),
        "overall": overall,
        "windows": windows,
    }
