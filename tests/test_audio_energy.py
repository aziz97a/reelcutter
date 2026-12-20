"""Unit tests for reelcutter.audio_energy (frame RMS, normalisation, window scores)."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import pytest

from reelcutter.audio_energy import (
    FRAME_SECONDS,
    NEUTRAL_SCORE,
    _decode_pcm,
    analyze_audio,
    compute_frame_rms,
    percentile_normalize,
    score_audio_windows,
    window_stats,
)
from reelcutter.utils import StageError

SAMPLE_RATE = 16000


def write_wav(
    path: Path,
    parts: list[tuple[float, float]],
    *,
    sample_rate: int = SAMPLE_RATE,
    channels: int = 1,
    sample_width: int = 2,
) -> Path:
    """Write a 440 Hz test tone; ``parts`` is a list of ``(seconds, amplitude)``."""
    frames = bytearray()
    phase = 0.0
    for seconds, amplitude in parts:
        count = int(round(seconds * sample_rate))
        for _ in range(count):
            value = amplitude * math.sin(phase)
            phase += 2.0 * math.pi * 440.0 / sample_rate
            if sample_width == 1:
                sample = struct.pack("<B", max(0, min(255, int(round(128 + value * 127)))))
            elif sample_width == 2:
                sample = struct.pack("<h", max(-32768, min(32767, int(round(value * 32767)))))
            elif sample_width == 4:
                sample = struct.pack("<i", max(-(2**31), min(2**31 - 1, int(round(value * 2147483647)))))
            else:  # pragma: no cover - test helper
                raise ValueError(sample_width)
            frames.extend(sample * channels)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sample_width)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(frames))
    return path


class TestDecodePcm:
    def test_8_16_32_bit_samples(self) -> None:
        assert _decode_pcm(bytes([128, 128]), 1).tolist() == [0.0, 0.0]
        assert _decode_pcm(bytes([255]), 1).tolist() == [127.0 / 128.0]
        assert _decode_pcm(struct.pack("<hh", 16384, -16384), 2).tolist() == [0.5, -0.5]
        assert _decode_pcm(struct.pack("<i", 1073741824), 4).tolist() == [0.5]

    def test_unsupported_width_raises(self) -> None:
        with pytest.raises(StageError, match="sample width"):
            _decode_pcm(b"\x00\x00\x00", 3)


class TestComputeFrameRms:
    def test_constant_tone_rms_matches_amplitude(self, tmp_path: Path) -> None:
        wav = write_wav(tmp_path / "tone.wav", [(2.0, 0.5)])
        frames = compute_frame_rms(wav)
        assert len(frames) == 4
        expected = 0.5 / math.sqrt(2.0)
        for value in frames:
            assert value == pytest.approx(expected, abs=0.01)

    def test_partial_last_frame_is_included(self, tmp_path: Path) -> None:
        wav = write_wav(tmp_path / "short.wav", [(0.75, 0.4)])
        frames = compute_frame_rms(wav)
        assert len(frames) == math.ceil(0.75 / FRAME_SECONDS)
        assert frames[-1] == pytest.approx(0.4 / math.sqrt(2.0), abs=0.01)

    def test_silence_is_zero_and_stereo_is_averaged(self, tmp_path: Path) -> None:
        silent = write_wav(tmp_path / "silent.wav", [(1.0, 0.0)])
        assert compute_frame_rms(silent) == [0.0, 0.0]
        stereo = write_wav(tmp_path / "stereo.wav", [(1.0, 0.5)], channels=2)
        frames = compute_frame_rms(stereo)
        assert len(frames) == 2
        assert all(value == pytest.approx(0.5 / math.sqrt(2.0), abs=0.01) for value in frames)

    def test_chunked_reading_gives_same_result_as_single_chunk(self, tmp_path: Path) -> None:
        wav = write_wav(tmp_path / "mixed.wav", [(0.6, 0.5), (0.4, 0.0), (0.5, 0.2)])
        chunked = compute_frame_rms(wav, chunk_seconds=0.5)
        whole = compute_frame_rms(wav, chunk_seconds=60.0)
        assert chunked == pytest.approx(whole, abs=1e-6)
        assert len(chunked) == 3

    def test_missing_file_and_unsupported_width_raise_stage_error(self, tmp_path: Path) -> None:
        with pytest.raises(StageError, match="Could not read audio"):
            compute_frame_rms(tmp_path / "missing.wav")
        bad = write_wav(tmp_path / "bad.wav", [(0.1, 0.5)], sample_width=1)
        assert compute_frame_rms(bad)  # 8-bit is supported
        bad3 = tmp_path / "bad3.wav"
        write_wav(bad3, [(0.1, 0.5)])
        # Rewrite header with 24 bits per sample (3-byte width, unsupported by _decode_pcm).
        raw = bytearray(bad3.read_bytes())
        raw[34] = 24
        bad3.write_bytes(bytes(raw))
        with pytest.raises(StageError, match="sample width"):
            compute_frame_rms(bad3)


class TestPercentileNormalize:
    def test_monotonic_and_clamped_to_unit_range(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        result = percentile_normalize(values)
        assert len(result) == len(values)
        assert all(0.0 <= v <= 1.0 for v in result)
        assert result == sorted(result)
        assert result[0] == 0.0 and result[-1] == 1.0
        assert any(0.0 < v < 1.0 for v in result)

    def test_degenerate_inputs_are_neutral(self) -> None:
        assert percentile_normalize([]) == []
        assert percentile_normalize([5.0]) == [NEUTRAL_SCORE]
        assert percentile_normalize([2.0, 2.0, 2.0]) == [NEUTRAL_SCORE] * 3

    def test_custom_percentiles(self) -> None:
        assert percentile_normalize([0.0, 10.0], low_pct=0.0, high_pct=100.0) == [0.0, 1.0]


class TestWindowStats:
    def test_overlapping_frames(self) -> None:
        frames = [0.1, 0.2, 0.3, 0.4, 0.5]
        stats = window_stats(frames, 0.0, 1.0)
        assert stats is not None
        assert stats["frames"] == 2
        assert stats["mean"] == pytest.approx(0.15)
        stats = window_stats(frames, 0.6, 1.1)
        assert stats is not None
        assert stats["frames"] == 2
        assert stats["mean"] == pytest.approx(0.25)

    def test_no_frames_returns_none(self) -> None:
        assert window_stats([], 0.0, 1.0) is None
        assert window_stats([0.1, 0.2], 1.0, 1.0) is None
        assert window_stats([0.1, 0.2], 5.0, 6.0) is None


class TestScoreAudioWindows:
    def _candidates(self) -> list[dict[str, object]]:
        return [
            {"id": "c1", "start": 0.0, "end": 2.0},
            {"id": "c2", "start": 2.0, "end": 4.0},
            {"id": "c3", "start": 4.0, "end": 6.0},
        ]

    def test_louder_window_scores_higher(self, tmp_path: Path) -> None:
        wav = write_wav(tmp_path / "energy.wav", [(2.0, 0.8), (2.0, 0.1), (2.0, 0.0)])
        frames = compute_frame_rms(wav)
        result = score_audio_windows(self._candidates(), frames)
        assert set(result) == {"c1", "c2", "c3"}
        for entry in result.values():
            assert 0.0 <= entry["score"] <= 1.0
            assert entry["frames"] == 4
        assert result["c1"]["score"] > result["c2"]["score"]
        assert result["c2"]["score"] > result["c3"]["score"]
        # Constant tones have no loudness variation, so std_norm is neutral (0.5).
        assert result["c1"]["mean_norm"] == 1.0 and result["c1"]["std_norm"] == NEUTRAL_SCORE
        assert result["c1"]["score"] == round(0.7 * 1.0 + 0.3 * NEUTRAL_SCORE, 4)
        assert result["c3"]["mean_norm"] == 0.0
        assert result["c3"]["score"] == round(0.7 * 0.0 + 0.3 * NEUTRAL_SCORE, 4)

    def test_single_candidate_gets_neutral_score(self, tmp_path: Path) -> None:
        wav = write_wav(tmp_path / "one.wav", [(1.0, 0.5)])
        result = score_audio_windows([{"id": "c1", "start": 0.0, "end": 1.0}], compute_frame_rms(wav))
        assert result["c1"]["mean_norm"] == NEUTRAL_SCORE
        assert result["c1"]["std_norm"] == NEUTRAL_SCORE
        assert result["c1"]["score"] == NEUTRAL_SCORE

    def test_windows_without_frames_have_none_score(self) -> None:
        frames = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        candidates = [{"id": "c1", "start": 0.0, "end": 1.0}, {"id": "c2", "start": 50.0, "end": 60.0}]
        result = score_audio_windows(candidates, frames)
        assert result["c1"]["score"] is not None
        assert result["c2"] == {"mean": None, "std": None, "frames": 0, "mean_norm": None, "std_norm": None, "score": None}

    def test_empty_frames(self) -> None:
        result = score_audio_windows(self._candidates(), [])
        assert all(entry["score"] is None for entry in result.values())


class TestAnalyzeAudio:
    def test_payload_structure(self, tmp_path: Path) -> None:
        wav = write_wav(tmp_path / "audio.wav", [(3.0, 0.5), (3.0, 0.1)])
        candidates = [{"id": "c1", "start": 0.0, "end": 3.0}, {"id": "c2", "start": 3.0, "end": 6.0}]
        payload = analyze_audio(wav, candidates)
        assert payload["frame_seconds"] == FRAME_SECONDS
        assert payload["overall"]["frame_count"] == 12
        assert payload["overall"]["audio_seconds"] == pytest.approx(6.0)
        assert payload["overall"]["max_rms"] > payload["overall"]["mean_rms"] > 0
        assert [w["candidate_id"] for w in payload["windows"]] == ["c1", "c2"]
        assert payload["windows"][0]["start"] == 0.0 and payload["windows"][0]["end"] == 3.0
        assert payload["windows"][0]["score"] > payload["windows"][1]["score"]
        assert "created_at" in payload
