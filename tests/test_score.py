"""Unit tests for reelcutter.score (signals, selection, caching, orchestration)."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from reelcutter import score as score_stage
from reelcutter import transcribe as transcribe_stage
from reelcutter.config import DEFAULTS, Config, deep_merge
from reelcutter.llm import LLMError, LLMFormatError
from reelcutter.score import (
    ScoreResult,
    _valid_cached_entry,
    audio_energy_path,
    clips_conflict,
    fallback_title,
    heatmap_scores,
    llm_scores_path,
    normalized_weights,
    ranked_path,
    select_clips,
    select_for_llm,
    weighted_total,
)
from reelcutter.utils import StageError, read_json, write_json

SAMPLE_RATE = 16000


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_cfg(tmp_path: Path, **overrides: object) -> Config:
    data = deep_merge(DEFAULTS, {"paths": {"work_dir": str(tmp_path / "work"), "output_dir": str(tmp_path / "out")}})
    cfg = Config(data, tmp_path)
    cfg.apply_overrides(overrides)
    return cfg


def answer_json(scores: tuple[int, int, int, int] = (8, 7, 9, 6), title: str = "Clip title", reason: str = "Nice moment.") -> str:
    return json.dumps(
        {
            "hook": scores[0],
            "standalone": scores[1],
            "emotion_or_value": scores[2],
            "ending": scores[3],
            "title": title,
            "reason": reason,
        }
    )


class FakeClient:
    """In-memory LLM client: answers are produced by ``responder(messages, call_index)``."""

    def __init__(
        self,
        responder: Callable[[list[dict[str, str]], int], Any] | None = None,
        *,
        available: bool = True,
    ) -> None:
        self.responder = responder or (lambda messages, index: answer_json())
        self.available = available
        self.calls: list[dict[str, Any]] = []
        self.unloaded: list[str] = []
        self.available_checks: list[str] = []

    def model_available(self, model: str) -> bool:
        self.available_checks.append(model)
        return self.available

    def chat_json(self, model: str, messages: list[dict[str, str]], **kwargs: Any) -> str:
        index = len(self.calls)
        self.calls.append({"model": model, "messages": messages, **kwargs})
        answer = self.responder(messages, index)
        if isinstance(answer, Exception):
            raise answer
        return str(answer)

    def unload(self, model: str) -> bool:
        self.unloaded.append(model)
        return True


def make_transcript(sentence_count: int = 25, *, step: float = 4.0, words_per_sentence: int = 5) -> dict[str, Any]:
    """Transcript with ``sentence_count`` sentences, each ``words_per_sentence`` words of 0.6 s."""
    segments = []
    for i in range(sentence_count):
        base = i * step
        words = []
        for j in range(words_per_sentence):
            start = round(base + 0.6 * j, 3)
            word = f"word{i}_{j}" + ("." if j == words_per_sentence - 1 else "")
            words.append({"start": start, "end": round(start + 0.6, 3), "word": word, "probability": 0.9})
        segments.append(
            {
                "id": i,
                "start": base,
                "end": round(base + 0.6 * words_per_sentence, 3),
                "text": " ".join(str(x["word"]) for x in words),
                "words": words,
            }
        )
    return {
        "video_id": "vidtest",
        "language": "en",
        "created_at": "2026-01-01T00:00:00+00:00",
        "duration": sentence_count * step,
        "segments": segments,
    }


def write_constant_wav(path: Path, parts: list[tuple[float, float]], *, sample_rate: int = SAMPLE_RATE) -> Path:
    """Write a WAV where each part is a constant DC level (RMS == amplitude)."""
    chunks = [np.full(int(round(seconds * sample_rate)), int(round(amplitude * 32767)), dtype="<i2") for seconds, amplitude in parts]
    pcm = np.concatenate(chunks).tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    return path


def make_workdir(
    tmp_path: Path,
    *,
    transcript: dict[str, Any] | None = None,
    with_audio: bool = True,
    with_heatmap: bool = True,
    with_info: bool = True,
) -> Path:
    work = tmp_path / "work" / "vidtest"
    work.mkdir(parents=True, exist_ok=True)
    write_json(work / "transcript.json", transcript if transcript is not None else make_transcript())
    if with_info:
        write_json(work / "info.json", {"id": "vidtest", "title": "Test Video", "duration": 100.0})
    if with_heatmap:
        points = [{"start_time": i * 10.0, "end_time": (i + 1) * 10.0, "value": round(0.1 * (i + 1), 2)} for i in range(10)]
        write_json(work / "heatmap.json", points)
    if with_audio:
        write_constant_wav(transcribe_stage.audio_path(work), [(30.0, 0.7), (30.0, 0.2), (40.0, 0.5)])
    return work


# --------------------------------------------------------------------------- #
# Signal 1: heatmap
# --------------------------------------------------------------------------- #
class TestHeatmapScores:
    def test_overlap_weighted_mean(self) -> None:
        candidates = [{"id": "c1", "start": 0.0, "end": 10.0}, {"id": "c2", "start": 10.0, "end": 20.0}]
        heatmap = [{"start_time": 0.0, "end_time": 5.0, "value": 1.0}, {"start_time": 5.0, "end_time": 10.0, "value": 0.0}]
        result = heatmap_scores(candidates, heatmap)
        assert result["c1"] == 0.5
        assert result["c2"] is None

    def test_missing_heatmap_returns_all_none(self) -> None:
        candidates = [{"id": "c1", "start": 0.0, "end": 10.0}]
        assert heatmap_scores(candidates, None) == {"c1": None}
        assert heatmap_scores(candidates, []) == {"c1": None}

    def test_values_above_one_are_rescaled_by_peak(self) -> None:
        candidates = [{"id": "c1", "start": 0.0, "end": 10.0}, {"id": "c2", "start": 10.0, "end": 20.0}]
        heatmap = [{"start_time": 0.0, "end_time": 10.0, "value": 10.0}, {"start_time": 10.0, "end_time": 20.0, "value": 5.0}]
        result = heatmap_scores(candidates, heatmap)
        assert result == {"c1": 1.0, "c2": 0.5}

    def test_bad_points_are_ignored(self) -> None:
        candidates = [{"id": "c1", "start": 0.0, "end": 10.0}]
        heatmap = [{"start_time": "x", "end_time": 5, "value": 1}, {"start_time": 0, "end_time": 10, "value": 0.4}]
        assert heatmap_scores(candidates, heatmap) == {"c1": 0.4}


# --------------------------------------------------------------------------- #
# Signal combination
# --------------------------------------------------------------------------- #
class TestWeights:
    def test_normalized_weights_renormalises_when_signal_missing(self) -> None:
        weights = {"llm": 0.5, "heatmap": 0.3, "audio": 0.2}
        signals = {"llm": 0.8, "heatmap": None, "audio": 0.2}
        effective = normalized_weights(signals, weights)
        assert effective["llm"] == pytest.approx(0.5 / 0.7)
        assert effective["audio"] == pytest.approx(0.2 / 0.7)
        assert "heatmap" not in effective
        assert sum(effective.values()) == pytest.approx(1.0)

    def test_zero_weights_fall_back_to_equal(self) -> None:
        effective = normalized_weights({"llm": 0.5, "audio": None}, {"llm": 0, "audio": 0})
        assert effective == {"llm": 1.0}
        effective = normalized_weights({"llm": 0.5, "audio": 0.2}, {})
        assert effective == {"llm": 0.5, "audio": 0.5}

    def test_no_available_signals(self) -> None:
        assert normalized_weights({"llm": None}, {"llm": 1.0}) == {}

    def test_weighted_total(self) -> None:
        weights = {"llm": 0.5, "heatmap": 0.3, "audio": 0.2}
        assert weighted_total({"llm": 0.8, "heatmap": 0.5, "audio": None}, weights) == 0.6875
        assert weighted_total({"llm": 1.5, "heatmap": 0.0, "audio": 0.0}, weights) == 0.5
        assert weighted_total({"llm": 1.5, "heatmap": 2.0, "audio": 3.0}, weights) == 1.0
        assert weighted_total({"llm": None, "heatmap": None, "audio": None}, weights) == 0.0


# --------------------------------------------------------------------------- #
# LLM pre-filter
# --------------------------------------------------------------------------- #
class TestSelectForLlm:
    def _candidates(self) -> list[dict[str, Any]]:
        return [
            {"id": "c1", "start": 0.0, "end": 40.0, "speech_density": 0.8},
            {"id": "c2", "start": 10.0, "end": 50.0, "speech_density": 0.1},
            {"id": "c3", "start": 20.0, "end": 60.0, "speech_density": 0.6},
            {"id": "c4", "start": 30.0, "end": 70.0, "speech_density": 0.9},
        ]

    def test_drops_low_speech_density(self) -> None:
        chosen = select_for_llm(self._candidates(), min_speech_density=0.35, max_candidates=60)
        assert [c["id"] for c in chosen] == ["c1", "c3", "c4"]

    def test_keeps_everything_when_all_below_threshold(self) -> None:
        candidates = [dict(c, speech_density=0.1) for c in self._candidates()]
        chosen = select_for_llm(candidates, min_speech_density=0.5, max_candidates=60)
        assert len(chosen) == 4

    def test_top_n_by_preliminary_score_in_video_order(self) -> None:
        candidates = self._candidates()
        heat = {"c1": 0.1, "c2": 0.9, "c3": 0.5, "c4": 0.8}
        chosen = select_for_llm(candidates, heat_scores=heat, weights={"heatmap": 0.3, "audio": 0.2}, max_candidates=2)
        # c2 is dropped by density; c4 (0.8) and c3 (0.5) beat c1 (0.1), returned in video order.
        assert [c["id"] for c in chosen] == ["c3", "c4"]

    def test_audio_and_heatmap_combined_for_preliminary(self) -> None:
        candidates = self._candidates()
        heat = {"c1": 0.2, "c2": 0.0, "c3": 0.9, "c4": 0.1}
        audio = {"c1": 0.9, "c2": 0.0, "c3": 0.0, "c4": 0.1}
        weights = {"heatmap": 0.3, "audio": 0.2}
        chosen = select_for_llm(candidates, heat_scores=heat, audio_scores=audio, weights=weights, max_candidates=1)
        # c3: .3*.9=.27; c1: .3*.2 + .2*.9 = .24 -> c3 wins
        assert [c["id"] for c in chosen] == ["c3"]

    def test_no_signals_uses_speech_density(self) -> None:
        chosen = select_for_llm(self._candidates(), max_candidates=1)
        assert [c["id"] for c in chosen] == ["c4"]

    def test_empty(self) -> None:
        assert select_for_llm([], max_candidates=10) == []


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
class TestSelection:
    def test_clips_conflict(self) -> None:
        a = {"start": 0.0, "end": 40.0}
        assert clips_conflict(a, {"start": 39.0, "end": 50.0}, 60.0) is True  # overlap
        assert clips_conflict(a, {"start": 70.0, "end": 100.0}, 60.0) is True  # gap 30 < 60
        assert clips_conflict(a, {"start": 100.0, "end": 140.0}, 60.0) is False  # gap 60 is allowed
        assert clips_conflict(a, {"start": 40.0, "end": 50.0}, 0.0) is False  # touching, no min gap
        assert clips_conflict(a, {"start": 40.0, "end": 50.0}, 1.0) is True

    def test_greedy_selection_order_and_renumbering(self) -> None:
        clips = [
            {"candidate_id": "b", "start": 10.0, "end": 50.0, "score": 0.80},
            {"candidate_id": "a", "start": 0.0, "end": 40.0, "score": 0.90},
            {"candidate_id": "c", "start": 100.0, "end": 140.0, "score": 0.70},
            {"candidate_id": "d", "start": 140.0, "end": 180.0, "score": 0.60},
            {"candidate_id": "e", "start": 300.0, "end": 340.0, "score": 0.95},
        ]
        chosen = select_clips(clips, max_clips=8, min_score=0.45, min_gap_seconds=60.0)
        assert [c["candidate_id"] for c in chosen] == ["e", "a", "c"]
        assert [c["index"] for c in chosen] == [1, 2, 3]

    def test_min_score_and_max_clips(self) -> None:
        clips = [
            {"candidate_id": "a", "start": 0.0, "end": 30.0, "score": 0.90},
            {"candidate_id": "b", "start": 100.0, "end": 130.0, "score": 0.50},
            {"candidate_id": "c", "start": 200.0, "end": 230.0, "score": 0.44},
        ]
        assert [c["candidate_id"] for c in select_clips(clips, min_score=0.45, min_gap_seconds=60.0)] == ["a", "b"]
        assert [c["candidate_id"] for c in select_clips(clips, max_clips=1, min_score=0.45, min_gap_seconds=60.0)] == ["a"]
        assert select_clips(clips, max_clips=0, min_score=0.45) == []

    def test_ties_prefer_earlier_start(self) -> None:
        clips = [
            {"candidate_id": "late", "start": 200.0, "end": 230.0, "score": 0.7},
            {"candidate_id": "early", "start": 0.0, "end": 30.0, "score": 0.7},
        ]
        chosen = select_clips(clips, min_score=0.1, min_gap_seconds=0.0)
        assert [c["candidate_id"] for c in chosen] == ["early", "late"]


# --------------------------------------------------------------------------- #
# Cache helpers
# --------------------------------------------------------------------------- #
class TestCacheHelpers:
    def _entry(self) -> dict[str, Any]:
        return {
            "model": "m",
            "text_hash": "x",
            "scores": {"hook": 8, "standalone": 7, "emotion_or_value": 9, "ending": 6},
            "title": "t",
            "reason": "r",
            "elapsed": 1.0,
            "scored_at": "2026-01-01T00:00:00+00:00",
        }

    def test_valid_entry(self) -> None:
        assert _valid_cached_entry(self._entry(), "m") is True
        assert _valid_cached_entry(self._entry(), "other") is False

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda e: e.update(scores={**e["scores"], "hook": True}),
            lambda e: e.update(scores={**e["scores"], "hook": 11}),
            lambda e: e.update(scores={**e["scores"], "hook": "8"}),
            lambda e: e["scores"].pop("ending"),
            lambda e: e.update(title=5),
            lambda e: e.pop("scores"),
        ],
    )
    def test_invalid_entries(self, mutate: Callable[[dict[str, Any]], Any]) -> None:
        entry = self._entry()
        mutate(entry)
        assert _valid_cached_entry(entry, "m") is False
        assert _valid_cached_entry("not a dict", "m") is False

    def test_missing_title_and_reason_are_allowed(self) -> None:
        entry = self._entry()
        del entry["title"], entry["reason"]
        assert _valid_cached_entry(entry, "m") is True

    def test_fallback_title(self) -> None:
        assert fallback_title("hello world this is a long title with many words", 4) == "Hello world this is…"
        assert fallback_title("hello") == "Hello"
        assert fallback_title("") == "Untitled clip"
        assert fallback_title("hello, world.", 8) == "Hello, world"


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
class TestScoreStage:
    def test_first_run_builds_everything_and_writes_ranked_clips(self, tmp_path: Path) -> None:
        work = make_workdir(tmp_path)
        cfg = make_cfg(tmp_path, **{"scoring.min_gap_seconds": 0, "scoring.min_score": 0.0})
        client = FakeClient()

        result = score_stage.score(work, cfg, client=client, show_progress=False)

        assert isinstance(result, ScoreResult)
        assert result.path == ranked_path(work)
        assert result.cached is False
        assert result.calls == 6
        assert result.reused == 0
        assert len(client.calls) == 6
        assert client.unloaded == ["gemma4:e2b-it-q4_K_M"]

        # cache files
        assert (work / "candidates.json").is_file()
        assert audio_energy_path(work).is_file()
        assert llm_scores_path(work).is_file()
        data = read_json(result.path)
        assert data == result.data

        # payload header
        assert data["video_id"] == "vidtest"
        assert data["title"] == "Test Video"
        assert data["video_duration"] == 100.0
        settings = data["settings"]
        assert settings["llm_model"] == "gemma4:e2b-it-q4_K_M"
        assert settings["weights"] == {"llm": 0.5, "heatmap": 0.3, "audio": 0.2}
        assert settings["llm_weights"] == {"hook": 0.35, "standalone": 0.25, "emotion_or_value": 0.25, "ending": 0.15}

        stats = data["stats"]
        assert stats["candidate_count"] == 6
        assert stats["llm_candidates"] == 6
        assert stats["llm_scored"] == 6
        assert stats["llm_reused"] == 0
        assert stats["llm_requests"] == 6
        assert stats["llm_failed"] == []
        assert stats["scored_count"] == 6
        assert stats["heatmap_available"] is True
        assert stats["audio_available"] is True
        assert stats["candidates_rebuilt"] is True
        assert stats["audio_rebuilt"] is True
        assert stats["selected_count"] == len(data["clips"]) >= 1

        # clips
        clips = data["clips"]
        assert [c["index"] for c in clips] == list(range(1, len(clips) + 1))
        scores = [c["score"] for c in clips]
        assert scores == sorted(scores, reverse=True)
        for clip in clips:
            assert set(clip) >= {
                "index",
                "candidate_id",
                "start",
                "end",
                "duration",
                "score",
                "signals",
                "weights_used",
                "llm_scores",
                "title",
                "reason",
                "text",
                "speech_density",
                "sentence_start",
                "sentence_end",
            }
            assert 0.0 <= clip["score"] <= 1.0
            assert clip["duration"] == round(clip["end"] - clip["start"], 3)
            assert clip["signals"]["llm"] == pytest.approx(0.77)
            assert clip["signals"]["heatmap"] is not None
            assert clip["signals"]["audio"] is not None
            assert sum(clip["weights_used"].values()) == pytest.approx(1.0)
            assert clip["llm_scores"] == {"hook": 8, "standalone": 7, "emotion_or_value": 9, "ending": 6}
            assert clip["title"] == "Clip title"
            assert clip["reason"] == "Nice moment."
            assert clip["text"]
        for i, first in enumerate(clips):
            for second in clips[i + 1 :]:
                assert not clips_conflict(first, second, 0.0)

        # llm cache payload
        llm_cache = read_json(llm_scores_path(work))
        assert llm_cache["prompt_version"] == "score-v1"
        assert len(llm_cache["entries"]) == 6
        entry = next(iter(llm_cache["entries"].values()))
        assert entry["model"] == "gemma4:e2b-it-q4_K_M"
        assert entry["scores"]["hook"] == 8
        assert entry["title"] == "Clip title"
        assert "elapsed" in entry and "scored_at" in entry and "text_hash" in entry

        # the LLM received the schema and settings
        first_call = client.calls[0]
        assert first_call["model"] == "gemma4:e2b-it-q4_K_M"
        assert first_call["temperature"] == 0.1
        assert first_call["num_ctx"] == 4096
        assert first_call["num_predict"] == 220
        assert isinstance(first_call["schema"], dict)

    def test_second_run_reuses_cache_and_force_rescores(self, tmp_path: Path) -> None:
        work = make_workdir(tmp_path)
        cfg = make_cfg(tmp_path, **{"scoring.min_gap_seconds": 0, "scoring.min_score": 0.0})

        first = score_stage.score(work, cfg, client=FakeClient(), show_progress=False)
        assert first.calls == 6

        second_client = FakeClient()
        second = score_stage.score(work, cfg, client=second_client, show_progress=False)
        assert second.calls == 0
        assert second.reused == 6
        assert second.cached is True
        assert second_client.calls == []
        assert second_client.unloaded == []
        assert second.data["stats"]["candidates_rebuilt"] is False
        assert second.data["stats"]["audio_rebuilt"] is False
        assert second.data["stats"]["llm_reused"] == 6
        assert second.data["stats"]["llm_requests"] == 0

        forced_client = FakeClient()
        forced = score_stage.score(work, cfg, client=forced_client, force=True, show_progress=False)
        assert forced.calls == 6
        assert forced.reused == 0
        assert forced.cached is False
        assert forced.data["stats"]["candidates_rebuilt"] is True
        assert forced.data["stats"]["audio_rebuilt"] is True
        assert forced_client.unloaded == ["gemma4:e2b-it-q4_K_M"]

    def test_model_weights_change_reuses_raw_scores(self, tmp_path: Path) -> None:
        work = make_workdir(tmp_path)
        cfg = make_cfg(tmp_path, **{"scoring.min_gap_seconds": 0, "scoring.min_score": 0.0})
        first = score_stage.score(work, cfg, client=FakeClient(), show_progress=False)
        assert first.calls == 6

        cfg2 = make_cfg(tmp_path, **{"scoring.min_gap_seconds": 0, "scoring.min_score": 0.0, "scoring.llm_weights": {"hook": 1.0, "standalone": 0.0, "emotion_or_value": 0.0, "ending": 0.0}})
        client = FakeClient()
        second = score_stage.score(work, cfg2, client=client, show_progress=False)
        assert second.calls == 0 and second.reused == 6
        assert second.data["clips"][0]["signals"]["llm"] == pytest.approx(0.8)  # only hook (8/10) counts

    def test_uninstalled_model_raises_clear_error(self, tmp_path: Path) -> None:
        work = make_workdir(tmp_path)
        cfg = make_cfg(tmp_path)
        client = FakeClient(available=False)
        with pytest.raises(LLMError) as info:
            score_stage.score(work, cfg, client=client, show_progress=False)
        assert "not installed" in info.value.message
        assert "ollama pull gemma4:e2b-it-q4_K_M" in (info.value.hint or "")
        assert client.calls == []
        assert not ranked_path(work).exists()

    def test_failed_candidates_are_skipped_and_reported(self, tmp_path: Path) -> None:
        work = make_workdir(tmp_path)
        cfg = make_cfg(tmp_path, **{"scoring.min_gap_seconds": 0, "scoring.min_score": 0.0, "scoring.llm_max_retries": 1})

        def responder(messages: list[dict[str, str]], index: int) -> str:
            return "not json" if "word4_0" in messages[-1]["content"] else answer_json()

        client = FakeClient(responder)
        result = score_stage.score(work, cfg, client=client, show_progress=False)
        stats = result.data["stats"]
        failed = stats["llm_failed"]
        assert len(failed) >= 1
        assert stats["llm_candidates"] == 6
        assert stats["llm_scored"] == 6 - len(failed)
        assert stats["llm_requests"] == 6 + len(failed)  # each failed candidate used 1 + 1 retry
        assert len(result.data["clips"]) >= 1
        assert all(clip["candidate_id"] not in failed for clip in result.data["clips"])
        assert client.unloaded == ["gemma4:e2b-it-q4_K_M"]

    def test_all_llm_answers_invalid_raises_format_error(self, tmp_path: Path) -> None:
        work = make_workdir(tmp_path)
        cfg = make_cfg(tmp_path, **{"scoring.llm_max_retries": 0})
        client = FakeClient(lambda messages, index: "still not json")
        with pytest.raises(LLMFormatError) as info:
            score_stage.score(work, cfg, client=client, show_progress=False)
        assert info.value.attempts == 6
        assert "all 6 candidate" in info.value.message
        assert client.unloaded == ["gemma4:e2b-it-q4_K_M"]
        assert not ranked_path(work).exists()

    def test_missing_audio_and_info_skips_signal_and_renormalises_weights(self, tmp_path: Path) -> None:
        work = make_workdir(tmp_path, with_audio=False, with_info=False)
        cfg = make_cfg(tmp_path, **{"scoring.min_gap_seconds": 0, "scoring.min_score": 0.0})
        result = score_stage.score(work, cfg, client=FakeClient(), show_progress=False)
        stats = result.data["stats"]
        assert stats["audio_available"] is False
        assert stats["heatmap_available"] is True
        assert audio_energy_path(work).is_file()
        assert read_json(audio_energy_path(work)) is None
        assert result.data["video_id"] == "vidtest"  # falls back to the work dir name
        clip = result.data["clips"][0]
        assert clip["signals"]["audio"] is None
        assert clip["weights_used"] == {"llm": 0.625, "heatmap": 0.375}
        # llm 0.77, heatmap h -> 0.625 * 0.77 + 0.375 * h
        assert clip["score"] == pytest.approx(0.625 * 0.77 + 0.375 * clip["signals"]["heatmap"], abs=1e-3)

    def test_short_video_raises_clear_error_before_calling_llm(self, tmp_path: Path) -> None:
        short = make_transcript(sentence_count=2, step=5.0)  # speech spans 0..6.6 s
        work = make_workdir(tmp_path, transcript=short, with_audio=False, with_heatmap=False, with_info=False)
        cfg = make_cfg(tmp_path)
        client = FakeClient()
        with pytest.raises(StageError) as info:
            score_stage.score(work, cfg, client=client, show_progress=False)
        assert "No candidate windows of 30-90 s" in info.value.message
        assert "segments.min_len" in (info.value.hint or "")
        assert client.calls == []

    def test_missing_transcript_raises(self, tmp_path: Path) -> None:
        work = tmp_path / "work" / "empty"
        work.mkdir(parents=True)
        with pytest.raises(StageError, match="No transcript found"):
            score_stage.score(work, make_cfg(tmp_path), client=FakeClient(), show_progress=False)
