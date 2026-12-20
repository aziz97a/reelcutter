"""Unit tests for reelcutter.segments (sentences and candidate windows)."""

from __future__ import annotations

from pathlib import Path

import pytest

from reelcutter.config import DEFAULTS, Config, deep_merge
from reelcutter.segments import (
    Candidate,
    Sentence,
    build_candidates,
    build_candidates_payload,
    build_sentences,
    clean_text,
    ends_sentence_punctuation,
    flatten_words,
    split_long_sentences,
)


def make_cfg(tmp_path: Path, **overrides: object) -> Config:
    data = deep_merge(DEFAULTS, {"paths": {"work_dir": str(tmp_path / "work"), "output_dir": str(tmp_path / "out")}})
    cfg = Config(data, tmp_path)
    cfg.apply_overrides(overrides)
    return cfg


def w(start: float, end: float, word: str) -> dict[str, object]:
    return {"start": start, "end": end, "word": word}


def make_sentences(count: int, *, step: float = 5.0, length: float = 4.0) -> list[Sentence]:
    sentences = []
    for i in range(count):
        start = i * step
        end = start + length
        sentences.append(
            Sentence(
                start=start,
                end=end,
                text=f"sentence{i}.",
                words=[w(start, end, f"sentence{i}.")],
                index=i,
            )
        )
    return sentences


class TestTextHelpers:
    def test_clean_text_fixes_punctuation_spacing(self) -> None:
        assert clean_text(["Hello", ",", "world", "!"]) == "Hello, world!"
        assert clean_text(["(", "hello", ")", "yes", "."]) == "(hello) yes."
        assert clean_text(["so", "?", "fine", "…"]) == "so? fine…"
        assert clean_text(["  a  ", "", "b "]) == "a b"

    def test_clean_text_handles_arabic_punctuation(self) -> None:
        assert clean_text(["مرحبا", "،", "كيف", "حالك", "؟"]) == "مرحبا، كيف حالك؟"

    @pytest.mark.parametrize(
        ("word", "expected"),
        [
            ("all.", True),
            ("that?", True),
            ("wow!", True),
            ("…", True),
            ("really…", True),
            ("مرحبا؟", True),
            ("ٹھیک۔", True),
            ('end.")', True),
            ("end.)", True),
            (".", True),
            ("hello", False),
            ("a,b", False),
            ("", False),
            ('"', False),
        ],
    )
    def test_ends_sentence_punctuation(self, word: str, expected: bool) -> None:
        assert ends_sentence_punctuation(word) is expected


class TestFlattenWords:
    def test_uses_word_timestamps_and_sorts(self) -> None:
        transcript = {
            "segments": [
                {"start": 0, "end": 2, "text": "ignored", "words": [w(1.0, 1.5, "b"), w(0.0, 0.5, "a ")]},
                {"start": 3, "end": 4, "text": "c", "words": [w(3.0, 4.0, "c")]},
            ]
        }
        words = flatten_words(transcript)
        assert [item["word"] for item in words] == ["a", "b", "c"]
        assert [item["start"] for item in words] == [0.0, 1.0, 3.0]

    def test_segment_without_words_becomes_pseudo_words(self) -> None:
        transcript = {"segments": [{"start": 10.0, "end": 12.0, "text": "one two three four"}]}
        words = flatten_words(transcript)
        assert [item["word"] for item in words] == ["one", "two", "three", "four"]
        assert words[0]["start"] == 10.0
        assert words[1]["start"] == 10.5
        assert words[-1]["end"] == 12.0

    def test_skips_bad_entries_and_empty_transcript(self) -> None:
        assert flatten_words({}) == []
        assert flatten_words({"segments": [{"start": 1, "end": 2, "text": "   ", "words": []}]}) == []
        transcript = {"segments": [{"start": 0, "end": 2, "words": [{"start": "x", "end": 1, "word": "a"}, w(0, 1, "ok")]}]}
        assert [item["word"] for item in flatten_words(transcript)] == ["ok"]


class TestBuildSentences:
    def test_splits_on_sentence_punctuation(self) -> None:
        words = [
            w(0.0, 0.4, "Hi."),
            w(0.5, 0.8, "How"),
            w(0.9, 1.1, "are"),
            w(1.2, 1.5, "you?"),
            w(1.6, 2.0, "Fine"),
        ]
        sentences = build_sentences(words)
        assert [s.text for s in sentences] == ["Hi.", "How are you?", "Fine"]
        assert [s.index for s in sentences] == [0, 1, 2]
        assert sentences[0].start == 0.0 and sentences[0].end == 0.4
        assert sentences[1].start == 0.5 and sentences[1].end == 1.5
        assert sentences[2].start == 1.6 and sentences[2].end == 2.0

    def test_splits_on_long_pause_only(self) -> None:
        words = [
            w(0.0, 0.4, "first"),
            w(0.5, 0.9, "part"),
            w(1.5, 2.0, "continues"),
            w(3.5, 4.0, "second"),
            w(4.5, 4.9, "sentence"),
        ]
        sentences = build_sentences(words, pause_threshold=0.7)
        assert [s.text for s in sentences] == ["first part continues", "second sentence"]

    def test_unicode_punctuation(self) -> None:
        words = [w(0, 0.5, "مرحبا؟"), w(0.6, 1.0, "أهلا"), w(1.1, 1.5, "بك!")]
        sentences = build_sentences(words)
        assert [s.text for s in sentences] == ["مرحبا؟", "أهلا بك!"]

    def test_empty_and_single_word(self) -> None:
        assert build_sentences([]) == []
        sentences = build_sentences([w(0, 1, "alone")])
        assert len(sentences) == 1 and sentences[0].text == "alone"

    def test_sentence_to_dict_omits_words(self) -> None:
        sentence = build_sentences([w(0.0, 0.5, "a"), w(0.5, 1.0, "b.")])[0]
        payload = sentence.to_dict()
        assert "words" not in payload
        assert payload["word_count"] == 2
        assert payload["duration"] == 1.0
        assert payload["speech_seconds"] == 1.0


class TestSplitLongSentences:
    def test_short_sentences_unchanged(self) -> None:
        sentences = make_sentences(3)
        result = split_long_sentences(sentences, 10.0)
        assert [s.text for s in result] == [s.text for s in sentences]
        assert [s.index for s in result] == [0, 1, 2]

    def test_prefers_real_pause(self) -> None:
        words = [
            w(0.0, 1.0, "one"),
            w(1.0, 2.0, "two"),
            w(2.0, 3.0, "three"),
            w(3.5, 4.5, "four"),  # 0.5 s pause before this word (near the middle)
            w(4.5, 5.5, "five"),
            w(5.5, 6.5, "six"),
            w(6.5, 7.5, "seven"),
        ]
        sentence = Sentence(start=0.0, end=7.5, text="x", words=words)
        result = split_long_sentences([sentence], 5.0)
        assert len(result) == 2
        assert result[0].text == "one two three"
        assert result[1].text == "four five six seven"
        assert all(s.duration <= 5.0 for s in result)
        assert [s.index for s in result] == [0, 1]

    def test_splits_without_pause_into_bounded_parts(self) -> None:
        words = [w(float(i), float(i + 1), f"w{i}") for i in range(10)]
        sentence = Sentence(start=0.0, end=10.0, text="x", words=words)
        result = split_long_sentences([sentence], 4.0)
        assert len(result) >= 3
        assert all(s.duration <= 4.0 for s in result)
        assert " ".join(s.text for s in result).split() == [f"w{i}" for i in range(10)]
        assert [s.index for s in result] == list(range(len(result)))

    def test_single_word_too_long_is_kept(self) -> None:
        sentence = Sentence(start=0.0, end=12.0, text="long", words=[w(0.0, 12.0, "long")])
        result = split_long_sentences([sentence], 5.0)
        assert len(result) == 1


class TestBuildCandidates:
    def test_windows_align_to_sentence_boundaries_and_respect_limits(self) -> None:
        sentences = make_sentences(20, step=5.0, length=4.0)  # span 0..99
        candidates = build_candidates(sentences, min_len=30, max_len=50, stride=10, target_len=40)
        assert len(candidates) >= 3
        assert candidates[0].id == "c001"
        assert [c.id for c in candidates] == [f"c{i + 1:03d}" for i in range(len(candidates))]
        for cand in candidates:
            assert 30.0 - 1e-6 <= cand.duration <= 50.0 + 1e-6
            assert cand.start == sentences[cand.sentence_start].start
            assert cand.end == sentences[cand.sentence_end].end
            assert cand.sentence_end >= cand.sentence_start
            assert cand.text
            assert 0.0 <= cand.speech_density <= 1.0
        starts = [c.start for c in candidates]
        assert starts[0] == 0.0
        assert all(b - a >= 10.0 - 1e-6 for a, b in zip(starts, starts[1:]))
        # Target length is 40 s: the first window should end closest to 40 s (39 s end).
        assert candidates[0].end == 39.0

    def test_target_len_controls_window_end(self) -> None:
        sentences = make_sentences(20, step=5.0, length=4.0)
        candidates = build_candidates(sentences, min_len=30, max_len=90, stride=10, target_len=30)
        assert candidates[0].end == 34.0  # 29 s end is below min_len, 34 s is the next
        candidates_60 = build_candidates(sentences, min_len=30, max_len=90, stride=10, target_len=60)
        assert candidates_60[0].duration > candidates[0].duration

    def test_max_len_is_respected_even_when_sentences_jump(self) -> None:
        sentences = [
            Sentence(start=0.0, end=12.0, text="a", words=[w(0, 12, "a")]),
            Sentence(start=12.0, end=24.0, text="b", words=[w(12, 24, "b")]),
            Sentence(start=24.0, end=36.0, text="c", words=[w(24, 36, "c")]),
        ]
        candidates = build_candidates(sentences, min_len=10, max_len=25, stride=5, target_len=20)
        assert len(candidates) == 3
        assert candidates[0].start == 0.0 and candidates[0].end == 24.0
        assert all(c.duration <= 25.0 for c in candidates)
        assert all(c.end <= 36.0 for c in candidates)

    def test_tail_windows_below_min_len_are_skipped(self) -> None:
        sentences = make_sentences(8, step=5.0, length=4.0)  # span 39 s
        candidates = build_candidates(sentences, min_len=30, max_len=50, stride=10, target_len=40)
        assert len(candidates) == 1
        assert candidates[0].start == 0.0 and candidates[0].end == 39.0

    def test_empty_sentences_returns_empty(self) -> None:
        assert build_candidates([], min_len=30, max_len=90) == []

    def test_candidate_to_dict(self) -> None:
        cand = Candidate(
            id="c001", start=0.0, end=10.0, text="hello world", sentence_start=0, sentence_end=1, speech_seconds=5.0
        )
        payload = cand.to_dict()
        assert payload["duration"] == 10.0
        assert payload["speech_density"] == 0.5
        assert payload["sentence_count"] == 2


class TestBuildCandidatesPayload:
    def _transcript(self) -> dict[str, object]:
        segments = []
        t = 0.0
        for i in range(10):
            words = []
            for j in range(4):
                words.append(w(t, t + 1.0, f"word{j}" + ("." if j == 3 else "")))
                t += 1.0
            segments.append({"id": i, "start": t - 4.0, "end": t, "text": " ".join(str(x["word"]) for x in words), "words": words})
            t += 1.0  # 1 s pause between segments -> sentence boundary
        return {"language": "en", "created_at": "2026-01-01T00:00:00+00:00", "segments": segments}

    def test_payload_contains_sentences_and_candidates(self, tmp_path: Path) -> None:
        cfg = make_cfg(tmp_path, **{"segments.min_len": 8, "segments.max_len": 20, "segments.stride": 5, "segments.target_len": 12})
        payload = build_candidates_payload(self._transcript(), cfg, video_id="vid123")
        assert payload["video_id"] == "vid123"
        assert payload["language"] == "en"
        assert payload["transcript_created_at"] == "2026-01-01T00:00:00+00:00"
        assert payload["settings"] == {"min_len": 8.0, "max_len": 20.0, "target_len": 12.0, "stride": 5.0, "pause_threshold": 0.7}
        assert payload["stats"]["word_count"] == 40
        assert payload["stats"]["sentence_count"] == 10
        assert payload["stats"]["candidate_count"] == len(payload["candidates"]) > 0
        assert "words" not in payload["sentences"][0]
        for cand in payload["candidates"]:
            assert 8.0 <= cand["duration"] <= 20.0
            assert cand["sentence_start"] <= cand["sentence_end"]

    def test_transcript_without_words_raises(self, tmp_path: Path) -> None:
        cfg = make_cfg(tmp_path)
        with pytest.raises(ValueError, match="no words"):
            build_candidates_payload({"segments": []}, cfg)
