"""Unit tests for reelcutter.review (parsing, trims, table, interactive review)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from reelcutter.review import (
    MIN_CLIP_SECONDS,
    ReviewResult,
    apply_trim,
    approved_clips_path,
    build_approved,
    parse_drop_list,
    parse_trim_spec,
    render_ranked_table,
    review,
)
from reelcutter.utils import read_json


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_console() -> tuple[Console, io.StringIO]:
    stream = io.StringIO()
    return Console(file=stream, force_terminal=False, width=160, color_system=None), stream


class FakeInput:
    def __init__(self, answers: list[Any]) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.answers:
            raise AssertionError(f"Unexpected prompt: {prompt!r}")
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return str(answer)


def make_clip(
    index: int,
    start: float,
    end: float,
    score: float = 0.7,
    *,
    title: str | None = None,
    llm: float | None = 0.8,
    heatmap: float | None = 0.5,
    audio: float | None = 0.5,
) -> dict[str, Any]:
    return {
        "index": index,
        "candidate_id": f"c{index:03d}",
        "start": start,
        "end": end,
        "duration": round(end - start, 3),
        "score": score,
        "signals": {"llm": llm, "heatmap": heatmap, "audio": audio},
        "weights_used": {"llm": 0.5, "heatmap": 0.3, "audio": 0.2},
        "llm_scores": {"hook": 8, "standalone": 7, "emotion_or_value": 9, "ending": 6},
        "title": title if title is not None else f"Clip {index}",
        "reason": f"Reason {index}",
        "text": "some transcript text",
        "speech_density": 0.8,
        "sentence_start": index,
        "sentence_end": index + 3,
    }


def make_ranked(clips: list[dict[str, Any]] | None = None, *, video_duration: float | None = 300.0) -> dict[str, Any]:
    if clips is None:
        clips = [make_clip(1, 0.0, 40.0, 0.8), make_clip(2, 100.0, 140.0, 0.7), make_clip(3, 200.0, 240.0, 0.6)]
    return {
        "video_id": "vidtest",
        "title": "My Video",
        "created_at": "2026-01-01T00:00:00+00:00",
        "video_duration": video_duration,
        "clips": clips,
    }


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
class TestParseDropList:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("", set()),
            ("   ", set()),
            ("2", {2}),
            ("2, 4-5", {2, 4, 5}),
            ("1-3; 5", {1, 2, 3, 5}),
            ("2-2", {2}),
            ("1 2,3;4", {1, 2, 3, 4}),
            ("7-9, 9", {7, 8, 9}),
        ],
    )
    def test_valid_input(self, text: str, expected: set[int]) -> None:
        assert parse_drop_list(text) == expected

    @pytest.mark.parametrize(
        ("text", "match"),
        [
            ("0", "start at 1"),
            ("0-2", "start at 1"),
            ("5-3", "reversed"),
            ("abc", "not a clip number"),
            ("2-", "not a clip number"),
            ("-3", "not a clip number"),
            ("1.5", "not a clip number"),
            ("2, x", "not a clip number"),
        ],
    )
    def test_invalid_input(self, text: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            parse_drop_list(text)


class TestParseTrimSpec:
    def test_empty(self) -> None:
        assert parse_trim_spec("") == {}
        assert parse_trim_spec(None) == {}

    def test_both_offsets(self) -> None:
        assert parse_trim_spec("2:1.5,-2") == {2: (1.5, -2.0)}

    def test_single_sides(self) -> None:
        assert parse_trim_spec("3:,-1.5") == {3: (None, -1.5)}
        assert parse_trim_spec("4:-2,") == {4: (-2.0, None)}
        assert parse_trim_spec("5:2") == {5: (2.0, None)}

    def test_multiple_specs(self) -> None:
        assert parse_trim_spec("2:1,-1; 3:,-2 4:0.5") == {2: (1.0, -1.0), 3: (None, -2.0), 4: (0.5, None)}

    @pytest.mark.parametrize(
        ("text", "match"),
        [
            ("2:", "no offsets"),
            ("2:,", "no offsets"),
            ("2:1,2,3", "at most two offsets"),
            ("0:1", "start at 1"),
            ("abc", "Invalid trim"),
            ("2:abc", "Invalid number"),
            ("2:,-", "Invalid number"),
            ("1:1 2", "Invalid trim"),
        ],
    )
    def test_invalid_specs(self, text: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            parse_trim_spec(text)


# --------------------------------------------------------------------------- #
# Trimming and approval
# --------------------------------------------------------------------------- #
class TestApplyTrim:
    def test_trims_both_ends(self) -> None:
        clip = make_clip(1, 10.0, 70.0)
        trimmed = apply_trim(clip, 2.5, -5.0)
        assert trimmed["start"] == 12.5
        assert trimmed["end"] == 65.0
        assert trimmed["duration"] == 52.5
        assert trimmed["original_start"] == 10.0
        assert trimmed["original_end"] == 70.0
        assert trimmed["trim"] == {"start_offset": 2.5, "end_offset": -5.0}
        assert clip["start"] == 10.0 and "trim" not in clip

    def test_negative_offsets_extend_and_are_clamped(self) -> None:
        clip = make_clip(1, 2.0, 28.0)
        trimmed = apply_trim(clip, -5.0, 10.0, video_duration=30.0)
        assert trimmed["start"] == 0.0
        assert trimmed["end"] == 30.0
        assert trimmed["duration"] == 30.0

    def test_start_after_end_clamps(self) -> None:
        clip = make_clip(1, 0.0, 10.0)
        trimmed = apply_trim(clip, None, 15.0, video_duration=20.0)
        assert trimmed["start"] == 0.0 and trimmed["end"] == 20.0 and trimmed["duration"] == 20.0

    def test_too_short_raises(self) -> None:
        clip = make_clip(1, 0.0, 30.0)
        with pytest.raises(ValueError, match="minimum 1 s"):
            apply_trim(clip, 15.0, -15.0)
        with pytest.raises(ValueError, match="minimum 1 s"):
            apply_trim(clip, 29.5, None)
        assert MIN_CLIP_SECONDS == 1.0

    def test_exactly_minimum_is_allowed(self) -> None:
        trimmed = apply_trim(make_clip(1, 0.0, 30.0), 29.0, None)
        assert trimmed["duration"] == pytest.approx(1.0)


class TestBuildApproved:
    def test_drop_trim_and_renumber(self) -> None:
        clips = [make_clip(1, 0.0, 40.0), make_clip(2, 100.0, 140.0), make_clip(3, 200.0, 240.0)]
        approved = build_approved(clips, dropped={2}, trims={3: (1.0, -2.0)}, video_duration=300.0, source="review")
        assert len(approved) == 2
        assert [c["index"] for c in approved] == [1, 2]
        assert [c["rank_index"] for c in approved] == [1, 3]
        assert [c["candidate_id"] for c in approved] == ["c001", "c003"]
        assert all(c["approval_source"] == "review" for c in approved)
        assert "trim" not in approved[0]
        assert approved[1]["start"] == 201.0 and approved[1]["end"] == 238.0
        assert approved[1]["trim"] == {"start_offset": 1.0, "end_offset": -2.0}

    def test_all_dropped_returns_empty(self) -> None:
        clips = [make_clip(1, 0.0, 40.0), make_clip(2, 100.0, 140.0)]
        assert build_approved(clips, dropped={1, 2}) == []

    def test_no_changes_marks_source_and_keeps_order(self) -> None:
        clips = [make_clip(1, 0.0, 40.0), make_clip(2, 100.0, 140.0)]
        approved = build_approved(clips, source="auto")
        assert [c["candidate_id"] for c in approved] == ["c001", "c002"]
        assert all(c["approval_source"] == "auto" for c in approved)
        assert all(c["start"] == clips[i]["start"] for i, c in enumerate(approved))

    def test_falls_back_to_position_when_index_missing(self) -> None:
        clips = [{"start": 0.0, "end": 10.0}, {"start": 20.0, "end": 30.0}]
        approved = build_approved(clips, dropped={1})
        assert len(approved) == 1
        assert approved[0]["rank_index"] == 2 and approved[0]["index"] == 1


# --------------------------------------------------------------------------- #
# Table rendering
# --------------------------------------------------------------------------- #
class TestRenderRankedTable:
    def test_renders_rows_and_missing_signal_marker(self) -> None:
        console, stream = make_console()
        render_ranked_table([make_clip(1, 65.0, 125.0, 0.8123, title="Great hook", audio=None)], out_console=console)
        text = stream.getvalue()
        assert "Ranked clips (1 selected)" in text
        assert "Great hook" in text
        assert "Reason 1" in text
        assert "0.81" in text
        assert "01:05" in text and "02:05" in text
        assert "60s" in text
        assert "--" in text

    def test_llm_title_markup_is_escaped(self) -> None:
        console, stream = make_console()
        render_ranked_table([make_clip(1, 0.0, 40.0, title="[bold]Boom[/]", llm=0.5)], out_console=console)
        text = stream.getvalue()
        assert "[bold]Boom[/]" in text

    def test_empty_list_prints_hint(self) -> None:
        console, stream = make_console()
        render_ranked_table([], out_console=console)
        text = stream.getvalue()
        assert "No clips passed the score threshold." in text
        assert "scoring.min_score" in text


# --------------------------------------------------------------------------- #
# Interactive review
# --------------------------------------------------------------------------- #
class TestReview:
    def test_disabled_approves_everything_without_prompting(self, tmp_path: Path) -> None:
        console, stream = make_console()
        ask = FakeInput([])
        result = review(tmp_path, make_ranked(), enabled=False, input_fn=ask, out_console=console)
        assert isinstance(result, ReviewResult)
        assert result.reviewed is False
        assert ask.prompts == []
        assert result.path == approved_clips_path(tmp_path)
        assert result.path.is_file() and read_json(result.path) == result.data
        assert result.data["source"] == "auto"
        assert result.data["reviewed"] is False
        assert result.data["video_id"] == "vidtest"
        assert result.data["title"] == "My Video"
        assert result.data["video_duration"] == 300.0
        assert result.data["ranked_at"] == "2026-01-01T00:00:00+00:00"
        assert result.data["dropped"] == []
        assert result.data["stats"] == {"selected": 3, "approved": 3, "dropped": 0, "trimmed": 0}
        assert [c["approval_source"] for c in result.clips] == ["auto", "auto", "auto"]
        assert "Review skipped" in stream.getvalue()

    def test_drop_and_trim(self, tmp_path: Path) -> None:
        console, stream = make_console()
        ask = FakeInput(["2", "3:1,-2"])
        result = review(tmp_path, make_ranked(), input_fn=ask, out_console=console)
        assert result.reviewed is True
        assert len(ask.prompts) == 2
        assert result.data["source"] == "review"
        assert result.data["reviewed"] is True
        assert result.data["dropped"] == [2]
        assert result.data["stats"] == {"selected": 3, "approved": 2, "dropped": 1, "trimmed": 1}
        assert [c["candidate_id"] for c in result.clips] == ["c001", "c003"]
        assert [c["index"] for c in result.clips] == [1, 2]
        assert [c["rank_index"] for c in result.clips] == [1, 3]
        trimmed = result.clips[1]
        assert trimmed["start"] == 201.0 and trimmed["end"] == 238.0 and trimmed["duration"] == 37.0
        assert trimmed["trim"] == {"start_offset": 1.0, "end_offset": -2.0}
        assert trimmed["approval_source"] == "review"
        assert read_json(result.path)["clips"] == result.clips

    def test_enter_keeps_everything(self, tmp_path: Path) -> None:
        console, _ = make_console()
        ask = FakeInput(["", ""])
        result = review(tmp_path, make_ranked(), input_fn=ask, out_console=console)
        assert len(result.clips) == 3
        assert result.data["dropped"] == []
        assert result.data["stats"] == {"selected": 3, "approved": 3, "dropped": 0, "trimmed": 0}

    def test_invalid_drop_input_is_reasked(self, tmp_path: Path) -> None:
        console, stream = make_console()
        ask = FakeInput(["abc", "9", "", ""])
        result = review(tmp_path, make_ranked(), input_fn=ask, out_console=console)
        assert len(ask.prompts) == 4
        assert len(result.clips) == 3
        text = stream.getvalue()
        assert "not a clip number" in text
        assert "Unknown clip number(s): 9" in text

    def test_trim_on_dropped_or_unknown_clip_is_rejected(self, tmp_path: Path) -> None:
        console, stream = make_console()
        ask = FakeInput(["2", "2:1", "9:1", "1:1,"])
        result = review(tmp_path, make_ranked(), input_fn=ask, out_console=console)
        assert len(ask.prompts) == 4
        assert "dropped or unknown clip number(s): 2" in stream.getvalue()
        assert "dropped or unknown clip number(s): 9" in stream.getvalue()
        assert result.clips[0]["trim"] == {"start_offset": 1.0, "end_offset": 0.0}
        assert result.clips[0]["start"] == 1.0
        assert [c["rank_index"] for c in result.clips] == [1, 3]

    def test_trim_that_is_too_short_is_rejected(self, tmp_path: Path) -> None:
        console, stream = make_console()
        ranked = make_ranked([make_clip(1, 0.0, 30.0, 0.8)])
        ask = FakeInput(["", "1:15,-15", ""])
        result = review(tmp_path, ranked, input_fn=ask, out_console=console)
        assert len(ask.prompts) == 3
        assert "minimum 1 s" in stream.getvalue()
        assert "trim" not in result.clips[0]
        assert result.clips[0]["duration"] == 30.0

    def test_invalid_trim_syntax_is_reasked(self, tmp_path: Path) -> None:
        console, stream = make_console()
        ask = FakeInput(["", "nonsense", "1:abc", ""])
        result = review(tmp_path, make_ranked(), input_fn=ask, out_console=console)
        assert len(ask.prompts) == 4
        assert "Invalid trim" in stream.getvalue()
        assert "Invalid number" in stream.getvalue()
        assert result.data["stats"]["trimmed"] == 0

    def test_all_dropped_skips_trim_prompt(self, tmp_path: Path) -> None:
        console, stream = make_console()
        ask = FakeInput(["1-3"])
        result = review(tmp_path, make_ranked(), input_fn=ask, out_console=console)
        assert len(ask.prompts) == 1
        assert result.clips == []
        assert result.data["dropped"] == [1, 2, 3]
        assert result.data["stats"] == {"selected": 3, "approved": 0, "dropped": 3, "trimmed": 0}
        assert "All clips were dropped." in stream.getvalue()
        assert result.path.is_file()

    def test_eof_is_treated_as_empty_answer(self, tmp_path: Path) -> None:
        console, _ = make_console()
        ask = FakeInput([EOFError(), EOFError()])
        result = review(tmp_path, make_ranked(), input_fn=ask, out_console=console)
        assert len(result.clips) == 3
        assert result.data["stats"]["trimmed"] == 0

    def test_empty_ranked_list(self, tmp_path: Path) -> None:
        console, stream = make_console()
        ask = FakeInput([])
        result = review(tmp_path, make_ranked([]), input_fn=ask, out_console=console)
        assert result.reviewed is False
        assert ask.prompts == []
        assert result.clips == []
        assert result.data["stats"] == {"selected": 0, "approved": 0, "dropped": 0, "trimmed": 0}
        text = stream.getvalue()
        assert "No clips passed the score threshold." in text
        assert "Nothing to review" in text

    def test_trim_extends_clamped_to_video_bounds(self, tmp_path: Path) -> None:
        console, _ = make_console()
        ranked = make_ranked([make_clip(1, 1.0, 290.0, 0.8)], video_duration=300.0)
        ask = FakeInput(["", "1:-5,20"])
        result = review(tmp_path, ranked, input_fn=ask, out_console=console)
        clip = result.clips[0]
        assert clip["start"] == 0.0
        assert clip["end"] == 300.0
        assert clip["duration"] == 300.0
        assert clip["trim"] == {"start_offset": -5.0, "end_offset": 20.0}

    def test_missing_video_duration_means_no_upper_clamp(self, tmp_path: Path) -> None:
        console, _ = make_console()
        ranked = make_ranked([make_clip(1, 10.0, 50.0, 0.8)], video_duration=None)
        ask = FakeInput(["", "1:,20"])
        result = review(tmp_path, ranked, input_fn=ask, out_console=console)
        assert result.clips[0]["end"] == 70.0
        assert result.data["video_duration"] is None

    def test_default_input_uses_builtin_input(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        console, _ = make_console()
        answers = iter(["1", "2:2,-2"])
        monkeypatch.setattr("builtins.input", lambda prompt="": (console.print(prompt, markup=False), next(answers))[1])
        result = review(tmp_path, make_ranked(), out_console=console)
        assert [c["rank_index"] for c in result.clips] == [2, 3]
        assert result.clips[0]["start"] == 102.0 and result.clips[0]["end"] == 138.0
