"""Unit tests for reelcutter.download (pure logic, no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from reelcutter import download as dl


class TestIsUrl:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("https://www.youtube.com/watch?v=abc", True),
            ("http://youtu.be/abc", True),
            ("HTTPS://example.com/v", True),
            ("www.youtube.com/watch?v=abc", True),
            ("C:\\videos\\clip.mp4", False),
            ("clip.mp4", False),
            ("", False),
        ],
    )
    def test_is_url(self, value: str, expected: bool) -> None:
        assert dl.is_url(value) is expected


class TestLocalVideoId:
    def test_stable_and_safe(self, tmp_path: Path) -> None:
        video = tmp_path / "My Talk: Part 1?.mp4"
        video.write_bytes(b"x")
        first = dl.local_video_id(video)
        second = dl.local_video_id(video)
        assert first == second
        assert ":" not in first and "?" not in first and " " not in first
        assert first.startswith("My_Talk_Part_1_")

    def test_different_files_get_different_ids(self, tmp_path: Path) -> None:
        a = tmp_path / "a.mp4"
        b = tmp_path / "b.mp4"
        a.write_bytes(b"x")
        b.write_bytes(b"x")
        assert dl.local_video_id(a) != dl.local_video_id(b)


class TestNormalizeHeatmap:
    def test_sorts_and_filters_invalid_entries(self) -> None:
        raw = [
            {"start_time": 10, "end_time": 20, "value": 0.5},
            {"start_time": 20, "end_time": 10, "value": 0.5},  # end <= start -> dropped
            {"start_time": "bad", "end_time": 5, "value": 1},  # non-numeric -> dropped
            {"start_time": 0, "end_time": 10, "value": -1},  # negative -> dropped
            "not a dict",
            {"start_time": 0, "end_time": 10, "value": 1},
        ]
        result = dl.normalize_heatmap(raw)
        assert result == [
            {"start_time": 0.0, "end_time": 10.0, "value": 1.0},
            {"start_time": 10.0, "end_time": 20.0, "value": 0.5},
        ]

    @pytest.mark.parametrize("raw", [None, [], {}, [{"foo": "bar"}]])
    def test_returns_none_when_unusable(self, raw: object) -> None:
        assert dl.normalize_heatmap(raw) is None


class TestBrowserSpec:
    def test_plain_browser(self) -> None:
        assert dl._parse_browser_spec("chrome") == ("chrome", None, None, None)

    def test_browser_with_profile(self) -> None:
        assert dl._parse_browser_spec("edge:Profile 1") == ("edge", "Profile 1", None, None)


class TestFindSourceVideo:
    def test_prefers_mp4_and_ignores_metadata(self, tmp_path: Path) -> None:
        (tmp_path / "source.json").write_text("{}", encoding="utf-8")
        (tmp_path / "source.webm").write_bytes(b"0" * 100)
        (tmp_path / "source.mp4").write_bytes(b"0" * 10)
        assert dl._find_source_video(tmp_path) == tmp_path / "source.mp4"

    def test_returns_none_when_empty(self, tmp_path: Path) -> None:
        assert dl._find_source_video(tmp_path) is None

    def test_cleanup_removes_only_media(self, tmp_path: Path) -> None:
        (tmp_path / "source.json").write_text("{}", encoding="utf-8")
        (tmp_path / "source.mp4").write_bytes(b"x")
        (tmp_path / "source.mp4.part").write_bytes(b"x")
        dl._cleanup_source_media(tmp_path)
        assert (tmp_path / "source.json").exists()
        assert not (tmp_path / "source.mp4").exists()
        assert not (tmp_path / "source.mp4.part").exists()
