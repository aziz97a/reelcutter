"""Unit tests for reelcutter.cut (padding, FFmpeg args, manifest, caching)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from reelcutter import cut as cut_stage
from reelcutter.config import DEFAULTS, Config, deep_merge
from reelcutter.cut import (
    CutResult,
    build_cut_args,
    clip_filename,
    clip_relpath,
    clips_dir,
    cut,
    cut_settings,
    cuts_path,
    load_approved,
    pad_range,
)
from reelcutter.utils import StageError, read_json


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_cfg(tmp_path: Path, **overrides: object) -> Config:
    data = deep_merge(DEFAULTS, {"paths": {"work_dir": str(tmp_path / "work"), "output_dir": str(tmp_path / "out")}})
    cfg = Config(data, tmp_path)
    cfg.apply_overrides(overrides)
    return cfg


def make_clip(index: int = 1, start: float = 10.0, end: float = 40.0, **extra: Any) -> dict[str, Any]:
    clip: dict[str, Any] = {
        "index": index,
        "candidate_id": f"c{index:03d}",
        "rank_index": index,
        "title": f"Clip {index}",
        "start": start,
        "end": end,
        "duration": round(end - start, 3),
    }
    clip.update(extra)
    return clip


def make_work(
    tmp_path: Path,
    clips: list[dict[str, Any]] | None = None,
    *,
    video_id: str = "vid1",
    title: str = "My Video",
    duration: float = 100.0,
) -> Path:
    work = tmp_path / video_id
    work.mkdir(parents=True, exist_ok=True)
    info = {"id": video_id, "title": title, "duration": duration, "source_type": "url"}
    (work / "info.json").write_text(json.dumps(info), encoding="utf-8")
    (work / "source.mp4").write_bytes(b"fake source video bytes")
    payload = {"video_id": video_id, "title": title, "clips": clips if clips is not None else [make_clip()]}
    (work / "approved_clips.json").write_text(json.dumps(payload), encoding="utf-8")
    return work


class FakeFFmpeg:
    """Stand-in for run_ffmpeg: records argument lists and writes dummy output."""

    def __init__(self, *, fail_on: int | None = None, write_output: bool = True) -> None:
        self.calls: list[list[str]] = []
        self.fail_on = fail_on
        self.write_output = write_output

    def __call__(self, args: list[str], *, stage: str = "ffmpeg", **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append([str(a) for a in args])
        output = Path(str(args[-1]))
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            if self.write_output:
                output.write_bytes(b"partial")
            raise StageError(stage, "FFmpeg failed with exit code 1:\nboom")
        if self.write_output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(f"encoded clip {len(self.calls)}".encode("utf-8"))
        return subprocess.CompletedProcess(args, 0, "", "")


def fake_probe(*, duration: float = 30.4) -> Any:
    def _probe(path: Path, *, stage: str = "probe") -> dict[str, Any]:
        return {
            "duration": duration,
            "width": 1920,
            "height": 1080,
            "fps": 30.0,
            "has_video": True,
            "has_audio": True,
            "video_codec": "h264",
            "audio_codec": "aac",
            "size_bytes": Path(path).stat().st_size,
        }

    return _probe


def patch_ffmpeg(monkeypatch: pytest.MonkeyPatch, fake: FakeFFmpeg, probe: Any = None) -> None:
    monkeypatch.setattr(cut_stage, "run_ffmpeg", fake)
    monkeypatch.setattr(cut_stage, "ffprobe_info", probe or fake_probe())


def flag_value(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
class TestPadRange:
    def test_adds_padding_on_both_sides(self) -> None:
        assert pad_range(10.0, 40.0, pad_start=0.2, pad_end=0.2, video_duration=100.0) == (9.8, 40.2)

    def test_clamps_start_to_zero(self) -> None:
        assert pad_range(0.1, 20.0, pad_start=0.2, pad_end=0.2, video_duration=100.0) == (0.0, 20.2)

    def test_clamps_end_to_video_duration(self) -> None:
        assert pad_range(80.0, 99.9, pad_start=0.2, pad_end=0.2, video_duration=100.0) == (79.8, 100.0)

    def test_without_known_duration_does_not_clamp_end(self) -> None:
        assert pad_range(80.0, 99.9, pad_start=0.2, pad_end=0.2, video_duration=None) == (79.8, 100.1)

    def test_zero_padding_keeps_range(self) -> None:
        assert pad_range(5.0, 15.0, pad_start=0.0, pad_end=0.0, video_duration=100.0) == (5.0, 15.0)

    def test_negative_padding_is_ignored(self) -> None:
        assert pad_range(5.0, 15.0, pad_start=-1.0, pad_end=-2.0, video_duration=100.0) == (5.0, 15.0)

    def test_rounds_to_milliseconds(self) -> None:
        assert pad_range(1.23456, 9.87654, pad_start=0.2, pad_end=0.2) == (1.035, 10.077)

    def test_empty_range_raises(self) -> None:
        with pytest.raises(ValueError, match="empty range"):
            pad_range(40.0, 40.0, pad_start=0.0, pad_end=0.0)

    def test_inverted_range_raises(self) -> None:
        with pytest.raises(ValueError, match="empty range"):
            pad_range(50.0, 40.0, pad_start=0.2, pad_end=0.2, video_duration=100.0)


class TestCutSettings:
    def test_defaults(self, tmp_path: Path) -> None:
        assert cut_settings(make_cfg(tmp_path)) == {
            "pad_start": 0.2,
            "pad_end": 0.2,
            "preset": "veryfast",
            "crf": 16,
            "audio_bitrate": "192k",
        }

    def test_overrides(self, tmp_path: Path) -> None:
        cfg = make_cfg(
            tmp_path,
            **{
                "render.pad_start": 0.5,
                "render.pad_end": 0.0,
                "cut.preset": "fast",
                "cut.crf": 18.5,
                "cut.audio_bitrate": "128k",
            },
        )
        settings = cut_settings(cfg)
        assert settings["pad_start"] == 0.5
        assert settings["pad_end"] == 0.0
        assert settings["preset"] == "fast"
        assert settings["crf"] == 18.5
        assert settings["audio_bitrate"] == "128k"

    def test_integer_valued_float_crf_becomes_int(self, tmp_path: Path) -> None:
        cfg = make_cfg(tmp_path, **{"cut.crf": 20.0})
        crf = cut_settings(cfg)["crf"]
        assert crf == 20 and isinstance(crf, int)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"render.pad_start": -0.1},
            {"render.pad_end": -0.1},
            {"cut.crf": 60},
            {"cut.crf": -1},
            {"cut.crf": "high"},
            {"render.pad_start": "wide"},
            {"cut.preset": "   "},
            {"cut.audio_bitrate": ""},
        ],
    )
    def test_invalid_settings_raise_config_error(self, tmp_path: Path, overrides: dict[str, Any]) -> None:
        cfg = make_cfg(tmp_path, **overrides)
        with pytest.raises(StageError) as excinfo:
            cut_settings(cfg)
        assert excinfo.value.stage == "config"


class TestPaths:
    def test_clip_filename_is_zero_padded(self) -> None:
        assert clip_filename(1) == "clip_001.mp4"
        assert clip_filename(12) == "clip_012.mp4"
        assert clip_filename(1234) == "clip_1234.mp4"

    def test_clip_relpath_is_posix_style(self) -> None:
        assert clip_relpath(3) == "clips/clip_003.mp4"

    def test_helpers_resolve_inside_work_dir(self, tmp_path: Path) -> None:
        work = tmp_path / "w"
        assert clips_dir(work) == work / "clips"
        assert cuts_path(work) == work / "cuts.json"


class TestBuildCutArgs:
    def make_args(self, tmp_path: Path) -> list[str]:
        settings = {"preset": "veryfast", "crf": 16, "audio_bitrate": "192k"}
        return build_cut_args(
            tmp_path / "source.mp4",
            tmp_path / "clips" / "clip_001.part.mp4",
            cut_start=9.8,
            cut_duration=30.4,
            settings=settings,
        )

    def test_seek_is_before_input_and_limited_by_output_duration(self, tmp_path: Path) -> None:
        args = self.make_args(tmp_path)
        assert args.index("-ss") < args.index("-i")
        assert args[args.index("-i") + 1] == str(tmp_path / "source.mp4")
        assert args.index("-t") > args.index("-i")
        assert flag_value(args, "-ss") == "9.800"
        assert flag_value(args, "-t") == "30.400"

    def test_reencodes_video_and_audio_for_frame_accuracy(self, tmp_path: Path) -> None:
        args = self.make_args(tmp_path)
        assert flag_value(args, "-c:v") == "libx264"
        assert flag_value(args, "-preset") == "veryfast"
        assert flag_value(args, "-crf") == "16"
        assert flag_value(args, "-pix_fmt") == "yuv420p"
        assert flag_value(args, "-c:a") == "aac"
        assert flag_value(args, "-b:a") == "192k"
        assert flag_value(args, "-movflags") == "+faststart"
        assert flag_value(args, "-map") == "0:v:0"
        assert "0:a:0?" in args

    def test_output_is_last_argument(self, tmp_path: Path) -> None:
        args = self.make_args(tmp_path)
        assert args[-1] == str(tmp_path / "clips" / "clip_001.part.mp4")


class TestLoadApproved:
    def test_missing_file_raises_with_hint(self, tmp_path: Path) -> None:
        with pytest.raises(StageError) as excinfo:
            load_approved(tmp_path)
        assert excinfo.value.stage == "cut"
        assert "approved_clips.json" in excinfo.value.message
        assert "score" in (excinfo.value.hint or "")

    def test_malformed_file_raises(self, tmp_path: Path) -> None:
        (tmp_path / "approved_clips.json").write_text(json.dumps({"clips": "nope"}), encoding="utf-8")
        with pytest.raises(StageError) as excinfo:
            load_approved(tmp_path)
        assert "malformed" in excinfo.value.message

    def test_invalid_json_raises(self, tmp_path: Path) -> None:
        (tmp_path / "approved_clips.json").write_text("{not json", encoding="utf-8")
        with pytest.raises(StageError) as excinfo:
            load_approved(tmp_path)
        assert "Could not read" in excinfo.value.message


# --------------------------------------------------------------------------- #
# cut() stage
# --------------------------------------------------------------------------- #
class TestCutStage:
    def test_cuts_single_clip_and_writes_manifest(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path, [make_clip(1, 10.0, 40.0, title="Great moment")])
        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)

        result = cut(work, make_cfg(tmp_path), show_progress=False)

        assert isinstance(result, CutResult)
        assert (result.cut, result.reused) == (1, 0)
        assert result.cached is False
        assert result.path == work / "cuts.json"
        assert len(fake.calls) == 1
        args = fake.calls[0]
        assert flag_value(args, "-ss") == "9.800"
        assert flag_value(args, "-t") == "30.400"
        assert args[-1].endswith("clip_001.part.mp4")

        final = work / "clips" / "clip_001.mp4"
        assert final.is_file()
        assert not (work / "clips" / "clip_001.part.mp4").exists()

        manifest = read_json(result.path)
        assert manifest["video_id"] == "vid1"
        assert manifest["title"] == "My Video"
        assert manifest["video_duration"] == 100.0
        assert manifest["settings"] == {"pad_start": 0.2, "pad_end": 0.2, "preset": "veryfast", "crf": 16, "audio_bitrate": "192k"}
        assert manifest["source"]["path"] == str((work / "source.mp4").resolve())
        assert manifest["source"]["size_bytes"] == (work / "source.mp4").stat().st_size
        assert manifest["stats"] == {"approved": 1, "cut": 1, "reused": 0, "removed_stale": 0}

        clip = manifest["clips"][0]
        assert clip["index"] == 1
        assert clip["candidate_id"] == "c001"
        assert clip["title"] == "Great moment"
        assert clip["start"] == 10.0 and clip["end"] == 40.0 and clip["duration"] == 30.0
        assert clip["cut_start"] == 9.8 and clip["cut_end"] == 40.2 and clip["cut_duration"] == 30.4
        assert clip["path"] == "clips/clip_001.mp4"
        assert clip["size_bytes"] == final.stat().st_size
        assert clip["probed_duration"] == 30.4
        assert clip["width"] == 1920 and clip["height"] == 1080
        assert clip["video_codec"] == "h264" and clip["audio_codec"] == "aac"
        assert clip["cut_at"]

    def test_clamps_padding_to_video_bounds(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path, [make_clip(1, 0.1, 99.9)], duration=100.0)
        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)

        result = cut(work, make_cfg(tmp_path), show_progress=False)

        assert flag_value(fake.calls[0], "-ss") == "0.000"
        assert flag_value(fake.calls[0], "-t") == "100.000"
        clip = result.data["clips"][0]
        assert (clip["cut_start"], clip["cut_end"], clip["cut_duration"]) == (0.0, 100.0, 100.0)

    def test_cuts_multiple_clips_in_order(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        clips = [
            make_clip(1, 10.0, 40.0, title="First"),
            make_clip(2, 50.0, 80.0, title="جمع الشمل"),
        ]
        work = make_work(tmp_path, clips)
        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)

        result = cut(work, make_cfg(tmp_path), show_progress=False)

        assert (result.cut, result.reused) == (2, 0)
        assert [c["index"] for c in result.data["clips"]] == [1, 2]
        assert [c["title"] for c in result.data["clips"]] == ["First", "جمع الشمل"]
        assert [c["path"] for c in result.data["clips"]] == ["clips/clip_001.mp4", "clips/clip_002.mp4"]
        assert flag_value(fake.calls[1], "-ss") == "49.800"
        assert flag_value(fake.calls[1], "-t") == "30.400"
        assert (work / "clips" / "clip_002.mp4").is_file()

    def test_second_run_reuses_cached_cuts(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path)
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        first = cut(work, cfg, show_progress=False)
        assert first.cut == 1

        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)
        second = cut(work, cfg, show_progress=False)

        assert fake.calls == []
        assert (second.cut, second.reused) == (0, 1)
        assert second.cached is True
        assert second.data["stats"]["reused"] == 1
        assert second.data["clips"][0]["cut_at"] == first.data["clips"][0]["cut_at"]

    def test_force_recuts_every_clip(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path)
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        cut(work, cfg, show_progress=False)

        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)
        result = cut(work, cfg, force=True, show_progress=False)

        assert len(fake.calls) == 1
        assert (result.cut, result.reused) == (1, 0)
        assert result.cached is False

    def test_changed_padding_invalidates_cache(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        cut(work, make_cfg(tmp_path), show_progress=False)

        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)
        result = cut(work, make_cfg(tmp_path, **{"render.pad_start": 0.5}), show_progress=False)

        assert len(fake.calls) == 1
        assert flag_value(fake.calls[0], "-ss") == "9.500"
        assert (result.cut, result.reused) == (1, 0)

    def test_changed_clip_range_invalidates_cache(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path)
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        cut(work, cfg, show_progress=False)

        payload = read_json(work / "approved_clips.json")
        payload["clips"][0]["start"] = 12.0
        (work / "approved_clips.json").write_text(json.dumps(payload), encoding="utf-8")

        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)
        result = cut(work, cfg, show_progress=False)
        assert fake.calls and result.cut == 1 and result.reused == 0

    def test_changed_candidate_invalidates_cache(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path)
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        cut(work, cfg, show_progress=False)

        payload = read_json(work / "approved_clips.json")
        payload["clips"][0]["candidate_id"] = "c999"
        (work / "approved_clips.json").write_text(json.dumps(payload), encoding="utf-8")

        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)
        result = cut(work, cfg, show_progress=False)
        assert len(fake.calls) == 1 and result.cut == 1

    def test_changed_source_invalidates_cache(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path)
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        cut(work, cfg, show_progress=False)

        stat = (work / "source.mp4").stat()
        os.utime(work / "source.mp4", ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)
        result = cut(work, cfg, show_progress=False)
        assert len(fake.calls) == 1 and (result.cut, result.reused) == (1, 0)

    def test_missing_or_tampered_cut_file_is_recut(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path)
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        cut(work, cfg, show_progress=False)

        (work / "clips" / "clip_001.mp4").unlink()
        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)
        result = cut(work, cfg, show_progress=False)
        assert len(fake.calls) == 1 and result.cut == 1

        (work / "clips" / "clip_001.mp4").write_bytes(b"tampered with extra bytes")
        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)
        result = cut(work, cfg, show_progress=False)
        assert len(fake.calls) == 1 and result.cut == 1

    def test_stale_clip_files_are_removed(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        clips = [make_clip(1, 10.0, 40.0), make_clip(2, 50.0, 80.0)]
        work = make_work(tmp_path, clips)
        cfg = make_cfg(tmp_path)
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        cut(work, cfg, show_progress=False)
        assert (work / "clips" / "clip_002.mp4").is_file()

        payload = read_json(work / "approved_clips.json")
        payload["clips"] = payload["clips"][:1]
        (work / "approved_clips.json").write_text(json.dumps(payload), encoding="utf-8")

        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)
        result = cut(work, cfg, show_progress=False)

        assert fake.calls == []  # clip 1 is still valid and reused
        assert (result.cut, result.reused) == (0, 1)
        assert not (work / "clips" / "clip_002.mp4").exists()
        assert result.data["stats"]["removed_stale"] == 1
        assert [c["index"] for c in result.data["clips"]] == [1]

    def test_missing_approved_clips_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        (work / "approved_clips.json").unlink()
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        with pytest.raises(StageError) as excinfo:
            cut(work, make_cfg(tmp_path), show_progress=False)
        assert excinfo.value.stage == "cut"
        assert "approved_clips.json" in excinfo.value.message

    def test_empty_approved_clips_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path, [])
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        with pytest.raises(StageError) as excinfo:
            cut(work, make_cfg(tmp_path), show_progress=False)
        assert excinfo.value.stage == "cut"
        assert "No approved clips to cut" in excinfo.value.message
        assert "score" in (excinfo.value.hint or "")

    def test_missing_source_video_raises_cut_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        (work / "source.mp4").unlink()
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        with pytest.raises(StageError) as excinfo:
            cut(work, make_cfg(tmp_path), show_progress=False)
        assert excinfo.value.stage == "cut"
        assert "Cannot cut clips" in excinfo.value.message

    def test_invalid_clip_range_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path, [make_clip(1, 50.0, 40.0)])
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        with pytest.raises(StageError) as excinfo:
            cut(work, make_cfg(tmp_path), show_progress=False)
        assert excinfo.value.stage == "cut"
        assert "invalid time range" in excinfo.value.message

    def test_duplicate_index_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path, [make_clip(1, 10.0, 40.0), make_clip(1, 50.0, 80.0)])
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        with pytest.raises(StageError) as excinfo:
            cut(work, make_cfg(tmp_path), show_progress=False)
        assert "appears more than once" in excinfo.value.message

    def test_missing_clip_field_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path, [{"index": 1, "title": "No times"}])
        patch_ffmpeg(monkeypatch, FakeFFmpeg())
        with pytest.raises(StageError) as excinfo:
            cut(work, make_cfg(tmp_path), show_progress=False)
        assert "invalid index/start/end" in excinfo.value.message

    def test_ffmpeg_failure_cleans_temp_file_and_keeps_no_entry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = make_work(tmp_path)
        fake = FakeFFmpeg(fail_on=1)
        patch_ffmpeg(monkeypatch, fake)
        with pytest.raises(StageError) as excinfo:
            cut(work, make_cfg(tmp_path), show_progress=False)
        assert excinfo.value.stage == "cut"
        assert "boom" in excinfo.value.message
        assert not (work / "clips" / "clip_001.part.mp4").exists()
        assert not (work / "clips" / "clip_001.mp4").exists()

    def test_ffmpeg_without_output_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        patch_ffmpeg(monkeypatch, FakeFFmpeg(write_output=False))
        with pytest.raises(StageError) as excinfo:
            cut(work, make_cfg(tmp_path), show_progress=False)
        assert excinfo.value.stage == "cut"
        assert "did not produce a file" in excinfo.value.message

    def test_partial_failure_is_resumable(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        clips = [make_clip(1, 10.0, 40.0), make_clip(2, 50.0, 80.0)]
        work = make_work(tmp_path, clips)
        cfg = make_cfg(tmp_path)
        patch_ffmpeg(monkeypatch, FakeFFmpeg(fail_on=2))
        with pytest.raises(StageError):
            cut(work, cfg, show_progress=False)

        partial = read_json(cuts_path(work))
        assert [c["index"] for c in partial["clips"]] == [1]
        assert (work / "clips" / "clip_001.mp4").is_file()
        assert not (work / "clips" / "clip_002.mp4").exists()

        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)
        result = cut(work, cfg, show_progress=False)
        assert len(fake.calls) == 1
        assert flag_value(fake.calls[0], "-ss") == "49.800"
        assert (result.cut, result.reused) == (1, 1)
        assert [c["index"] for c in result.data["clips"]] == [1, 2]
        assert result.data["stats"] == {"approved": 2, "cut": 1, "reused": 1, "removed_stale": 0}

    def test_duration_falls_back_to_ffprobe_when_info_has_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = make_work(tmp_path, [make_clip(1, 0.0, 50.0)])
        info = read_json(work / "info.json")
        info["duration"] = None
        (work / "info.json").write_text(json.dumps(info), encoding="utf-8")
        fake = FakeFFmpeg()
        monkeypatch.setattr(cut_stage, "run_ffmpeg", fake)
        monkeypatch.setattr(cut_stage, "ffprobe_info", fake_probe(duration=50.1))

        result = cut(work, make_cfg(tmp_path), show_progress=False)
        assert result.data["video_duration"] == 50.1
        assert result.data["clips"][0]["cut_end"] == 50.1

    def test_progress_bar_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        fake = FakeFFmpeg()
        patch_ffmpeg(monkeypatch, fake)
        result = cut(work, make_cfg(tmp_path), show_progress=True)
        assert result.cut == 1
