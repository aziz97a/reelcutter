"""Unit tests for reelcutter.render (output naming, FFmpeg args, NVENC fallback, caching)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from reelcutter import render as render_stage
from reelcutter.config import DEFAULTS, Config, deep_merge
from reelcutter.render import (
    ENCODERS,
    NVENC_CODEC,
    X264_CODEC,
    RenderResult,
    build_encode_args,
    load_reframes,
    output_filename,
    render,
    render_settings,
    renders_path,
    video_folder_name,
)
from reelcutter.utils import StageError, file_signature, read_json, write_json


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def make_cfg(tmp_path: Path, **overrides: object) -> Config:
    data = deep_merge(DEFAULTS, {"paths": {"work_dir": str(tmp_path / "work"), "output_dir": str(tmp_path / "out")}})
    cfg = Config(data, tmp_path)
    cfg.apply_overrides(overrides)
    return cfg


def make_clip(index: int = 1, title: str = "Hello World", **extra: Any) -> dict[str, Any]:
    clip: dict[str, Any] = {
        "index": index,
        "candidate_id": f"c{index:03d}",
        "rank_index": index,
        "title": title,
        "path": f"reframed/clip_{index:03d}.mp4",
        "start": 10.0,
        "end": 40.0,
        "duration": 30.0,
        "cut_start": 9.8,
        "cut_end": 40.2,
        "cut_duration": 30.4,
    }
    clip.update(extra)
    return clip


def make_work(
    tmp_path: Path,
    clips: list[dict[str, Any]] | None = None,
    *,
    video_id: str = "vid1",
    title: str = "My Video",
    create_files: bool = True,
) -> Path:
    work = tmp_path / video_id
    (work / "reframed").mkdir(parents=True, exist_ok=True)
    clips = clips if clips is not None else [make_clip()]
    for clip in clips:
        path = work / str(clip["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if create_files and not path.exists():
            path.write_bytes(f"reframed data {clip['index']}".encode("utf-8"))
    payload = {"video_id": video_id, "title": title, "clips": clips}
    (work / "reframes.json").write_text(json.dumps(payload), encoding="utf-8")
    (work / "transcript.json").write_text(json.dumps({"segments": []}), encoding="utf-8")
    return work


class FakeFFmpeg:
    """Stand-in for run_ffmpeg: records arguments, simulates NVENC failures, writes outputs."""

    def __init__(
        self,
        *,
        fail_nvenc: bool = False,
        fail_nvenc_after: int | None = None,
        fail_on: int | None = None,
        write_output: bool = True,
    ) -> None:
        self.calls: list[list[str]] = []
        self.fail_nvenc = fail_nvenc
        self.fail_nvenc_after = fail_nvenc_after
        self.fail_on = fail_on
        self.write_output = write_output
        self._nvenc_calls = 0

    def __call__(self, args: list[str], *, stage: str = "ffmpeg", **kwargs: Any) -> subprocess.CompletedProcess[str]:
        args = [str(a) for a in args]
        self.calls.append(args)
        output = Path(args[-1])
        nvenc_fail = False
        if NVENC_CODEC in args:
            self._nvenc_calls += 1
            if self.fail_nvenc:
                nvenc_fail = True
            elif self.fail_nvenc_after is not None and self._nvenc_calls > self.fail_nvenc_after:
                nvenc_fail = True
        if nvenc_fail or (self.fail_on is not None and len(self.calls) == self.fail_on):
            if self.write_output:
                output.write_bytes(b"partial output")
            raise StageError(stage, "FFmpeg failed with exit code 1:\nNo NVENC capable devices found")
        if self.write_output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(f"rendered clip {len(self.calls)}".encode("utf-8"))
        return subprocess.CompletedProcess(args, 0, "", "")


def test_caption_cache_and_encoder_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = make_work(tmp_path, [make_clip(), make_clip(2, cut_start=50, cut_end=70)])
    cfg = make_cfg(tmp_path)
    fake = FakeFFmpeg(fail_nvenc=True)
    patch_render(monkeypatch, fake)
    word = {"start": 10, "end": 11, "word": "First"}
    transcript = {"segments": [{"words": [word]}]}
    write_json(work / "transcript.json", transcript)
    render(work, cfg, show_progress=False)
    for args in fake.calls[:2]:
        assert args[args.index("-vf") + 1] == "ass=clip_001.ass:shaping=complex"
    assert "-vf" not in fake.calls[2]
    assert render(work, cfg, show_progress=False).cached
    word["word"] = "Changed"
    write_json(work / "transcript.json", transcript)
    render(work, cfg, show_progress=False)
    assert len(fake.calls) == 5
    cfg.set("captions.enabled", False)
    render(work, cfg, show_progress=False)
    assert "-vf" not in fake.calls[-1]


def test_caption_cut_matching(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = make_work(tmp_path)
    cut = work / "cut.mp4"
    cut.write_bytes(b"cut")
    manifest = read_json(work / "reframes.json")
    clip = manifest["clips"][0]
    del clip["cut_start"]
    clip["source"] = file_signature(cut)
    write_json(work / "reframes.json", manifest)
    write_json(work / "cuts.json", {"clips": [make_clip(path=cut.name)]})
    write_json(work / "transcript.json", {"segments": [{"words": [
        {"start": 10, "end": 11, "word": "Test"}]}]})
    patch_render(monkeypatch, FakeFFmpeg())
    render(work, make_cfg(tmp_path), show_progress=False)
    assert "0:00:00.20" in (work / "captions" / "clip_001.ass").read_text(encoding="utf-8")
    cut.write_bytes(b"changed")
    with pytest.raises(StageError, match="disagree"):
        render(work, make_cfg(tmp_path), show_progress=False)


def fake_probe(*, duration: float = 30.4) -> Any:
    def _probe(path: Path, *, stage: str = "probe") -> dict[str, Any]:
        return {
            "duration": duration,
            "width": 1080,
            "height": 1920,
            "fps": 30.0,
            "has_video": True,
            "has_audio": True,
            "video_codec": "h264",
            "audio_codec": "aac",
            "size_bytes": Path(path).stat().st_size,
        }

    return _probe


def patch_render(monkeypatch: pytest.MonkeyPatch, fake: FakeFFmpeg, probe: Any = None) -> None:
    monkeypatch.setattr(render_stage, "run_ffmpeg", fake)
    monkeypatch.setattr(render_stage, "ffprobe_info", probe or fake_probe())


def flag_value(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
class TestRenderSettings:
    def test_defaults(self, tmp_path: Path) -> None:
        assert render_settings(make_cfg(tmp_path)) == {
            "encoder": "auto",
            "nvenc_preset": "p5",
            "nvenc_cq": 23,
            "x264_preset": "veryfast",
            "x264_crf": 21,
            "audio_bitrate": "128k",
        }

    def test_encoder_is_case_insensitive_and_trimmed(self, tmp_path: Path) -> None:
        assert render_settings(make_cfg(tmp_path, **{"render.encoder": "  NVENC "}))["encoder"] == "nvenc"
        assert render_settings(make_cfg(tmp_path, **{"render.encoder": "LIBX264"}))["encoder"] == "libx264"

    def test_overrides(self, tmp_path: Path) -> None:
        cfg = make_cfg(
            tmp_path,
            **{
                "render.encoder": "libx264",
                "render.nvenc_preset": "p4",
                "render.nvenc_cq": 26,
                "render.x264_preset": "fast",
                "render.x264_crf": 19,
                "render.audio_bitrate": "160k",
            },
        )
        assert render_settings(cfg) == {
            "encoder": "libx264",
            "nvenc_preset": "p4",
            "nvenc_cq": 26,
            "x264_preset": "fast",
            "x264_crf": 19,
            "audio_bitrate": "160k",
        }

    @pytest.mark.parametrize("value", ["gpu", "h264", "", "auto2"])
    def test_invalid_encoder_raises(self, tmp_path: Path, value: str) -> None:
        cfg = make_cfg(tmp_path, **{"render.encoder": value})
        with pytest.raises(StageError) as excinfo:
            render_settings(cfg)
        assert excinfo.value.stage == "config"
        assert "render.encoder" in excinfo.value.message
        assert excinfo.value.hint and "--encoder" in excinfo.value.hint

    @pytest.mark.parametrize(
        "overrides",
        [
            {"render.nvenc_cq": 52},
            {"render.nvenc_cq": -1},
            {"render.nvenc_cq": 23.5},
            {"render.nvenc_cq": "high"},
            {"render.x264_crf": 60},
            {"render.x264_crf": "low"},
            {"render.nvenc_preset": "  "},
            {"render.x264_preset": ""},
            {"render.audio_bitrate": ""},
        ],
    )
    def test_invalid_settings_raise_config_error(self, tmp_path: Path, overrides: dict[str, Any]) -> None:
        cfg = make_cfg(tmp_path, **overrides)
        with pytest.raises(StageError) as excinfo:
            render_settings(cfg)
        assert excinfo.value.stage == "config"

    def test_encoders_constant(self) -> None:
        assert ENCODERS == ("auto", "nvenc", "libx264")


class TestOutputNaming:
    def test_sanitises_video_title_for_folder(self) -> None:
        assert video_folder_name('How to: sound "smart"/?', "vid1") == "How to sound smart [vid1]"

    def test_empty_title_falls_back_to_video_id(self) -> None:
        assert video_folder_name("", "8S0FDjFBj8o") == "8S0FDjFBj8o [8S0FDjFBj8o]"
        assert video_folder_name("???", "8S0FDjFBj8o") == "8S0FDjFBj8o [8S0FDjFBj8o]"

    def test_preserves_arabic_title(self) -> None:
        assert video_folder_name("جمع الشمل لا التفرق", "vid1") == "جمع الشمل لا التفرق [vid1]"

    def test_output_filename_format(self) -> None:
        assert output_filename(1, "Hello World") == "1_Hello World.mp4"
        assert output_filename(12, "TED Talk: Nonsense/Words?") == "12_TED Talk Nonsense Words.mp4"

    def test_output_filename_fallback_and_reserved_names(self) -> None:
        assert output_filename(3, "") == "3_clip_3.mp4"
        assert output_filename(3, "???") == "3_clip_3.mp4"
        assert output_filename(1, "CON") == "1_CON_.mp4"

    def test_long_titles_are_truncated(self) -> None:
        name = output_filename(1, "word " * 40)
        assert name.startswith("1_word")
        assert name.endswith(".mp4")
        assert len(name) < 90


class TestBuildEncodeArgs:
    def settings(self) -> dict[str, Any]:
        return {
            "encoder": "auto",
            "nvenc_preset": "p5",
            "nvenc_cq": 23,
            "x264_preset": "veryfast",
            "x264_crf": 21,
            "audio_bitrate": "128k",
        }

    def test_nvenc_args(self, tmp_path: Path) -> None:
        args = build_encode_args(
            tmp_path / "in.mp4", tmp_path / "out.mp4", codec=NVENC_CODEC, settings=self.settings()
        )
        assert flag_value(args, "-i") == str(tmp_path / "in.mp4")
        assert flag_value(args, "-c:v") == "h264_nvenc"
        assert flag_value(args, "-preset") == "p5"
        assert flag_value(args, "-rc") == "vbr"
        assert flag_value(args, "-cq") == "23"
        assert flag_value(args, "-b:v") == "0"
        assert flag_value(args, "-pix_fmt") == "yuv420p"
        assert flag_value(args, "-c:a") == "aac"
        assert flag_value(args, "-b:a") == "128k"
        assert flag_value(args, "-movflags") == "+faststart"
        assert "0:a:0?" in args
        assert "-crf" not in args
        assert args[-1] == str(tmp_path / "out.mp4")

    def test_libx264_args(self, tmp_path: Path) -> None:
        args = build_encode_args(
            tmp_path / "in.mp4", tmp_path / "out.mp4", codec=X264_CODEC, settings=self.settings()
        )
        assert flag_value(args, "-c:v") == "libx264"
        assert flag_value(args, "-preset") == "veryfast"
        assert flag_value(args, "-crf") == "21"
        assert "-cq" not in args and "-rc" not in args
        assert flag_value(args, "-pix_fmt") == "yuv420p"
        assert flag_value(args, "-movflags") == "+faststart"

    def test_unknown_codec_raises(self, tmp_path: Path) -> None:
        with pytest.raises(StageError) as excinfo:
            build_encode_args(tmp_path / "in.mp4", tmp_path / "out.mp4", codec="vp9", settings=self.settings())
        assert excinfo.value.stage == "render"


class TestLoadReframes:
    def test_missing_manifest_raises(self, tmp_path: Path) -> None:
        with pytest.raises(StageError) as excinfo:
            load_reframes(tmp_path)
        assert excinfo.value.stage == "render"
        assert "reframes.json" in excinfo.value.message
        assert "reframe" in (excinfo.value.hint or "")

    def test_malformed_manifest_raises(self, tmp_path: Path) -> None:
        (tmp_path / "reframes.json").write_text(json.dumps({"clips": {}}), encoding="utf-8")
        with pytest.raises(StageError) as excinfo:
            load_reframes(tmp_path)
        assert "malformed" in excinfo.value.message


# --------------------------------------------------------------------------- #
# render() stage
# --------------------------------------------------------------------------- #
class TestRenderStage:
    def test_renders_single_clip_with_nvenc(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        fake = FakeFFmpeg()
        patch_render(monkeypatch, fake)

        result = render(work, make_cfg(tmp_path), show_progress=False)

        assert isinstance(result, RenderResult)
        assert (result.rendered, result.reused, result.removed) == (1, 0, 0)
        assert result.cached is False
        assert result.encoder == NVENC_CODEC
        out_path = tmp_path / "out" / "My Video [vid1]" / "1_Hello World.mp4"
        assert result.outputs == [out_path]
        assert result.output_dir == tmp_path / "out" / "My Video [vid1]"
        assert result.path == renders_path(work) == work / "renders.json"
        assert out_path.is_file()
        assert not (out_path.parent / "1_Hello World.part.mp4").exists()

        assert len(fake.calls) == 1
        args = fake.calls[0]
        assert flag_value(args, "-i") == str(work / "reframed" / "clip_001.mp4")
        assert flag_value(args, "-c:v") == "h264_nvenc"
        assert flag_value(args, "-cq") == "23"
        assert args[-1].endswith("1_Hello World.part.mp4")

        manifest = read_json(result.path)
        assert manifest["video_id"] == "vid1"
        assert manifest["title"] == "My Video"
        assert manifest["output_dir"] == str(tmp_path / "out" / "My Video [vid1]")
        assert manifest["stats"] == {
            "clips": 1,
            "planned": 1,
            "rendered": 1,
            "reused": 0,
            "removed_stale": 0,
            "encoder": "h264_nvenc",
        }
        entry = manifest["clips"][0]
        assert entry["index"] == 1
        assert entry["candidate_id"] == "c001"
        assert entry["title"] == "Hello World"
        assert entry["output"] == str(out_path)
        assert entry["encoder"] == "h264_nvenc"
        assert entry["size_bytes"] == out_path.stat().st_size
        assert entry["duration"] == 30.4
        assert entry["width"] == 1080 and entry["height"] == 1920
        assert entry["video_codec"] == "h264" and entry["audio_codec"] == "aac"
        assert entry["audio_bitrate"] == "128k"
        assert entry["plan"]["output"] == str(out_path)
        assert entry["plan"]["settings"]["audio_bitrate"] == "128k"

    def test_sanitises_folder_and_file_names(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        clip = make_clip(2, title="TED Talk: Nonsense/Words?")
        work = make_work(tmp_path, [clip], title='How to: sound "smart"/?')
        patch_render(monkeypatch, FakeFFmpeg())

        result = render(work, make_cfg(tmp_path), show_progress=False)

        out_path = tmp_path / "out" / "How to sound smart [vid1]" / "2_TED Talk Nonsense Words.mp4"
        assert result.outputs == [out_path]
        assert out_path.is_file()

    def test_renders_arabic_titles(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path, [make_clip(1, title="جمع الشمل لا التفرق")], title="خطاب")
        patch_render(monkeypatch, FakeFFmpeg())

        result = render(work, make_cfg(tmp_path), show_progress=False)

        assert result.outputs == [tmp_path / "out" / "خطاب [vid1]" / "1_جمع الشمل لا التفرق.mp4"]
        assert result.outputs[0].is_file()

    def test_libx264_encoder(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        fake = FakeFFmpeg()
        patch_render(monkeypatch, fake)

        result = render(work, make_cfg(tmp_path, **{"render.encoder": "libx264"}), show_progress=False)

        assert result.encoder == X264_CODEC
        args = fake.calls[0]
        assert flag_value(args, "-c:v") == "libx264"
        assert flag_value(args, "-crf") == "21"
        assert NVENC_CODEC not in args

    def test_nvenc_only_raises_clear_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        fake = FakeFFmpeg(fail_nvenc=True)
        patch_render(monkeypatch, fake)
        cfg = make_cfg(tmp_path, **{"render.encoder": "nvenc"})

        with pytest.raises(StageError) as excinfo:
            render(work, cfg, show_progress=False)

        assert excinfo.value.stage == "render"
        assert "h264_nvenc failed" in excinfo.value.message
        assert "render.encoder: auto" in (excinfo.value.hint or "")
        assert len(fake.calls) == 1
        out_path = tmp_path / "out" / "My Video [vid1]" / "1_Hello World.mp4"
        assert not out_path.exists()
        assert not (out_path.parent / "1_Hello World.part.mp4").exists()
        assert not renders_path(work).exists()

    def test_auto_falls_back_to_libx264(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        fake = FakeFFmpeg(fail_nvenc=True)
        patch_render(monkeypatch, fake)

        result = render(work, make_cfg(tmp_path), show_progress=False)

        assert (result.rendered, result.reused) == (1, 0)
        assert result.encoder == X264_CODEC
        assert len(fake.calls) == 2
        assert NVENC_CODEC in fake.calls[0]
        assert flag_value(fake.calls[1], "-c:v") == "libx264"
        assert result.outputs[0].is_file()
        assert not (result.outputs[0].parent / "1_Hello World.part.mp4").exists()
        manifest = read_json(result.path)
        assert manifest["settings"]["encoder"] == "auto"
        assert manifest["stats"]["encoder"] == "libx264"
        assert manifest["clips"][0]["encoder"] == "libx264"

    def test_auto_fallback_midway_switches_remaining_clips(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        clips = [make_clip(1, "First"), make_clip(2, "Second")]
        work = make_work(tmp_path, clips)
        fake = FakeFFmpeg(fail_nvenc_after=1)
        patch_render(monkeypatch, fake)

        result = render(work, make_cfg(tmp_path), show_progress=False)

        assert (result.rendered, result.reused) == (2, 0)
        assert result.encoder == "mixed"
        assert len(fake.calls) == 3
        assert NVENC_CODEC in fake.calls[0]
        assert NVENC_CODEC in fake.calls[1]
        assert flag_value(fake.calls[2], "-c:v") == "libx264"
        manifest = read_json(result.path)
        assert manifest["stats"]["encoder"] == "mixed"
        assert [c["encoder"] for c in manifest["clips"]] == ["h264_nvenc", "libx264"]
        assert all(path.is_file() for path in result.outputs)

    def test_second_run_reuses_cached_renders(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path)
        patch_render(monkeypatch, FakeFFmpeg())
        first = render(work, cfg, show_progress=False)
        assert first.rendered == 1

        fake = FakeFFmpeg()
        patch_render(monkeypatch, fake)
        second = render(work, cfg, show_progress=False)

        assert fake.calls == []
        assert (second.rendered, second.reused) == (0, 1)
        assert second.cached is True
        assert second.encoder == NVENC_CODEC
        assert second.outputs == first.outputs
        manifest = read_json(second.path)
        assert manifest["stats"]["rendered"] == 0
        assert manifest["stats"]["reused"] == 1
        assert manifest["clips"][0]["rendered_at"] == first.data["clips"][0]["rendered_at"]

    def test_force_rerenders_every_clip(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path)
        patch_render(monkeypatch, FakeFFmpeg())
        render(work, cfg, show_progress=False)

        fake = FakeFFmpeg()
        patch_render(monkeypatch, fake)
        result = render(work, cfg, force=True, show_progress=False)

        assert len(fake.calls) == 1
        assert (result.rendered, result.reused) == (1, 0)
        assert result.cached is False

    def test_changed_reframed_file_invalidates_render(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path)
        patch_render(monkeypatch, FakeFFmpeg())
        render(work, cfg, show_progress=False)

        (work / "reframed" / "clip_001.mp4").write_bytes(b"re-reframed clip with a different size")

        fake = FakeFFmpeg()
        patch_render(monkeypatch, fake)
        result = render(work, cfg, show_progress=False)
        assert len(fake.calls) == 1
        assert (result.rendered, result.reused) == (1, 0)

    def test_changed_render_settings_invalidate_cache(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        patch_render(monkeypatch, FakeFFmpeg())
        render(work, make_cfg(tmp_path, **{"render.encoder": "libx264"}), show_progress=False)

        fake = FakeFFmpeg()
        patch_render(monkeypatch, fake)
        result = render(work, make_cfg(tmp_path, **{"render.encoder": "libx264", "render.x264_crf": 18}), show_progress=False)
        assert len(fake.calls) == 1
        assert flag_value(fake.calls[0], "-crf") == "18"
        assert result.rendered == 1

    def test_missing_output_file_is_rerendered(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path)
        patch_render(monkeypatch, FakeFFmpeg())
        first = render(work, cfg, show_progress=False)
        first.outputs[0].unlink()

        fake = FakeFFmpeg()
        patch_render(monkeypatch, fake)
        result = render(work, cfg, show_progress=False)
        assert len(fake.calls) == 1
        assert (result.rendered, result.reused) == (0, 0) or (result.rendered, result.reused) == (1, 0)

    def test_renamed_clip_removes_stale_output(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path, [make_clip(1, "Old Title")])
        cfg = make_cfg(tmp_path)
        patch_render(monkeypatch, FakeFFmpeg())
        first = render(work, cfg, show_progress=False)
        old_out = first.outputs[0]
        assert old_out.name == "1_Old Title.mp4"

        payload = read_json(work / "reframes.json")
        payload["clips"][0]["title"] = "New Title"
        (work / "reframes.json").write_text(json.dumps(payload), encoding="utf-8")

        fake = FakeFFmpeg()
        patch_render(monkeypatch, fake)
        result = render(work, cfg, show_progress=False)

        new_out = tmp_path / "out" / "My Video [vid1]" / "1_New Title.mp4"
        assert result.outputs == [new_out]
        assert new_out.is_file()
        assert not old_out.exists()
        assert result.removed == 1
        manifest = read_json(result.path)
        assert manifest["stats"]["removed_stale"] == 1
        assert manifest["removed_stale"] == [str(old_out)]

    def test_old_outputs_outside_output_dir_are_not_deleted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = make_work(tmp_path)
        outside = tmp_path / "precious.mp4"
        outside.write_bytes(b"keep me")
        old_manifest = {
            "clips": [
                {
                    "index": 99,
                    "candidate_id": "c099",
                    "title": "Old",
                    "output": str(outside),
                    "encoder": "libx264",
                    "size_bytes": outside.stat().st_size,
                }
            ]
        }
        (work / "renders.json").write_text(json.dumps(old_manifest), encoding="utf-8")
        patch_render(monkeypatch, FakeFFmpeg())

        result = render(work, make_cfg(tmp_path), show_progress=False)

        assert result.rendered == 1
        assert result.removed == 0
        assert outside.is_file()
        assert outside.read_bytes() == b"keep me"

    def test_missing_reframes_manifest_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        (work / "reframes.json").unlink()
        patch_render(monkeypatch, FakeFFmpeg())
        with pytest.raises(StageError) as excinfo:
            render(work, make_cfg(tmp_path), show_progress=False)
        assert excinfo.value.stage == "render"
        assert "reframes.json" in excinfo.value.message
        assert "reframe" in (excinfo.value.hint or "")

    def test_empty_reframes_manifest_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path, [])
        patch_render(monkeypatch, FakeFFmpeg())
        with pytest.raises(StageError) as excinfo:
            render(work, make_cfg(tmp_path), show_progress=False)
        assert excinfo.value.stage == "render"
        assert "no clips to render" in excinfo.value.message

    def test_missing_reframed_file_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path, create_files=False)
        patch_render(monkeypatch, FakeFFmpeg())
        with pytest.raises(StageError) as excinfo:
            render(work, make_cfg(tmp_path), show_progress=False)
        assert excinfo.value.stage == "render"
        assert "Reframed clip file is missing" in excinfo.value.message
        assert "reframe" in (excinfo.value.hint or "")

    def test_duplicate_index_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path, [make_clip(1, "A"), make_clip(1, "B")])
        patch_render(monkeypatch, FakeFFmpeg())
        with pytest.raises(StageError) as excinfo:
            render(work, make_cfg(tmp_path), show_progress=False)
        assert "appears more than once" in excinfo.value.message

    def test_ffmpeg_failure_cleans_temp_and_keeps_no_entry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = make_work(tmp_path)
        fake = FakeFFmpeg(fail_on=1)
        patch_render(monkeypatch, fake)
        with pytest.raises(StageError) as excinfo:
            render(work, make_cfg(tmp_path, **{"render.encoder": "libx264"}), show_progress=False)
        assert excinfo.value.stage == "render"
        out_path = tmp_path / "out" / "My Video [vid1]" / "1_Hello World.mp4"
        assert not out_path.exists()
        assert not (out_path.parent / "1_Hello World.part.mp4").exists()

    def test_ffmpeg_without_output_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        patch_render(monkeypatch, FakeFFmpeg(write_output=False))
        with pytest.raises(StageError) as excinfo:
            render(work, make_cfg(tmp_path, **{"render.encoder": "libx264"}), show_progress=False)
        assert excinfo.value.stage == "render"
        assert "did not produce a file" in excinfo.value.message

    def test_partial_failure_is_resumable(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        clips = [make_clip(1, "First"), make_clip(2, "Second")]
        work = make_work(tmp_path, clips)
        cfg = make_cfg(tmp_path, **{"render.encoder": "libx264"})
        patch_render(monkeypatch, FakeFFmpeg(fail_on=2))
        with pytest.raises(StageError):
            render(work, cfg, show_progress=False)

        partial = read_json(renders_path(work))
        assert [c["index"] for c in partial["clips"]] == [1]
        assert partial["stats"]["clips"] == 1 and partial["stats"]["planned"] == 2
        assert (tmp_path / "out" / "My Video [vid1]" / "1_First.mp4").is_file()
        assert not (tmp_path / "out" / "My Video [vid1]" / "2_Second.mp4").exists()

        fake = FakeFFmpeg()
        patch_render(monkeypatch, fake)
        result = render(work, cfg, show_progress=False)
        assert len(fake.calls) == 1
        assert flag_value(fake.calls[0], "-i") == str(work / "reframed" / "clip_002.mp4")
        assert (result.rendered, result.reused) == (1, 1)
        assert [c["index"] for c in result.data["clips"]] == [1, 2]
        assert result.data["stats"] == {
            "clips": 2,
            "planned": 2,
            "rendered": 1,
            "reused": 1,
            "removed_stale": 0,
            "encoder": "libx264",
        }
        assert all(path.is_file() for path in result.outputs)

    def test_progress_bar_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        patch_render(monkeypatch, FakeFFmpeg())
        result = render(work, make_cfg(tmp_path), show_progress=True)
        assert result.rendered == 1

def test_distinct_sources_with_same_title() -> None:
    """Preserve the distinguishing hash even with long local filenames."""
    prefix = "lecture" * 15
    assert video_folder_name("Talk", prefix + "_12345678") != video_folder_name("Talk", prefix + "_87654321")
