"""Unit tests for reelcutter.utils (pure logic + local IO only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reelcutter import utils
from reelcutter.config import DEFAULTS, Config, deep_merge


class TestSanitizeFilename:
    def test_removes_windows_illegal_characters(self) -> None:
        assert utils.sanitize_filename('a<b>c:d"e/f\\g|h?i*j') == "a b c d e f g h i j"

    def test_collapses_whitespace_and_strips_dots(self) -> None:
        assert utils.sanitize_filename("  hello   world...  ") == "hello world"

    def test_preserves_arabic_text(self) -> None:
        assert utils.sanitize_filename("مرحبا بالعالم") == "مرحبا بالعالم"

    def test_avoids_reserved_device_names(self) -> None:
        assert utils.sanitize_filename("CON") == "CON_"
        assert utils.sanitize_filename("nul") == "nul_"
        assert utils.sanitize_filename("com1") == "com1_"

    def test_empty_becomes_fallback(self) -> None:
        assert utils.sanitize_filename("   ") == "untitled"
        assert utils.sanitize_filename('<>:"/\\|?*', fallback="clip") == "clip"

    def test_truncates_on_word_boundary(self) -> None:
        result = utils.sanitize_filename("one two three four five six seven eight nine ten", max_length=20)
        assert len(result) <= 20
        assert result == "one two three four"

    def test_keeps_extension_text_inside_name(self) -> None:
        assert utils.sanitize_filename("part1.2 final") == "part1.2 final"


class TestFormatting:
    @pytest.mark.parametrize(
        ("seconds", "expected"),
        [(0, "00:00"), (59, "00:59"), (61, "01:01"), (3599, "59:59"), (3600, "1:00:00"), (3661.5, "1:01:01"), (None, "--:--"), (-5, "--:--")],
    )
    def test_fmt_time(self, seconds: float | None, expected: str) -> None:
        assert utils.fmt_time(seconds) == expected

    def test_fmt_time_decimals(self) -> None:
        assert utils.fmt_time(61.25, decimals=2) == "01:01.25"

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(0, "0 B"), (512, "512 B"), (2048, "2.0 KB"), (5 * 1024 * 1024, "5.0 MB"), (None, "0 B")],
    )
    def test_fmt_bytes(self, value: float | None, expected: str) -> None:
        assert utils.fmt_bytes(value) == expected

    def test_tail_returns_last_lines(self) -> None:
        text = "\n".join(f"line {i}" for i in range(30))
        assert utils.tail(text, 3) == "line 27\nline 28\nline 29"
        assert utils.tail(None) == ""


class TestJsonIo:
    def test_roundtrip_preserves_unicode(self, tmp_path: Path) -> None:
        path = tmp_path / "sub" / "data.json"
        payload = {"title": "مرحبا", "values": [1, 2.5, None], "nested": {"ok": True}}
        utils.write_json(path, payload)
        assert utils.read_json(path) == payload

    def test_writes_null_and_leaves_no_temp_files(self, tmp_path: Path) -> None:
        path = tmp_path / "heatmap.json"
        utils.write_json(path, None)
        assert path.read_text(encoding="utf-8").strip() == "null"
        assert json.loads(path.read_text(encoding="utf-8")) is None
        assert [p.name for p in tmp_path.iterdir()] == ["heatmap.json"]


class TestModelMatching:
    @pytest.mark.parametrize(
        ("wanted", "installed", "expected"),
        [
            ("gemma4:e2b-it-q4_K_M", ["gemma4:e2b-it-q4_K_M", "qwen3.5:latest"], True),
            ("gemma4", ["gemma4:latest"], True),
            ("gemma4:latest", ["gemma4"], True),
            ("qwen3.5:latest", ["gemma4:e2b-it-q4_K_M"], False),
            ("gemma4:e2b-it-q4_K_M", [], False),
        ],
    )
    def test_model_installed(self, wanted: str, installed: list[str], expected: bool) -> None:
        assert utils._model_installed(wanted, installed) is expected


class TestFfprobeHelpers:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("30000/1001", 29.97), ("25/1", 25.0), ("0/0", None), ("N/A", None), (None, None), ("", None)],
    )
    def test_parse_rate(self, raw: str | None, expected: float | None) -> None:
        assert utils._parse_rate(raw) == expected


def test_stage_error_keeps_context() -> None:
    err = utils.StageError("transcribe", "boom", hint="retry")
    assert err.stage == "transcribe"
    assert err.message == "boom"
    assert err.hint == "retry"
    assert str(err) == "boom"


class TestFileSignature:
    def test_contains_resolved_path_size_and_mtime(self, tmp_path: Path) -> None:
        path = tmp_path / "clip.mp4"
        path.write_bytes(b"12345")
        sig = utils.file_signature(path)
        assert sig == {
            "path": str(path.resolve()),
            "size_bytes": 5,
            "mtime_ns": path.stat().st_mtime_ns,
        }

    def test_changes_when_file_changes(self, tmp_path: Path) -> None:
        path = tmp_path / "clip.mp4"
        path.write_bytes(b"12345")
        first = utils.file_signature(path)
        path.write_bytes(b"123456")
        second = utils.file_signature(path)
        assert second["size_bytes"] == 6
        assert second != first

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(OSError):
            utils.file_signature(tmp_path / "nope.mp4")


class TestCheckNvenc:
    def test_missing_ffmpeg_is_a_warning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(utils.shutil, "which", lambda name: None)
        result = utils.check_nvenc()
        assert result.name == "NVENC (h264_nvenc)"
        assert result.status == "warn"
        assert result.fix

    def test_success_is_ok_and_uses_nvenc_test_encode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: object) -> object:
            calls.append(list(cmd))
            return utils.subprocess.CompletedProcess(cmd, 0, "", "")

        monkeypatch.setattr(utils.shutil, "which", lambda name: "ffmpeg.exe")
        monkeypatch.setattr(utils.subprocess, "run", fake_run)
        result = utils.check_nvenc()
        assert result.status == "ok"
        assert "h264_nvenc works" in result.detail
        assert len(calls) == 1
        cmd = calls[0]
        assert cmd[0] == "ffmpeg.exe"
        assert "h264_nvenc" in cmd
        assert cmd[cmd.index("-preset") + 1] == "p5"
        assert cmd[cmd.index("-cq") + 1] == "23"
        assert cmd[cmd.index("-b:v") + 1] == "0"
        assert "lavfi" in cmd
        assert cmd[-1] == "-"

    def test_failed_encode_is_a_warning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(cmd: list[str], **kwargs: object) -> object:
            return utils.subprocess.CompletedProcess(cmd, 1, "", "No NVENC capable devices found\n")

        monkeypatch.setattr(utils.shutil, "which", lambda name: "ffmpeg.exe")
        monkeypatch.setattr(utils.subprocess, "run", fake_run)
        result = utils.check_nvenc()
        assert result.status == "warn"
        assert "not usable" in result.detail
        assert "libx264" in result.detail
        assert "render.encoder: libx264" in result.fix

    def test_timeout_or_os_error_is_a_warning(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(cmd: list[str], **kwargs: object) -> object:
            raise utils.subprocess.TimeoutExpired(cmd, 60)

        monkeypatch.setattr(utils.shutil, "which", lambda name: "ffmpeg.exe")
        monkeypatch.setattr(utils.subprocess, "run", fake_run)
        result = utils.check_nvenc()
        assert result.status == "warn"
        assert "TimeoutExpired" in result.detail


class TestRunPreflightNvenc:
    def make_cfg(self, tmp_path: Path) -> object:
        return Config(deep_merge({}, DEFAULTS), tmp_path)

    def patch_checks(self, monkeypatch: pytest.MonkeyPatch, nvenc: utils.CheckResult) -> list[str]:
        called: list[str] = []

        def fake_ffmpeg() -> utils.CheckResult:
            called.append("ffmpeg")
            return utils.CheckResult("FFmpeg", "ok", "ok")

        def fake_ollama(url: str, model: str) -> utils.CheckResult:
            called.append("ollama")
            return utils.CheckResult("Ollama", "ok", "ok")

        def fake_cuda() -> utils.CheckResult:
            called.append("cuda")
            return utils.CheckResult("CUDA", "ok", "ok")

        def fake_nvenc() -> utils.CheckResult:
            called.append("nvenc")
            return nvenc

        monkeypatch.setattr(utils, "check_ffmpeg", fake_ffmpeg)
        monkeypatch.setattr(utils, "check_ollama", fake_ollama)
        monkeypatch.setattr(utils, "check_cuda", fake_cuda)
        monkeypatch.setattr(utils, "check_nvenc", fake_nvenc)
        return called

    def test_nvenc_check_is_opt_in(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        called = self.patch_checks(monkeypatch, utils.CheckResult("NVENC", "ok", "ok"))
        cfg = self.make_cfg(tmp_path)
        assert utils.run_preflight(cfg, print_table=False) is True
        assert "nvenc" not in called
        called.clear()
        assert utils.run_preflight(cfg, need_nvenc=True, print_table=False) is True
        assert called == ["ffmpeg", "ollama", "cuda", "nvenc"]

    def test_nvenc_warning_does_not_fail_preflight(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.patch_checks(monkeypatch, utils.CheckResult("NVENC", "warn", "no nvenc"))
        cfg = self.make_cfg(tmp_path)
        assert utils.run_preflight(cfg, need_nvenc=True, print_table=False) is True

    def test_nvenc_failure_would_fail_preflight(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.patch_checks(monkeypatch, utils.CheckResult("NVENC", "fail", "boom"))
        cfg = self.make_cfg(tmp_path)
        assert utils.run_preflight(cfg, need_nvenc=True, print_table=False) is False
