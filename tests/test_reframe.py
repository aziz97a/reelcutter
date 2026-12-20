"""Unit tests for reelcutter.reframe (settings, geometry, motion path, frame piping, cache)."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from reelcutter import reframe as reframe_stage
from reelcutter.config import DEFAULTS, Config, deep_merge
from reelcutter.reframe import (
    MODEL_FILENAME,
    MODEL_SIZE,
    MODEL_SHA256,
    MODEL_URL,
    MODES,
    REFRAMED_DIR,
    REFRAMES_FILE,
    CropGeometry,
    DetectionSample,
    Face,
    FaceDetector,
    MotionPath,
    ReframeResult,
    blur_bg_frame,
    build_motion_path,
    build_reframe_args,
    choose_face,
    clamp_center,
    crop_geometry,
    crop_rect,
    crop_scale_frame,
    default_model_path,
    encode_reframed,
    ensure_model,
    faces_from_rows,
    fps_text,
    load_cuts,
    load_detector,
    reframe,
    reframe_settings,
    reframed_dir,
    reframed_filename,
    reframed_relpath,
    reframes_path,
    scan_faces,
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


def geometry_landscape() -> CropGeometry:
    """1920x1080 source -> 1080x1920 output (crop 608x1080, horizontal axis)."""
    return crop_geometry(1920, 1080, 1080, 1920)


def base_settings(**overrides: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "mode": "auto",
        "face_detect_every": 5,
        "smoothing_alpha": 0.15,
        "no_face_grace_seconds": 1.5,
        "width": 1080,
        "height": 1920,
        "score_threshold": 0.6,
        "detect_max_width": 960,
        "model_path": None,
        "preset": "veryfast",
        "crf": 16,
    }
    settings.update(overrides)
    return settings


def make_cut_clip(index: int = 1, title: str = "Hello World", **extra: Any) -> dict[str, Any]:
    clip: dict[str, Any] = {
        "index": index,
        "candidate_id": f"c{index:03d}",
        "rank_index": index,
        "title": title,
        "path": f"clips/clip_{index:03d}.mp4",
        "start": 10.0,
        "end": 40.0,
        "duration": 30.0,
        "cut_start": 9.8,
        "cut_end": 40.2,
        "cut_duration": 10.0,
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
    work = tmp_path / "work" / video_id
    (work / "clips").mkdir(parents=True, exist_ok=True)
    clips = clips if clips is not None else [make_cut_clip()]
    for clip in clips:
        path = work / str(clip["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if create_files and not path.exists():
            path.write_bytes(f"cut data {clip['index']}".encode("utf-8"))
    payload = {"video_id": video_id, "title": title, "clips": clips}
    (work / "cuts.json").write_text(json.dumps(payload), encoding="utf-8")
    return work


class FakeEncode:
    """Stand-in for encode_reframed: records calls, writes a fake mp4, computes stats from the path."""

    def __init__(self, *, fail_on: int | None = None, write_output: bool = True, frames: int | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_on = fail_on
        self.write_output = write_output
        self.frames = frames
        self._n = 0

    def __call__(
        self,
        src_path: Path,
        out_path: Path,
        *,
        path: MotionPath,
        settings: dict[str, Any],
        fps: float,
        duration: float | None = None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "src": Path(src_path),
                "out": Path(out_path),
                "path": path,
                "settings": dict(settings),
                "fps": fps,
                "duration": duration,
            }
        )
        self._n += 1
        if self.fail_on is not None and self._n == self.fail_on:
            if self.write_output:
                Path(out_path).write_bytes(b"partial reframe")
            raise StageError("reframe", "simulated encode failure")
        if self.write_output:
            Path(out_path).write_bytes(f"reframed {Path(src_path).name} #{self._n}".encode("utf-8"))
        frames_total = self.frames if self.frames is not None else int(round((duration or 10.0) * fps))
        crop = blur = 0
        for frame_index in range(frames_total):
            kind, _, _ = path.state_at(frame_index)
            if kind == "blur":
                blur += 1
            else:
                crop += 1
        return {"frames": frames_total, "crop_frames": crop, "blur_frames": blur, "segments": []}


class FakeDetector:
    """Stand-in for FaceDetector with a stable fingerprint."""

    def __init__(self, sha: str = "a" * 64) -> None:
        self.fingerprint = {"available": True, "model_sha256": sha}


def make_probe(
    *,
    src_dims: tuple[int, int] = (1920, 1080),
    out_dims: tuple[int, int] = (1080, 1920),
    duration: float = 10.0,
    fps: float | None = 30.0,
    has_video: bool = True,
) -> Any:
    def _probe(path: Path, *, stage: str = "probe") -> dict[str, Any]:
        p = Path(path)
        is_output = "reframed" in [part.lower() for part in p.parts]
        width, height = out_dims if is_output else src_dims
        return {
            "duration": duration,
            "width": width,
            "height": height,
            "fps": fps,
            "has_video": has_video,
            "has_audio": True,
            "video_codec": "h264",
            "audio_codec": "aac",
            "size_bytes": p.stat().st_size if p.exists() else 0,
        }

    return _probe


def _no_scan(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("scan_faces must not be called when no detector is available")


def patch_stage(
    monkeypatch: pytest.MonkeyPatch,
    *,
    detector: Any = None,
    encode: FakeEncode | None = None,
    probe: Any = None,
    scan: Any = None,
) -> tuple[FakeEncode, dict[str, int]]:
    """Patch load_detector / encode_reframed / ffprobe_info / scan_faces for stage tests."""
    encode = encode or FakeEncode()
    probe = probe or make_probe()
    calls = {"load_detector": 0, "scan_faces": 0}

    def fake_load(cfg: Config, settings: dict[str, Any], logger: Any = None) -> Any:
        calls["load_detector"] += 1
        if settings["mode"] in ("center_crop", "blur_bg"):
            return None
        return detector

    def fake_scan(clip_path: Path, det: Any, *, every: int = 5) -> list[DetectionSample]:
        calls["scan_faces"] += 1
        if scan is not None:
            return scan(clip_path, det, every=every)
        return []

    monkeypatch.setattr(reframe_stage, "load_detector", fake_load)
    monkeypatch.setattr(reframe_stage, "encode_reframed", encode)
    monkeypatch.setattr(reframe_stage, "ffprobe_info", probe)
    monkeypatch.setattr(reframe_stage, "scan_faces", fake_scan if scan is not None else _no_scan)
    return encode, calls


class FakeCapture:
    """Stand-in for cv2.VideoCapture."""

    def __init__(self, frames: list[np.ndarray], *, opened: bool = True) -> None:
        self._frames = list(frames)
        self._index = 0
        self.opened = opened
        self.released = False
        self.reads = 0
        self.grabs = 0

    def isOpened(self) -> bool:
        return self.opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        self.reads += 1
        if self._index >= len(self._frames):
            return False, None
        frame = self._frames[self._index]
        self._index += 1
        return True, frame

    def grab(self) -> bool:
        self.grabs += 1
        if self._index >= len(self._frames):
            return False
        self._index += 1
        return True

    def release(self) -> None:
        self.released = True


class FakeStdin:
    def __init__(self, *, fail_write_after: int | None = None) -> None:
        self.writes: list[bytes] = []
        self.fail_write_after = fail_write_after
        self.closed = False

    def write(self, data: bytes) -> int:
        if self.fail_write_after is not None and len(self.writes) >= self.fail_write_after:
            raise BrokenPipeError("pipe closed")
        self.writes.append(data)
        return len(data)

    def close(self) -> None:
        self.closed = True


class FakeProc:
    def __init__(self, *, returncode: int = 0, stderr: bytes = b"", fail_write_after: int | None = None) -> None:
        self.stdin = FakeStdin(fail_write_after=fail_write_after)
        self.stdout = None
        self.stderr = io.BytesIO(stderr)
        self.returncode = returncode
        self.killed = False
        self.waited = False
        self.cmd: list[str] = []
        self.kwargs: dict[str, Any] = {}

    def wait(self, timeout: float | None = None) -> int:
        self.waited = True
        return self.returncode

    def kill(self) -> None:
        self.killed = True


def fake_popen_factory(
    *, returncode: int = 0, stderr: bytes = b"", fail_write_after: int | None = None, write_output: bool = True
) -> tuple[Any, list[FakeProc]]:
    procs: list[FakeProc] = []

    def factory(cmd: list[str], **kwargs: Any) -> FakeProc:
        proc = FakeProc(returncode=returncode, stderr=stderr, fail_write_after=fail_write_after)
        proc.cmd = [str(c) for c in cmd]
        proc.kwargs = kwargs
        if write_output and returncode == 0:
            out_path = Path(proc.cmd[-1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"encoded reframed video")
        procs.append(proc)
        return proc

    return factory, procs


def flag_value(args: list[str], flag: str, occurrence: int = 0) -> str:
    positions = [i for i, value in enumerate(args) if value == flag]
    return args[positions[occurrence] + 1]


# --------------------------------------------------------------------------- #
# Settings & constants
# --------------------------------------------------------------------------- #
class TestReframeSettings:
    def test_defaults(self, tmp_path: Path) -> None:
        assert reframe_settings(make_cfg(tmp_path)) == base_settings()

    def test_constants(self) -> None:
        assert MODES == ("auto", "face_crop", "center_crop", "blur_bg")
        assert REFRAMES_FILE == "reframes.json"
        assert REFRAMED_DIR == "reframed"
        assert MODEL_FILENAME == "face_detection_yunet_2026may.onnx"
        assert MODEL_FILENAME in MODEL_URL
        assert MODEL_SIZE == 229738
        assert len(MODEL_SHA256) == 64
        assert reframed_filename(3) == "clip_003.mp4"
        assert reframed_relpath(3) == "reframed/clip_003.mp4"
        assert reframed_dir(Path("work") / "v") == Path("work") / "v" / "reframed"
        assert reframes_path(Path("work") / "v") == Path("work") / "v" / "reframes.json"

    def test_overrides_and_normalisation(self, tmp_path: Path) -> None:
        cfg = make_cfg(
            tmp_path,
            **{
                "reframe.mode": "  FACE_CROP ",
                "reframe.face_detect_every": 3,
                "reframe.smoothing_alpha": 0.4,
                "reframe.no_face_grace_seconds": 2.5,
                "reframe.width": 720,
                "reframe.height": 1280,
                "reframe.score_threshold": 0.7,
                "reframe.detect_max_width": 640,
                "reframe.model_path": " models/custom.onnx ",
                "reframe.preset": "fast",
                "reframe.crf": 18,
            },
        )
        assert reframe_settings(cfg) == base_settings(
            mode="face_crop",
            face_detect_every=3,
            smoothing_alpha=0.4,
            no_face_grace_seconds=2.5,
            width=720,
            height=1280,
            score_threshold=0.7,
            detect_max_width=640,
            model_path="models/custom.onnx",
            preset="fast",
            crf=18,
        )

    def test_empty_model_path_becomes_none(self, tmp_path: Path) -> None:
        assert reframe_settings(make_cfg(tmp_path, **{"reframe.model_path": ""}))["model_path"] is None
        assert reframe_settings(make_cfg(tmp_path, **{"reframe.model_path": "   "}))["model_path"] is None
        assert reframe_settings(make_cfg(tmp_path, **{"reframe.model_path": None}))["model_path"] is None

    def test_numeric_strings_are_accepted(self, tmp_path: Path) -> None:
        settings = reframe_settings(
            make_cfg(tmp_path, **{"reframe.face_detect_every": "4", "reframe.crf": "20.0", "reframe.width": "1280"})
        )
        assert settings["face_detect_every"] == 4
        assert settings["crf"] == 20
        assert settings["width"] == 1280

    @pytest.mark.parametrize(
        "overrides",
        [
            {"reframe.mode": "kenburns"},
            {"reframe.mode": ""},
            {"reframe.width": 1081},
            {"reframe.height": 1919},
            {"reframe.width": 8},
            {"reframe.height": 8000},
            {"reframe.width": 1080.5},
            {"reframe.height": "tall"},
            {"reframe.width": 1000.5},
            {"reframe.face_detect_every": 0},
            {"reframe.face_detect_every": 601},
            {"reframe.face_detect_every": 2.5},
            {"reframe.smoothing_alpha": 1.5},
            {"reframe.smoothing_alpha": -0.1},
            {"reframe.smoothing_alpha": "nan"},
            {"reframe.no_face_grace_seconds": -1},
            {"reframe.no_face_grace_seconds": 3601},
            {"reframe.score_threshold": 0.0},
            {"reframe.score_threshold": 1.1},
            {"reframe.detect_max_width": 32},
            {"reframe.detect_max_width": 8000},
            {"reframe.crf": 52},
            {"reframe.crf": -1},
            {"reframe.preset": "   "},
        ],
    )
    def test_invalid_settings_raise_config_error(self, tmp_path: Path, overrides: dict[str, Any]) -> None:
        cfg = make_cfg(tmp_path, **overrides)
        with pytest.raises(StageError) as excinfo:
            reframe_settings(cfg)
        assert excinfo.value.stage == "config"

    def test_odd_dimensions_hint_mentions_even(self, tmp_path: Path) -> None:
        with pytest.raises(StageError) as excinfo:
            reframe_settings(make_cfg(tmp_path, **{"reframe.width": 1081}))
        assert "even" in (excinfo.value.hint or "")


# --------------------------------------------------------------------------- #
# Faces
# --------------------------------------------------------------------------- #
class TestFaces:
    def test_faces_from_rows_scales_and_filters(self) -> None:
        marker = [0.0] * 10  # five landmarks (x, y)
        rows = np.array(
            [
                [100.0, 50.0, 60.0, 80.0, *marker, 0.9],
                [-10.0, -10.0, 40.0, 40.0, *marker, 0.8],
            ],
            dtype=np.float32,
        )
        faces = faces_from_rows(rows, 2.0)
        assert len(faces) == 2
        first = faces[0]
        assert isinstance(first, Face)
        assert (first.x, first.y, first.w, first.h) == pytest.approx((200.0, 100.0, 120.0, 160.0))
        assert first.score == pytest.approx(0.9)
        assert (first.cx, first.cy, first.area) == pytest.approx((260.0, 180.0, 19200.0))

    def test_faces_from_rows_handles_none_and_bad_rows(self) -> None:
        assert faces_from_rows(None) == []
        assert faces_from_rows(np.zeros((0, 15), dtype=np.float32)) == []
        bad = [[1, 2, 0, 3, 0.9], [1, 2, 4, 4], ["x", 0, 1, 1, 0.5]]
        assert faces_from_rows(bad) == []

    def test_choose_face_prefers_larger_face(self) -> None:
        small = Face(800, 400, 100, 100, 0.9)
        large = Face(50, 50, 200, 200, 0.7)
        assert choose_face([small, large], 1920, 1080) is large

    def test_choose_face_prefers_central_face_for_similar_sizes(self) -> None:
        central = Face(900, 500, 100, 100, 0.8)  # center (950, 550), near frame center (960, 540)
        corner = Face(20, 20, 105, 105, 0.8)  # slightly bigger but far from the center
        assert choose_face([corner, central], 1920, 1080) is central

    def test_choose_face_empty(self) -> None:
        assert choose_face([], 1920, 1080) is None

    def test_choice_is_strictly_larger_when_far_apart(self) -> None:
        small = Face(900, 500, 100, 100)
        big = Face(10, 10, 400, 400)
        assert choose_face([small, big], 1920, 1080) is big


# --------------------------------------------------------------------------- #
# Crop geometry
# --------------------------------------------------------------------------- #
class TestCropGeometry:
    def test_landscape_frame_crops_horizontally(self) -> None:
        g = crop_geometry(1920, 1080, 1080, 1920)
        assert g == CropGeometry(1920, 1080, 1080, 1920, 608, 1080, "x")

    def test_matching_aspect_uses_full_frame(self) -> None:
        g = crop_geometry(1080, 1920, 1080, 1920)
        assert (g.crop_w, g.crop_h, g.axis) == (1080, 1920, None)

    def test_near_aspect_is_treated_as_matching(self) -> None:
        g = crop_geometry(607, 1080, 1080, 1920)
        assert (g.crop_w, g.crop_h, g.axis) == (607, 1080, None)

    def test_square_frame_crops_the_sides(self) -> None:
        g = crop_geometry(1080, 1080, 1080, 1920)
        assert (g.crop_w, g.crop_h, g.axis) == (608, 1080, "x")

    def test_tall_frame_is_limited_by_the_frame_height(self) -> None:
        g = crop_geometry(1080, 2400, 1080, 1920)
        assert (g.crop_w, g.crop_h, g.axis) == (1080, 1920, "y")

    def test_non_standard_frame_size(self) -> None:
        g = crop_geometry(1000, 1000, 1080, 1920)
        assert (g.crop_w, g.crop_h, g.axis) == (562, 1000, "x")
        g2 = crop_geometry(3840, 2160, 1080, 1920)
        assert (g2.crop_w, g2.crop_h, g2.axis) == (1216, 2160, "x")

    def test_invalid_frame_size_raises(self) -> None:
        with pytest.raises(StageError) as excinfo:
            crop_geometry(0, 1080, 1080, 1920)
        assert excinfo.value.stage == "reframe"

    def test_clamp_center_landscape(self) -> None:
        g = geometry_landscape()
        assert clamp_center(0, 0, g) == (304.0, 540.0)
        assert clamp_center(5000, 9999, g) == (1616.0, 540.0)
        assert clamp_center(960, 400, g) == (960.0, 540.0)
        assert clamp_center(700, 123, g) == (700.0, 540.0)

    def test_clamp_center_portrait(self) -> None:
        g = crop_geometry(1080, 2400, 1080, 1920)
        assert clamp_center(10, 10, g) == (540.0, 960.0)
        assert clamp_center(2000, 2390, g) == (540.0, 1440.0)
        assert clamp_center(123, 1200, g) == (540.0, 1200.0)

    def test_crop_rect(self) -> None:
        g = geometry_landscape()
        assert crop_rect(960, 540, g) == (656, 0, 1264, 1080)
        assert crop_rect(0, 0, g) == (0, 0, 608, 1080)
        assert crop_rect(9999, 9999, g) == (1312, 0, 1920, 1080)

    def test_crop_rect_never_leaves_frame(self) -> None:
        for frame_w, frame_h in [(1920, 1080), (1080, 1080), (1080, 2400), (777, 1000)]:
            g = crop_geometry(frame_w, frame_h, 1080, 1920)
            for cx, cy in [(0, 0), (frame_w, frame_h), (-50, 5000), (frame_w / 2, frame_h / 2)]:
                x0, y0, x1, y1 = crop_rect(cx, cy, g)
                assert 0 <= x0 < x1 <= frame_w
                assert 0 <= y0 < y1 <= frame_h
                assert (x1 - x0, y1 - y0) == (g.crop_w, g.crop_h)


# --------------------------------------------------------------------------- #
# Motion path
# --------------------------------------------------------------------------- #
class TestMotionPath:
    def geo(self) -> CropGeometry:
        return geometry_landscape()

    def test_empty_keys_fall_back_to_center_blur(self) -> None:
        g = self.geo()
        path = MotionPath(g, ())
        assert path.state_at(0) == ("blur", 960.0, 540.0)
        assert path.state_at(999) == ("blur", 960.0, 540.0)

    def test_exact_keys_and_interpolation(self) -> None:
        path = MotionPath(self.geo(), ((0, "crop", 100.0, 200.0), (10, "crop", 200.0, 300.0), (20, "blur", 300.0, 400.0)))
        assert path.state_at(-5) == ("crop", 100.0, 200.0)
        assert path.state_at(0) == ("crop", 100.0, 200.0)
        assert path.state_at(5) == ("crop", 150.0, 250.0)
        assert path.state_at(10) == ("crop", 200.0, 300.0)
        assert path.state_at(15) == ("blur", 250.0, 350.0)
        assert path.state_at(20) == ("blur", 300.0, 400.0)
        assert path.state_at(999) == ("blur", 300.0, 400.0)

    def test_kind_comes_from_the_next_key_in_between(self) -> None:
        path = MotionPath(
            self.geo(),
            ((0, "blur", 0.0, 0.0), (10, "crop", 10.0, 0.0), (20, "blur", 20.0, 0.0), (30, "crop", 30.0, 0.0)),
        )
        assert path.state_at(0)[0] == "blur"
        assert path.state_at(1)[0] == "crop"
        assert path.state_at(10)[0] == "crop"
        assert path.state_at(11)[0] == "blur"
        assert path.state_at(19)[0] == "blur"
        assert path.state_at(20)[0] == "blur"
        assert path.state_at(21)[0] == "crop"
        assert path.state_at(30)[0] == "crop"

    def test_binary_search_middle_key(self) -> None:
        keys = tuple((i * 10, "crop", float(i), 0.0) for i in range(6))
        path = MotionPath(self.geo(), keys)
        assert path.state_at(30) == ("crop", 3.0, 0.0)
        assert path.state_at(35) == ("crop", 3.5, 0.0)
        assert path.state_at(45) == ("crop", 4.5, 0.0)


class TestBuildMotionPath:
    def geo(self) -> CropGeometry:
        return geometry_landscape()

    def build(self, samples: list[DetectionSample], *, mode: str = "auto", alpha: float = 0.5, grace: float = 1.5, fps: float = 30.0) -> MotionPath:
        return build_motion_path(samples, geometry=self.geo(), mode=mode, alpha=alpha, grace_seconds=grace, fps=fps)

    def test_blur_bg_mode_single_blur_key(self) -> None:
        path = self.build([DetectionSample(0, Face(700, 400, 100, 100))], mode="blur_bg")
        assert path.keys == ((0, "blur", 960.0, 540.0),)

    def test_center_crop_mode_single_crop_key(self) -> None:
        path = self.build([DetectionSample(0, Face(700, 400, 100, 100))], mode="center_crop")
        assert path.keys == ((0, "crop", 960.0, 540.0),)

    def test_auto_without_samples_falls_back_to_blur_from_start(self) -> None:
        assert self.build([]).keys == ((0, "blur", 960.0, 540.0),)

    def test_face_crop_without_samples_uses_center_crop(self) -> None:
        assert self.build([], mode="face_crop").keys == ((0, "crop", 960.0, 540.0),)

    def test_invalid_mode_raises(self) -> None:
        with pytest.raises(StageError) as excinfo:
            self.build([], mode="kenburns")
        assert excinfo.value.stage == "config"

    def test_auto_tracks_face_then_grace_then_blur_then_returns(self) -> None:
        samples = [
            DetectionSample(0, Face(700, 350, 100, 100)),  # center (750, 400) -> clamped (750, 540)
            DetectionSample(15, None),  # t=0.5: within grace -> crop
            DetectionSample(60, None),  # t=2.0: grace expired -> blur
            DetectionSample(75, None),  # t=2.5: still blur
            DetectionSample(90, Face(1300, 420, 200, 100)),  # center (1400, 470) -> clamped (1400, 540)
            DetectionSample(105, None),  # t=3.5: within grace -> crop
        ]
        path = self.build(samples)
        assert [k[0] for k in path.keys] == [0, 15, 60, 75, 90, 105]
        assert [k[1] for k in path.keys] == ["crop", "crop", "blur", "blur", "crop", "crop"]
        assert path.keys[0][2:] == (750.0, 540.0)
        assert path.keys[1][2:] == (750.0, 540.0)
        assert path.keys[2][2:] == (750.0, 540.0)
        assert path.keys[3][2:] == (750.0, 540.0)
        # EMA: 750 + 0.5 * (1400 - 750) = 1075
        assert path.keys[4][2:] == (1075.0, 540.0)
        assert path.keys[5][2:] == (1075.0, 540.0)
        # Between the last blur key and the returning face the next key's kind wins early.
        state = path.state_at(80)
        assert state[0] == "crop"
        assert state[1] == pytest.approx(750.0 + (1075.0 - 750.0) * (80 - 75) / 15.0)
        assert state[2] == pytest.approx(540.0)

    def test_auto_blur_before_first_face(self) -> None:
        path = self.build([DetectionSample(0, None), DetectionSample(30, Face(700, 350, 100, 100))])
        assert path.keys[0] == (0, "blur", 960.0, 540.0)
        assert path.keys[1] == (30, "crop", 750.0, 540.0)

    def test_auto_grace_boundary_is_inclusive(self) -> None:
        samples = [DetectionSample(0, Face(700, 350, 100, 100)), DetectionSample(15, None), DetectionSample(16, None)]
        path = self.build(samples, grace=1.5, fps=10.0)
        assert [k[1] for k in path.keys] == ["crop", "crop", "blur"]

    def test_auto_zero_grace_switches_immediately(self) -> None:
        samples = [DetectionSample(0, Face(700, 350, 100, 100)), DetectionSample(1, None)]
        path = self.build(samples, grace=0.0)
        assert [k[1] for k in path.keys] == ["crop", "blur"]

    def test_face_crop_never_switches_to_blur(self) -> None:
        samples = [
            DetectionSample(0, None),
            DetectionSample(10, Face(700, 350, 100, 100)),
            DetectionSample(1000, None),
        ]
        path = self.build(samples, mode="face_crop")
        assert [k[1] for k in path.keys] == ["crop", "crop", "crop"]
        assert path.keys[0][2:] == (960.0, 540.0)
        assert path.keys[1][2:] == (750.0, 540.0)
        assert path.keys[2][2:] == (750.0, 540.0)

    def test_alpha_one_follows_face_directly(self) -> None:
        samples = [
            DetectionSample(0, Face(650, 350, 100, 100)),  # center (700, 400) -> (700, 540)
            DetectionSample(5, Face(1150, 350, 100, 100)),  # center (1200, 400) -> (1200, 540)
        ]
        path = self.build(samples, mode="face_crop", alpha=1.0)
        assert path.keys[0][2:] == (700.0, 540.0)
        assert path.keys[1][2:] == (1200.0, 540.0)

    def test_alpha_zero_keeps_first_smoothed_center(self) -> None:
        samples = [
            DetectionSample(0, Face(650, 350, 100, 100)),
            DetectionSample(5, Face(1150, 350, 100, 100)),
        ]
        path = self.build(samples, mode="face_crop", alpha=0.0)
        assert path.keys[0][2:] == (700.0, 540.0)
        assert path.keys[1][2:] == (700.0, 540.0)

    def test_face_centers_are_clamped(self) -> None:
        samples = [
            DetectionSample(0, Face(0, 0, 20, 20)),  # center (10, 10) -> clamped (304, 540)
            DetectionSample(5, Face(1900, 1060, 20, 20)),  # center (1910, 1070) -> clamped (1616, 540)
        ]
        path = self.build(samples, mode="face_crop", alpha=1.0)
        assert path.keys[0][2:] == (304.0, 540.0)
        assert path.keys[1][2:] == (1616.0, 540.0)

    def test_unsorted_and_negative_samples(self) -> None:
        samples = [
            DetectionSample(10, Face(650, 350, 100, 100)),
            DetectionSample(-3, Face(650, 350, 100, 100)),
            DetectionSample(0, Face(650, 350, 100, 100)),
        ]
        path = self.build(samples, mode="face_crop", alpha=1.0)
        assert [k[0] for k in path.keys] == [0, 10]

    def test_portrait_geometry_tracks_vertical_position(self) -> None:
        geo = crop_geometry(1080, 2400, 1080, 1920)  # crop 1080x1920, cy in [960, 1440], cx fixed 540
        path = build_motion_path(
            [DetectionSample(0, Face(440, 200, 200, 200))],  # center (540, 300) -> clamped (540, 960)
            geometry=geo,
            mode="face_crop",
            alpha=1.0,
            grace_seconds=1.5,
            fps=30.0,
        )
        assert path.keys == ((0, "crop", 540.0, 960.0),)


# --------------------------------------------------------------------------- #
# Frame compositing
# --------------------------------------------------------------------------- #
class TestFrameCompositing:
    def test_crop_scale_frame_uses_the_crop_around_center(self) -> None:
        geo = geometry_landscape()
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:, :960] = (0, 0, 255)  # left half red (BGR)
        frame[:, 960:] = (255, 0, 0)  # right half blue
        left = crop_scale_frame(frame, geo, 500, 540)
        right = crop_scale_frame(frame, geo, 1500, 540)
        assert left.shape == (1920, 1080, 3) and left.dtype == np.uint8
        assert right.shape == (1920, 1080, 3) and right.dtype == np.uint8
        assert left[..., 2].mean() > 250 and left[..., 0].mean() == 0
        assert right[..., 0].mean() > 250 and right[..., 2].mean() == 0

    def test_crop_scale_frame_moves_with_center(self) -> None:
        geo = geometry_landscape()
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:, 600:700] = 255  # bright vertical stripe
        centered = crop_scale_frame(frame, geo, 650, 540)
        far = crop_scale_frame(frame, geo, 1500, 540)
        assert centered.mean() > far.mean()
        assert far.mean() == 0

    def test_full_frame_geometry_scales_the_whole_frame(self) -> None:
        geo = crop_geometry(360, 640, 360, 640)
        frame = np.zeros((640, 360, 3), dtype=np.uint8)
        frame[:320] = (10, 20, 30)
        frame[320:] = (40, 50, 60)
        out = crop_scale_frame(frame, geo, 180, 320)
        assert out.shape == (640, 360, 3)
        assert out[10, 10].tolist() == [10, 20, 30]
        assert out[630, 350].tolist() == [40, 50, 60]

    def test_blur_bg_frame_uniform_color_has_no_borders(self) -> None:
        frame = np.full((1080, 1920, 3), (77, 88, 99), dtype=np.uint8)
        out = blur_bg_frame(frame, 1080, 1920)
        assert out.shape == (1920, 1080, 3) and out.dtype == np.uint8
        assert np.allclose(out, (77, 88, 99), atol=1)

    def test_blur_bg_frame_foreground_is_sharp_scaled_copy(self) -> None:
        rng = np.random.default_rng(1234)
        frame = rng.integers(0, 255, size=(1080, 1920, 3), dtype=np.uint8)
        out = blur_bg_frame(frame, 1080, 1920)
        expected_fg = cv2.resize(frame, (1080, 608), interpolation=cv2.INTER_AREA)
        assert out.shape == (1920, 1080, 3)
        assert np.array_equal(out[656:656 + 608], expected_fg)

    def test_blur_bg_frame_background_is_smooth(self) -> None:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        gradient = np.linspace(0, 255, 1920, dtype=np.float32)
        frame[:] = gradient.astype(np.uint8)[None, :, None]
        out = blur_bg_frame(frame, 1080, 1920)
        top_strip = out[:600, :, 0].astype(np.int16)
        assert np.abs(np.diff(top_strip, axis=1)).max() <= 2
        # The blurred background is a centre crop scaled to cover, so the edge is not black.
        assert out[0, 0, 0] > 10
        assert out[0, 540, 0] > out[0, 100, 0]

    def test_blur_bg_frame_portrait_frame_fills_output(self) -> None:
        frame = np.zeros((1920, 1080, 3), dtype=np.uint8)
        frame[:960] = (5, 6, 7)
        frame[960:] = (8, 9, 10)
        out = blur_bg_frame(frame, 1080, 1920)
        assert out.shape == (1920, 1080, 3)
        assert out[10, 10].tolist() == [5, 6, 7]
        assert out[1910, 1070].tolist() == [8, 9, 10]

    def test_blur_bg_frame_small_output(self) -> None:
        frame = np.zeros((36, 64, 3), dtype=np.uint8)
        frame[:, :32] = 255
        out = blur_bg_frame(frame, 18, 32)
        assert out.shape == (32, 18, 3) and out.dtype == np.uint8


# --------------------------------------------------------------------------- #
# FFmpeg arguments
# --------------------------------------------------------------------------- #
class TestReframeArgs:
    def test_fps_text(self) -> None:
        assert fps_text(30.0) == "30"
        assert fps_text(25) == "25"
        assert fps_text(23.976023976) == "24000/1001"
        assert fps_text(29.97002997) == "30000/1001"

    @pytest.mark.parametrize("value", [0, -5, float("nan"), float("inf"), "abc", None])
    def test_fps_text_invalid(self, value: Any) -> None:
        with pytest.raises(StageError) as excinfo:
            fps_text(value)
        assert excinfo.value.stage == "reframe"

    def test_build_reframe_args(self, tmp_path: Path) -> None:
        src = tmp_path / "clips" / "clip_001.mp4"
        out = tmp_path / "reframed" / "clip_001.part.mp4"
        args = build_reframe_args(src, out, settings=base_settings(preset="fast", crf=18), fps=30.0)
        assert args[:8] == ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1080x1920", "-framerate", "30"]
        first_i = args.index("-i")
        assert args[first_i : first_i + 2] == ["-i", "pipe:0"]
        second_i = [i for i, value in enumerate(args) if value == "-i"][1]
        assert args[second_i + 1] == str(src)
        assert flag_value(args, "-map", 0) == "0:v:0"
        assert flag_value(args, "-map", 1) == "1:a:0?"
        assert flag_value(args, "-c:v") == "libx264"
        assert flag_value(args, "-preset") == "fast"
        assert flag_value(args, "-crf") == "18"
        assert flag_value(args, "-pix_fmt", 1) == "yuv420p"
        assert flag_value(args, "-c:a") == "copy"
        assert "-t" not in args
        assert flag_value(args, "-movflags") == "+faststart"
        assert "-sn" in args and "-dn" in args
        assert args[-1] == str(out)
        assert args.count("-i") == 2

    def test_build_reframe_args_with_duration_and_rational_fps(self, tmp_path: Path) -> None:
        args = build_reframe_args(
            tmp_path / "in.mp4", tmp_path / "out.mp4", settings=base_settings(), fps=23.976023976, duration=12.3456
        )
        assert flag_value(args, "-framerate") == "24000/1001"
        assert flag_value(args, "-t") == "12.346"
        assert args.index("-t") < args.index("-movflags")
        assert args[-1] == str(tmp_path / "out.mp4")

    def test_zero_duration_omits_t(self, tmp_path: Path) -> None:
        args = build_reframe_args(tmp_path / "in.mp4", tmp_path / "out.mp4", settings=base_settings(), fps=30.0, duration=0.0)
        assert "-t" not in args


# --------------------------------------------------------------------------- #
# encode_reframed (OpenCV in -> FFmpeg stdin pipe)
# --------------------------------------------------------------------------- #
class TestEncodeReframed:
    def setup_pipe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frames: list[np.ndarray], **popen_kwargs: Any
    ) -> tuple[FakeCapture, Any, list[FakeProc]]:
        cap = FakeCapture(frames)
        factory, procs = fake_popen_factory(**popen_kwargs)
        monkeypatch.setattr(reframe_stage.subprocess, "Popen", factory)
        monkeypatch.setattr(reframe_stage.cv2, "VideoCapture", lambda path: cap)
        return cap, factory, procs

    def motion(self) -> tuple[CropGeometry, MotionPath]:
        geo = crop_geometry(64, 36, 18, 32)
        path = MotionPath(geo, ((0, "crop", 32.0, 18.0), (1, "blur", 32.0, 18.0), (3, "crop", 32.0, 18.0)))
        return geo, path

    def frames(self, count: int = 4) -> list[np.ndarray]:
        frames = []
        for i in range(count):
            frame = np.zeros((36, 64, 3), dtype=np.uint8)
            frame[:, :] = (10 + i * 20, 20 + i * 10, 30 + i * 5)
            frames.append(frame)
        return frames

    def settings(self) -> dict[str, Any]:
        return base_settings(width=18, height=32)

    def test_pipes_every_frame_and_reports_stats(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        frames = self.frames()
        geo, motion = self.motion()
        cap, _, procs = self.setup_pipe(tmp_path, monkeypatch, frames)
        src = tmp_path / "clips" / "clip_001.mp4"
        out = tmp_path / "reframed" / "clip_001.part.mp4"

        stats = encode_reframed(src, out, path=motion, settings=self.settings(), fps=2.0, duration=2.0)

        assert stats == {
            "frames": 4,
            "crop_frames": 3,
            "blur_frames": 1,
            "segments": [
                {"start": 0.0, "end": 0.5, "kind": "crop"},
                {"start": 0.5, "end": 1.0, "kind": "blur"},
                {"start": 1.0, "end": 2.0, "kind": "crop"},
            ],
        }
        assert len(procs) == 1
        proc = procs[0]
        assert proc.kwargs.get("stdin") is subprocess.PIPE
        assert proc.kwargs.get("stdout") is subprocess.DEVNULL
        assert proc.kwargs.get("stderr") is subprocess.PIPE
        assert "pipe:0" in proc.cmd and str(src) in proc.cmd
        assert proc.cmd[-1] == str(out)
        assert flag_value(proc.cmd, "-t") == "2.000"
        assert len(proc.stdin.writes) == 4
        assert proc.stdin.writes[0] == crop_scale_frame(frames[0], geo, 32.0, 18.0).tobytes()
        assert proc.stdin.writes[1] == blur_bg_frame(frames[1], 18, 32).tobytes()
        assert proc.stdin.writes[2] == crop_scale_frame(frames[2], geo, 32.0, 18.0).tobytes()
        assert proc.stdin.writes[3] == crop_scale_frame(frames[3], geo, 32.0, 18.0).tobytes()
        assert all(len(chunk) == 18 * 32 * 3 for chunk in proc.stdin.writes)
        assert proc.stdin.closed and proc.waited and not proc.killed
        assert cap.released

    def test_capture_open_failure_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(reframe_stage.subprocess, "Popen", lambda *a, **k: pytest.fail("Popen must not be called"))
        cap = FakeCapture([], opened=False)
        monkeypatch.setattr(reframe_stage.cv2, "VideoCapture", lambda path: cap)
        _, motion = self.motion()
        with pytest.raises(StageError) as excinfo:
            encode_reframed(tmp_path / "in.mp4", tmp_path / "out.mp4", path=motion, settings=self.settings(), fps=30.0)
        assert excinfo.value.stage == "reframe"
        assert "Could not open the cut clip with OpenCV" in excinfo.value.message
        assert cap.released

    def test_missing_ffmpeg_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def factory(cmd: list[str], **kwargs: Any) -> Any:
            raise FileNotFoundError("ffmpeg")

        monkeypatch.setattr(reframe_stage.subprocess, "Popen", factory)
        cap = FakeCapture(self.frames())
        monkeypatch.setattr(reframe_stage.cv2, "VideoCapture", lambda path: cap)
        _, motion = self.motion()
        with pytest.raises(StageError) as excinfo:
            encode_reframed(tmp_path / "in.mp4", tmp_path / "out.mp4", path=motion, settings=self.settings(), fps=30.0)
        assert excinfo.value.stage == "reframe"
        assert "FFmpeg was not found on PATH" in excinfo.value.message
        assert "winget" in (excinfo.value.hint or "")
        assert cap.released

    def test_no_frames_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cap, _, procs = self.setup_pipe(tmp_path, monkeypatch, [])
        _, motion = self.motion()
        with pytest.raises(StageError) as excinfo:
            encode_reframed(tmp_path / "in.mp4", tmp_path / "out.mp4", path=motion, settings=self.settings(), fps=30.0)
        assert excinfo.value.stage == "reframe"
        assert "No video frames could be decoded" in excinfo.value.message
        assert procs and procs[0].waited and procs[0].stdin.closed
        assert cap.released

    def test_ffmpeg_failure_reports_stderr_tail(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.setup_pipe(tmp_path, monkeypatch, self.frames(), returncode=1, stderr=b"noise\nConversion failed: bad frame size\n")
        _, motion = self.motion()
        with pytest.raises(StageError) as excinfo:
            encode_reframed(tmp_path / "in.mp4", tmp_path / "out.mp4", path=motion, settings=self.settings(), fps=30.0)
        assert excinfo.value.stage == "reframe"
        assert "FFmpeg failed while reframing" in excinfo.value.message
        assert "Conversion failed: bad frame size" in excinfo.value.message
        assert "--verbose" in (excinfo.value.hint or "")

    def test_broken_pipe_is_a_stage_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _, _, procs = self.setup_pipe(
            tmp_path, monkeypatch, self.frames(), returncode=0, stderr=b"pipe broke", fail_write_after=1, write_output=False
        )
        _, motion = self.motion()
        with pytest.raises(StageError) as excinfo:
            encode_reframed(tmp_path / "in.mp4", tmp_path / "out.mp4", path=motion, settings=self.settings(), fps=30.0)
        assert excinfo.value.stage == "reframe"
        assert "FFmpeg failed while reframing" in excinfo.value.message
        assert "pipe broke" in excinfo.value.message
        assert len(procs[0].stdin.writes) == 1

    def test_ffmpeg_without_output_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.setup_pipe(tmp_path, monkeypatch, self.frames(), returncode=0, write_output=False)
        _, motion = self.motion()
        with pytest.raises(StageError) as excinfo:
            encode_reframed(tmp_path / "in.mp4", tmp_path / "out.mp4", path=motion, settings=self.settings(), fps=30.0)
        assert excinfo.value.stage == "reframe"
        assert "did not produce a reframed file" in excinfo.value.message

    def test_segments_collapse_consecutive_same_kind(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        frames = self.frames(6)
        geo = crop_geometry(64, 36, 18, 32)
        motion = MotionPath(geo, ((0, "crop", 32.0, 18.0), (2, "crop", 32.0, 18.0), (3, "blur", 32.0, 18.0)))
        self.setup_pipe(tmp_path, monkeypatch, frames)
        stats = encode_reframed(tmp_path / "in.mp4", tmp_path / "out.mp4", path=motion, settings=self.settings(), fps=3.0)
        assert stats["frames"] == 6
        assert stats["crop_frames"] == 3 and stats["blur_frames"] == 3
        assert stats["segments"] == [
            {"start": 0.0, "end": 1.0, "kind": "crop"},
            {"start": 1.0, "end": 2.0, "kind": "blur"},
        ]


# --------------------------------------------------------------------------- #
# ensure_model / FaceDetector / load_detector / scan_faces
# --------------------------------------------------------------------------- #
class TestEnsureModel:
    def test_explicit_relative_model_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        model = tmp_path / "models" / "custom.onnx"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"model")
        monkeypatch.setattr(reframe_stage, "_download_model", lambda *a, **k: pytest.fail("download must not run"))
        assert ensure_model(make_cfg(tmp_path), base_settings(model_path="models/custom.onnx")) == model

    def test_explicit_missing_model_raises(self, tmp_path: Path) -> None:
        with pytest.raises(StageError) as excinfo:
            ensure_model(make_cfg(tmp_path), base_settings(model_path="models/nope.onnx"))
        assert excinfo.value.stage == "reframe"
        assert "Face detection model not found" in excinfo.value.message
        assert "model_path" in (excinfo.value.hint or "")

    def test_cached_model_is_reused_without_download(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg = make_cfg(tmp_path)
        path = default_model_path(cfg)
        assert path == tmp_path / "work" / "models" / MODEL_FILENAME
        path.parent.mkdir(parents=True)
        path.write_bytes(b"cached model")
        monkeypatch.setattr(reframe_stage, "_download_model", lambda *a, **k: pytest.fail("download must not run"))
        assert ensure_model(cfg, base_settings()) == path

    def test_downloads_model_when_missing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg = make_cfg(tmp_path)
        payload = b"fake onnx model bytes"
        monkeypatch.setattr(reframe_stage, "MODEL_SIZE", len(payload))
        monkeypatch.setattr(reframe_stage, "MODEL_SHA256", hashlib.sha256(payload).hexdigest())
        calls: list[tuple[str, Path]] = []

        def fake_download(url: str, dest: Path, *, timeout: float = 60.0) -> None:
            calls.append((url, Path(dest)))
            Path(dest).write_bytes(payload)

        monkeypatch.setattr(reframe_stage, "_download_model", fake_download)
        path = ensure_model(cfg, base_settings())
        assert path == default_model_path(cfg)
        assert path.read_bytes() == payload
        assert calls == [(MODEL_URL, path.with_name(path.name + ".part"))]
        assert not path.with_name(path.name + ".part").exists()

    def test_integrity_failure_raises_and_cleans_up(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg = make_cfg(tmp_path)

        def fake_download(url: str, dest: Path, *, timeout: float = 60.0) -> None:
            Path(dest).write_bytes(b"wrong bytes")

        monkeypatch.setattr(reframe_stage, "_download_model", fake_download)
        with pytest.raises(StageError) as excinfo:
            ensure_model(cfg, base_settings())
        assert excinfo.value.stage == "reframe"
        assert "Could not download the face detection model" in excinfo.value.message
        assert "integrity check" in excinfo.value.message
        path = default_model_path(cfg)
        assert not path.exists()
        assert not path.with_name(path.name + ".part").exists()
        assert "--reframe-mode" in (excinfo.value.hint or "")
        assert MODEL_URL in (excinfo.value.hint or "")

    def test_download_error_raises_stage_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg = make_cfg(tmp_path)

        def fake_download(url: str, dest: Path, *, timeout: float = 60.0) -> None:
            Path(dest).write_bytes(b"partial")
            raise OSError("network down")

        monkeypatch.setattr(reframe_stage, "_download_model", fake_download)
        with pytest.raises(StageError) as excinfo:
            ensure_model(cfg, base_settings())
        assert excinfo.value.stage == "reframe"
        assert "network down" in excinfo.value.message
        assert "internet" in (excinfo.value.hint or "")
        assert not default_model_path(cfg).exists()
        assert not default_model_path(cfg).with_name(MODEL_FILENAME + ".part").exists()


class FakeYN:
    def __init__(self, rows: Any = None) -> None:
        self.rows = rows
        self.sizes: list[tuple[int, int]] = []
        self.detects = 0
        self.last_shape: tuple[int, ...] | None = None

    def setInputSize(self, size: tuple[int, int]) -> None:
        self.sizes.append(tuple(size))

    def detect(self, frame: np.ndarray) -> tuple[int, Any]:
        self.detects += 1
        self.last_shape = frame.shape
        return (1 if self.rows is not None else 0), self.rows


class TestFaceDetector:
    def make_detector(self, tmp_path: Path, **kwargs: Any) -> FaceDetector:
        model = tmp_path / "model.onnx"
        model.write_bytes(b"model bytes")
        options = {"score_threshold": 0.6, "detect_max_width": 960}
        options.update(kwargs)
        return FaceDetector(model, **options)

    def test_fingerprint_hashes_the_model(self, tmp_path: Path) -> None:
        detector = self.make_detector(tmp_path)
        assert detector.fingerprint == {
            "available": True,
            "model_sha256": hashlib.sha256(b"model bytes").hexdigest(),
        }

    def test_warmup_load_failure_raises_stage_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken_create(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("bad model")

        monkeypatch.setattr(reframe_stage.cv2, "FaceDetectorYN", SimpleNamespace(create=broken_create))
        detector = self.make_detector(tmp_path)
        with pytest.raises(StageError) as excinfo:
            detector.warmup()
        assert excinfo.value.stage == "reframe"
        assert "Could not load the face detection model" in excinfo.value.message
        assert "center_crop" in (excinfo.value.hint or "")

    def test_detect_downscales_and_scales_boxes_back(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = FakeYN(rows=np.array([[100.0, 50.0, 100.0, 100.0, *([0.0] * 10), 0.9]], dtype=np.float32))
        created: list[tuple[Any, ...]] = []

        def create(*args: Any, **kwargs: Any) -> FakeYN:
            created.append(args)
            return fake

        monkeypatch.setattr(reframe_stage.cv2, "FaceDetectorYN", SimpleNamespace(create=create))
        detector = self.make_detector(tmp_path)
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        faces = detector.detect(frame)
        assert len(faces) == 1
        face = faces[0]
        # 1920 -> 960: boxes come back scaled by 2
        assert (face.x, face.y, face.w, face.h) == pytest.approx((200.0, 100.0, 200.0, 200.0))
        assert face.score == pytest.approx(0.9)
        assert fake.sizes == [(960, 540)]
        assert fake.last_shape == (540, 960, 3)
        assert created[0][0] == str(tmp_path / "model.onnx")
        assert created[0][2] == (960, 540)
        assert created[0][3] == 0.6

        # Same frame size: the detector is reused, not recreated.
        detector.detect(frame)
        assert len(created) == 1
        assert fake.sizes == [(960, 540)]

        # Small frame: no downscale, new detector size.
        small = np.zeros((270, 480, 3), dtype=np.uint8)
        detector.detect(small)
        assert len(created) == 2
        assert fake.sizes == [(960, 540), (480, 270)]
        assert created[1][2] == (480, 270)

    def test_detect_no_rows_returns_empty_list(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = FakeYN(rows=None)
        monkeypatch.setattr(reframe_stage.cv2, "FaceDetectorYN", SimpleNamespace(create=lambda *a, **k: fake))
        detector = self.make_detector(tmp_path)
        assert detector.detect(np.zeros((1080, 1920, 3), dtype=np.uint8)) == []

    def test_detect_below_max_width_keeps_original_scale(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = FakeYN(rows=np.array([[10.0, 20.0, 30.0, 40.0, *([0.0] * 10), 0.8]], dtype=np.float32))
        monkeypatch.setattr(reframe_stage.cv2, "FaceDetectorYN", SimpleNamespace(create=lambda *a, **k: fake))
        detector = self.make_detector(tmp_path, detect_max_width=2000)
        faces = detector.detect(np.zeros((540, 960, 3), dtype=np.uint8))
        assert fake.sizes == [(960, 540)]
        assert (faces[0].x, faces[0].y, faces[0].w, faces[0].h) == pytest.approx((10.0, 20.0, 30.0, 40.0))

    def test_detect_error_becomes_stage_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        class Broken(FakeYN):
            def detect(self, frame: np.ndarray) -> tuple[int, Any]:
                raise RuntimeError("inference crashed")

        monkeypatch.setattr(reframe_stage.cv2, "FaceDetectorYN", SimpleNamespace(create=lambda *a, **k: Broken()))
        detector = self.make_detector(tmp_path)
        with pytest.raises(StageError) as excinfo:
            detector.detect(np.zeros((1080, 1920, 3), dtype=np.uint8))
        assert excinfo.value.stage == "reframe"
        assert "Face detection failed" in excinfo.value.message


class FakeLogger:
    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.infos: list[str] = []

    def warning(self, message: str, *args: Any) -> None:
        self.warnings.append(message % args if args else message)

    def info(self, message: str, *args: Any) -> None:
        self.infos.append(message % args if args else message)

    def debug(self, message: str, *args: Any) -> None:
        pass


class TestLoadDetector:
    def test_center_crop_and_blur_bg_skip_the_model(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(reframe_stage, "ensure_model", lambda *a, **k: pytest.fail("model must not be resolved"))
        for mode in ("center_crop", "blur_bg"):
            assert load_detector(make_cfg(tmp_path), base_settings(mode=mode)) is None

    def test_success_returns_warmed_detector(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        model = tmp_path / "model.onnx"
        model.write_bytes(b"model bytes")
        monkeypatch.setattr(reframe_stage, "ensure_model", lambda cfg, settings, logger=None: model)
        warmed: list[FaceDetector] = []
        monkeypatch.setattr(FaceDetector, "warmup", lambda self: warmed.append(self))
        detector = load_detector(make_cfg(tmp_path), base_settings(mode="face_crop", score_threshold=0.7, detect_max_width=640))
        assert isinstance(detector, FaceDetector)
        assert detector.score_threshold == 0.7 and detector.detect_max_width == 640
        assert warmed == [detector]
        assert detector.fingerprint["available"] is True
        assert detector.fingerprint["model_sha256"] == hashlib.sha256(b"model bytes").hexdigest()

    def test_face_crop_failure_is_a_stage_error(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken(cfg: Any, settings: Any, logger: Any = None) -> Any:
            raise StageError("reframe", "Could not download the face detection model: offline", hint="Check your internet connection.")

        monkeypatch.setattr(reframe_stage, "ensure_model", broken)
        with pytest.raises(StageError) as excinfo:
            load_detector(make_cfg(tmp_path), base_settings(mode="face_crop"), logger=FakeLogger())
        assert excinfo.value.stage == "reframe"
        assert "Face detection is unavailable" in excinfo.value.message
        assert "--reframe-mode" in (excinfo.value.hint or "")

    def test_auto_failure_falls_back_to_blur_bg_with_warning(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken(cfg: Any, settings: Any, logger: Any = None) -> Any:
            raise StageError("reframe", "Face detection model not found: x.onnx")

        monkeypatch.setattr(reframe_stage, "ensure_model", broken)
        logger = FakeLogger()
        assert load_detector(make_cfg(tmp_path), base_settings(mode="auto"), logger=logger) is None
        assert len(logger.warnings) == 1
        assert "falls back to blur_bg" in logger.warnings[0]
        assert "x.onnx" in logger.warnings[0]

    def test_auto_warmup_failure_falls_back_with_warning(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        model = tmp_path / "model.onnx"
        model.write_bytes(b"model bytes")
        monkeypatch.setattr(reframe_stage, "ensure_model", lambda cfg, settings, logger=None: model)

        def broken_warmup(self: Any) -> None:
            raise StageError("reframe", "Could not load the face detection model: bad file", hint="Delete the model.")

        monkeypatch.setattr(FaceDetector, "warmup", broken_warmup)
        logger = FakeLogger()
        assert load_detector(make_cfg(tmp_path), base_settings(mode="auto"), logger=logger) is None
        assert "falls back to blur_bg" in logger.warnings[0]

    def test_face_crop_warmup_failure_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        model = tmp_path / "model.onnx"
        model.write_bytes(b"model bytes")
        monkeypatch.setattr(reframe_stage, "ensure_model", lambda cfg, settings, logger=None: model)

        def broken_warmup(self: Any) -> None:
            raise StageError("reframe", "Could not load the face detection model: bad file", hint="Delete the model.")

        monkeypatch.setattr(FaceDetector, "warmup", broken_warmup)
        with pytest.raises(StageError) as excinfo:
            load_detector(make_cfg(tmp_path), base_settings(mode="face_crop"), logger=FakeLogger())
        assert "Face detection is unavailable" in excinfo.value.message


class TestScanFaces:
    def test_samples_every_nth_frame_and_grabs_the_rest(self, monkeypatch: pytest.MonkeyPatch) -> None:
        frames = [np.full((100, 100, 3), i, dtype=np.uint8) for i in range(12)]
        cap = FakeCapture(frames)
        monkeypatch.setattr(reframe_stage.cv2, "VideoCapture", lambda path: cap)

        class Det:
            def __init__(self) -> None:
                self.seen: list[int] = []

            def detect(self, frame: np.ndarray) -> list[Face]:
                self.seen.append(int(frame[0, 0, 0]))
                return [Face(10, 10, 20, 20, 0.9)] if frame[0, 0, 0] % 2 == 0 else []

        det = Det()
        samples = scan_faces(Path("clip.mp4"), det, every=5)
        assert [s.frame for s in samples] == [0, 5, 10]
        assert det.seen == [0, 5, 10]
        assert [s.face is not None for s in samples] == [True, False, True]
        assert cap.reads == 3
        assert cap.grabs == 10  # frames 1,2,3,4,6,7,8,9,11 + the final failed grab
        assert cap.released

    def test_choose_face_is_applied(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cap = FakeCapture([np.zeros((100, 100, 3), dtype=np.uint8)])
        monkeypatch.setattr(reframe_stage.cv2, "VideoCapture", lambda path: cap)

        class Det:
            def detect(self, frame: np.ndarray) -> list[Face]:
                return [Face(0, 0, 10, 10), Face(30, 30, 40, 40)]

        samples = scan_faces(Path("clip.mp4"), Det(), every=1)
        assert len(samples) == 1 and samples[0].face is not None
        assert samples[0].face.w == 40

    def test_open_failure_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cap = FakeCapture([], opened=False)
        monkeypatch.setattr(reframe_stage.cv2, "VideoCapture", lambda path: cap)
        with pytest.raises(StageError) as excinfo:
            scan_faces(Path("clip.mp4"), object(), every=5)
        assert excinfo.value.stage == "reframe"
        assert "Could not open the cut clip with OpenCV" in excinfo.value.message
        assert cap.released


# --------------------------------------------------------------------------- #
# load_cuts
# --------------------------------------------------------------------------- #
class TestLoadCuts:
    def test_missing_manifest_raises(self, tmp_path: Path) -> None:
        with pytest.raises(StageError) as excinfo:
            load_cuts(tmp_path)
        assert excinfo.value.stage == "reframe"
        assert "cuts.json" in excinfo.value.message
        assert "cut" in (excinfo.value.hint or "")

    def test_malformed_manifest_raises(self, tmp_path: Path) -> None:
        (tmp_path / "cuts.json").write_text(json.dumps({"clips": {}}), encoding="utf-8")
        with pytest.raises(StageError) as excinfo:
            load_cuts(tmp_path)
        assert "malformed" in excinfo.value.message

    def test_invalid_json_raises(self, tmp_path: Path) -> None:
        (tmp_path / "cuts.json").write_text("{not json", encoding="utf-8")
        with pytest.raises(StageError) as excinfo:
            load_cuts(tmp_path)
        assert "Could not read" in excinfo.value.message


# --------------------------------------------------------------------------- #
# reframe() stage
# --------------------------------------------------------------------------- #
class TestReframeStage:
    def test_center_crop_reframes_all_clips(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path, **{"reframe.mode": "center_crop"})
        encode, calls = patch_stage(monkeypatch)

        result = reframe(work, cfg, show_progress=False)

        assert isinstance(result, ReframeResult)
        assert result.mode == "center_crop"
        assert result.detector_used is False
        assert result.cached is False
        assert (result.reframed, result.reused, result.removed) == (1, 0, 0)
        assert result.path == reframes_path(work)
        assert result.reframed_dir == work / "reframed"
        out = work / "reframed" / "clip_001.mp4"
        assert result.outputs == [out]
        assert out.is_file()
        assert not (work / "reframed" / "clip_001.part.mp4").exists()
        assert calls == {"load_detector": 1, "scan_faces": 0}
        assert len(encode.calls) == 1
        call = encode.calls[0]
        assert call["src"] == work / "clips" / "clip_001.mp4"
        assert call["out"] == work / "reframed" / "clip_001.part.mp4"
        assert call["settings"]["mode"] == "center_crop"
        assert call["fps"] == 30.0 and call["duration"] == 10.0
        motion = call["path"]
        assert (motion.geometry.crop_w, motion.geometry.crop_h, motion.geometry.axis) == (608, 1080, "x")
        assert motion.keys == ((0, "crop", 960.0, 540.0),)

        data = result.data
        assert read_json(reframes_path(work)) == data
        assert data["video_id"] == "vid1" and data["title"] == "My Video"
        assert data["settings"]["mode"] == "center_crop"
        assert data["stats"] == {
            "clips": 1,
            "planned": 1,
            "reframed": 1,
            "reused": 0,
            "removed_stale": 0,
            "mode": "center_crop",
            "detector": "none",
        }
        assert data["removed_stale"] == []
        entry = data["clips"][0]
        assert entry["index"] == 1
        assert entry["candidate_id"] == "c001"
        assert entry["title"] == "Hello World"
        assert entry["path"] == "reframed/clip_001.mp4"
        assert entry["source"] == reframe_stage.file_signature(work / "clips" / "clip_001.mp4")
        assert (entry["source_width"], entry["source_height"]) == (1920, 1080)
        assert (entry["width"], entry["height"]) == (1080, 1920)
        assert entry["duration"] == 10.0 and entry["fps"] == 30.0
        assert entry["size_bytes"] == out.stat().st_size
        assert entry["video_codec"] == "h264" and entry["audio_codec"] == "aac"
        assert entry["reframe"] == {
            "frames": 300,
            "samples": 0,
            "faces_found": 0,
            "crop_frames": 300,
            "blur_frames": 0,
            "segments": [],
        }
        assert isinstance(entry["reframed_at"], str) and entry["reframed_at"]
        plan = entry["plan"]
        assert plan["candidate_id"] == "c001" and plan["title"] == "Hello World"
        assert plan["input"] == entry["source"]
        assert plan["output"] == str(out)
        assert plan["settings"] == call["settings"]
        assert plan["detector"] is None

    def test_manifest_is_readable_by_the_render_stage(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from reelcutter.render import load_reframes

        work = make_work(tmp_path)
        patch_stage(monkeypatch)
        result = reframe(work, make_cfg(tmp_path, **{"reframe.mode": "center_crop"}), show_progress=False)
        loaded = load_reframes(work)
        assert loaded == result.data
        assert (work / str(loaded["clips"][0]["path"])).is_file()

    def test_blur_bg_blurs_every_frame(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path, **{"reframe.mode": "blur_bg"})
        encode, calls = patch_stage(monkeypatch)

        result = reframe(work, cfg, show_progress=False)

        assert calls == {"load_detector": 1, "scan_faces": 0}
        assert result.mode == "blur_bg" and result.detector_used is False
        assert encode.calls[0]["path"].keys == ((0, "blur", 960.0, 540.0),)
        entry = result.data["clips"][0]
        assert entry["plan"]["detector"] is None
        assert entry["reframe"]["blur_frames"] == 300 and entry["reframe"]["crop_frames"] == 0
        assert result.data["stats"]["detector"] == "none"

    def test_face_crop_uses_the_detector_and_records_samples(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path, **{"reframe.mode": "face_crop", "reframe.face_detect_every": 3})
        detector = FakeDetector()
        samples = [
            DetectionSample(0, Face(700, 350, 100, 100)),
            DetectionSample(5, None),
            DetectionSample(10, Face(705, 350, 100, 100)),
        ]
        seen: dict[str, Any] = {}

        def scan(clip_path: Path, det: Any, *, every: int = 5) -> list[DetectionSample]:
            seen.update(clip=clip_path, det=det, every=every)
            return samples

        encode, calls = patch_stage(monkeypatch, detector=detector, scan=scan)

        result = reframe(work, cfg, show_progress=False)

        assert calls["scan_faces"] == 1
        assert seen == {"clip": work / "clips" / "clip_001.mp4", "det": detector, "every": 3}
        assert result.mode == "face_crop" and result.detector_used is True
        assert result.data["stats"]["detector"] == "yunet"
        entry = result.data["clips"][0]
        assert entry["plan"]["detector"] == detector.fingerprint
        assert entry["reframe"]["samples"] == 3
        assert entry["reframe"]["faces_found"] == 2
        assert entry["reframe"]["crop_frames"] == 300 and entry["reframe"]["blur_frames"] == 0
        motion = encode.calls[0]["path"]
        assert [key[:2] for key in motion.keys] == [(0, "crop"), (5, "crop"), (10, "crop")]
        assert motion.keys[0] == (0, "crop", 750.0, 540.0)
        assert motion.keys[2][2] == pytest.approx(750.75)
        assert motion.keys[2][3] == pytest.approx(540.0)

    def test_auto_without_detector_falls_back_to_blur(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path)  # mode auto
        encode, calls = patch_stage(monkeypatch, detector=None)

        result = reframe(work, cfg, show_progress=False)

        assert calls["scan_faces"] == 0
        assert result.mode == "auto" and result.detector_used is False
        assert result.data["stats"]["detector"] == "none"
        entry = result.data["clips"][0]
        assert entry["plan"]["detector"] == {"available": False}
        assert entry["reframe"]["blur_frames"] == 300 and entry["reframe"]["crop_frames"] == 0
        assert encode.calls[0]["path"].keys == ((0, "blur", 960.0, 540.0),)

    def test_auto_tracks_the_face_then_blurs_after_the_grace_period(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path, **{"reframe.no_face_grace_seconds": 0.5})
        detector = FakeDetector()
        samples = [
            DetectionSample(0, Face(700, 350, 100, 100)),
            DetectionSample(5, None),
            DetectionSample(10, None),
        ]
        encode, calls = patch_stage(
            monkeypatch, detector=detector, scan=lambda *a, **k: samples, probe=make_probe(fps=10.0)
        )

        result = reframe(work, cfg, show_progress=False)

        assert calls["scan_faces"] == 1
        assert result.detector_used is True
        motion = encode.calls[0]["path"]
        assert motion.keys == ((0, "crop", 750.0, 540.0), (5, "crop", 750.0, 540.0), (10, "blur", 750.0, 540.0))
        entry = result.data["clips"][0]
        assert entry["reframe"]["samples"] == 3 and entry["reframe"]["faces_found"] == 1
        assert entry["reframe"]["frames"] == 100
        assert entry["reframe"]["crop_frames"] == 6 and entry["reframe"]["blur_frames"] == 94

    def test_second_run_reuses_cached_reframes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path, **{"reframe.mode": "center_crop"})
        encode, _ = patch_stage(monkeypatch)

        first = reframe(work, cfg, show_progress=False)
        first_at = first.data["clips"][0]["reframed_at"]
        (work / "reframed" / "clip_001.mp4").touch()  # mtime change must not matter, only identity + size
        second = reframe(work, cfg, show_progress=False)

        assert len(encode.calls) == 1
        assert (second.reframed, second.reused, second.removed) == (0, 1, 0)
        assert second.cached is True
        assert second.data["clips"][0]["reframed_at"] == first_at
        assert second.data["stats"] == {
            "clips": 1,
            "planned": 1,
            "reframed": 0,
            "reused": 1,
            "removed_stale": 0,
            "mode": "center_crop",
            "detector": "none",
        }

    def test_force_reframes_again(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path, **{"reframe.mode": "center_crop"})
        encode, _ = patch_stage(monkeypatch)

        reframe(work, cfg, show_progress=False)
        forced = reframe(work, cfg, force=True, show_progress=False)

        assert len(encode.calls) == 2
        assert (forced.reframed, forced.reused, forced.removed) == (1, 0, 0)
        assert forced.cached is False

    def test_changed_settings_invalidate_the_cache(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        encode, _ = patch_stage(monkeypatch)

        reframe(work, make_cfg(tmp_path, **{"reframe.mode": "center_crop"}), show_progress=False)
        result = reframe(work, make_cfg(tmp_path, **{"reframe.mode": "center_crop", "reframe.crf": 20}), show_progress=False)

        assert len(encode.calls) == 2
        assert (result.reframed, result.reused) == (1, 0)
        assert encode.calls[1]["settings"]["crf"] == 20

    def test_changed_cut_clip_invalidates_the_cache(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path, **{"reframe.mode": "center_crop"})
        encode, _ = patch_stage(monkeypatch)

        reframe(work, cfg, show_progress=False)
        (work / "clips" / "clip_001.mp4").write_bytes(b"re-cut clip with new content")
        result = reframe(work, cfg, show_progress=False)

        assert len(encode.calls) == 2
        assert (result.reframed, result.reused) == (1, 0)

    def test_changed_detector_fingerprint_invalidates_the_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path, **{"reframe.mode": "face_crop"})
        samples = [DetectionSample(0, Face(700, 350, 100, 100))]
        scan = lambda *a, **k: samples  # noqa: E731

        patch_stage(monkeypatch, detector=FakeDetector("a" * 64), scan=scan)
        first = reframe(work, cfg, show_progress=False)
        assert first.data["clips"][0]["plan"]["detector"] == {"available": True, "model_sha256": "a" * 64}

        encode2, _ = patch_stage(monkeypatch, detector=FakeDetector("b" * 64), scan=scan)
        second = reframe(work, cfg, show_progress=False)

        assert len(encode2.calls) == 1
        assert (second.reframed, second.reused) == (1, 0)
        assert second.data["clips"][0]["plan"]["detector"] == {"available": True, "model_sha256": "b" * 64}

    def test_auto_fallback_and_available_detector_have_different_cache_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path)  # mode auto
        samples = [DetectionSample(0, Face(700, 350, 100, 100))]

        patch_stage(monkeypatch, detector=None)
        first = reframe(work, cfg, show_progress=False)
        assert first.data["clips"][0]["plan"]["detector"] == {"available": False}
        assert first.detector_used is False

        encode2, _ = patch_stage(monkeypatch, detector=FakeDetector(), scan=lambda *a, **k: samples)
        second = reframe(work, cfg, show_progress=False)

        assert len(encode2.calls) == 1
        assert (second.reframed, second.reused) == (1, 0)
        assert second.detector_used is True
        assert second.data["clips"][0]["plan"]["detector"] == FakeDetector().fingerprint

    def test_missing_output_file_is_rebuilt(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path, **{"reframe.mode": "center_crop"})
        encode, _ = patch_stage(monkeypatch)

        reframe(work, cfg, show_progress=False)
        out = work / "reframed" / "clip_001.mp4"
        out.unlink()
        result = reframe(work, cfg, show_progress=False)

        assert len(encode.calls) == 2
        assert (result.reframed, result.reused) == (1, 0)
        assert out.is_file()


    def test_removed_clip_deletes_its_stale_reframed_output(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = make_work(tmp_path, [make_cut_clip(1), make_cut_clip(2, "Second")])
        cfg = make_cfg(tmp_path, **{"reframe.mode": "center_crop"})
        encode, _ = patch_stage(monkeypatch)

        first = reframe(work, cfg, show_progress=False)
        stale = work / "reframed" / "clip_002.mp4"
        assert first.reframed == 2 and stale.is_file()

        (work / "cuts.json").write_text(
            json.dumps({"video_id": "vid1", "title": "My Video", "clips": [make_cut_clip(1)]}), encoding="utf-8"
        )
        (work / "clips" / "clip_002.mp4").unlink()
        second = reframe(work, cfg, show_progress=False)

        assert len(encode.calls) == 2
        assert (second.reframed, second.reused, second.removed) == (0, 1, 1)
        assert second.cached is True
        assert not stale.exists()
        assert second.outputs == [work / "reframed" / "clip_001.mp4"]
        assert second.data["removed_stale"] == [str(stale)]
        assert second.data["stats"]["removed_stale"] == 1
        assert [clip["index"] for clip in second.data["clips"]] == [1]

    def test_stale_cleanup_ignores_files_outside_the_reframed_dir_and_non_mp4(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path, **{"reframe.mode": "center_crop"})
        encode, _ = patch_stage(monkeypatch)
        reframe(work, cfg, show_progress=False)

        outside = tmp_path / "outside.mp4"
        outside.write_bytes(b"keep me")
        note = work / "reframed" / "notes.txt"
        note.write_text("keep", encoding="utf-8")
        data = read_json(reframes_path(work))
        base = data["clips"][0]
        data["clips"].append({"index": 9, "path": str(outside), "plan": base["plan"], "size_bytes": base["size_bytes"]})
        data["clips"].append({"index": 8, "path": "reframed/notes.txt", "plan": base["plan"], "size_bytes": 4})
        reframes_path(work).write_text(json.dumps(data), encoding="utf-8")

        result = reframe(work, cfg, show_progress=False)

        assert len(encode.calls) == 1
        assert (result.reframed, result.reused, result.removed) == (0, 1, 0)
        assert outside.is_file() and note.is_file()

    def test_partial_failure_keeps_finished_clips_and_resumes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = make_work(tmp_path, [make_cut_clip(1), make_cut_clip(2, "Second")])
        cfg = make_cfg(tmp_path, **{"reframe.mode": "center_crop"})
        patch_stage(monkeypatch, encode=FakeEncode(fail_on=2))

        with pytest.raises(StageError) as excinfo:
            reframe(work, cfg, show_progress=False)

        assert excinfo.value.stage == "reframe"
        assert "simulated encode failure" in excinfo.value.message
        first_out = work / "reframed" / "clip_001.mp4"
        second_out = work / "reframed" / "clip_002.mp4"
        assert first_out.is_file() and not second_out.exists()
        assert not (work / "reframed" / "clip_002.part.mp4").exists()
        data = read_json(reframes_path(work))
        assert [clip["index"] for clip in data["clips"]] == [1]
        assert data["stats"] == {
            "clips": 1,
            "planned": 2,
            "reframed": 1,
            "reused": 0,
            "removed_stale": 0,
            "mode": "center_crop",
            "detector": "none",
        }

        encode2, _ = patch_stage(monkeypatch, encode=FakeEncode())
        result = reframe(work, cfg, show_progress=False)

        assert [clip["index"] for clip in result.data["clips"]] == [1, 2]
        assert (result.reframed, result.reused, result.removed) == (1, 1, 0)
        assert result.cached is False
        assert len(encode2.calls) == 1 and encode2.calls[0]["src"].name == "clip_002.mp4"
        assert second_out.is_file()
        assert result.data["stats"] == {
            "clips": 2,
            "planned": 2,
            "reframed": 1,
            "reused": 1,
            "removed_stale": 0,
            "mode": "center_crop",
            "detector": "none",
        }

    def test_failure_on_first_clip_removes_part_and_writes_no_manifest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path, **{"reframe.mode": "center_crop"})
        patch_stage(monkeypatch, encode=FakeEncode(fail_on=1, write_output=True))

        with pytest.raises(StageError):
            reframe(work, cfg, show_progress=False)

        assert not reframes_path(work).exists()
        assert list((work / "reframed").iterdir()) == []

    def test_progress_bar_mode_still_reframes(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        cfg = make_cfg(tmp_path, **{"reframe.mode": "center_crop"})
        encode, _ = patch_stage(monkeypatch)

        result = reframe(work, cfg, show_progress=True)

        assert result.reframed == 1 and len(encode.calls) == 1

    def test_missing_cuts_manifest_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = tmp_path / "work" / "vid1"
        work.mkdir(parents=True)
        with pytest.raises(StageError) as excinfo:
            reframe(work, make_cfg(tmp_path), show_progress=False)
        assert excinfo.value.stage == "reframe"
        assert "cuts.json" in excinfo.value.message
        assert "cut" in (excinfo.value.hint or "")

    def test_empty_cuts_manifest_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = tmp_path / "work" / "vid1"
        work.mkdir(parents=True)
        (work / "cuts.json").write_text(
            json.dumps({"video_id": "vid1", "title": "T", "clips": []}), encoding="utf-8"
        )
        with pytest.raises(StageError) as excinfo:
            reframe(work, make_cfg(tmp_path), show_progress=False)
        assert excinfo.value.stage == "reframe"
        assert "no clips to reframe" in excinfo.value.message

    def test_missing_cut_clip_file_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path, create_files=False)
        patch_stage(monkeypatch)
        with pytest.raises(StageError) as excinfo:
            reframe(work, make_cfg(tmp_path), show_progress=False)
        assert excinfo.value.stage == "reframe"
        assert "Cut clip file is missing" in excinfo.value.message
        assert "cut" in (excinfo.value.hint or "")

    def test_malformed_cut_entries_raise(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        patch_stage(monkeypatch)

        (work / "cuts.json").write_text(json.dumps({"video_id": "vid1", "clips": ["nope"]}), encoding="utf-8")
        with pytest.raises(StageError) as excinfo:
            reframe(work, make_cfg(tmp_path), show_progress=False)
        assert "not an object" in excinfo.value.message

        (work / "cuts.json").write_text(json.dumps({"video_id": "vid1", "clips": [{"index": 1}]}), encoding="utf-8")
        with pytest.raises(StageError) as excinfo:
            reframe(work, make_cfg(tmp_path), show_progress=False)
        assert "malformed" in excinfo.value.message

    def test_duplicate_clip_index_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path, [make_cut_clip(1), make_cut_clip(1, "Dup")])
        patch_stage(monkeypatch)
        with pytest.raises(StageError) as excinfo:
            reframe(work, make_cfg(tmp_path), show_progress=False)
        assert "appears more than once" in excinfo.value.message

    def test_invalid_settings_raise_before_any_work(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        patch_stage(monkeypatch)
        cfg = make_cfg(tmp_path, **{"reframe.mode": "kenburns"})
        with pytest.raises(StageError) as excinfo:
            reframe(work, cfg, show_progress=False)
        assert excinfo.value.stage == "config"
        assert not reframed_dir(work).exists()

    def test_clip_without_video_stream_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        patch_stage(monkeypatch, probe=make_probe(has_video=False))
        with pytest.raises(StageError) as excinfo:
            reframe(work, make_cfg(tmp_path, **{"reframe.mode": "center_crop"}), show_progress=False)
        assert excinfo.value.stage == "reframe"
        assert "no usable video stream" in excinfo.value.message

    def test_clip_without_frame_rate_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        patch_stage(monkeypatch, probe=make_probe(fps=None))
        with pytest.raises(StageError) as excinfo:
            reframe(work, make_cfg(tmp_path, **{"reframe.mode": "center_crop"}), show_progress=False)
        assert excinfo.value.stage == "reframe"
        assert "Could not determine the frame rate" in excinfo.value.message

    def test_face_crop_without_decodable_samples_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        work = make_work(tmp_path)
        patch_stage(monkeypatch, detector=FakeDetector(), scan=lambda *a, **k: [])
        with pytest.raises(StageError) as excinfo:
            reframe(work, make_cfg(tmp_path, **{"reframe.mode": "face_crop"}), show_progress=False)
        assert excinfo.value.stage == "reframe"
        assert "No video frames could be decoded" in excinfo.value.message
