"""Stage 7 - reframe the cut clips to vertical 9:16 (1080x1920 by default).

Reads ``cuts.json`` and ``clips/clip_NNN.mp4`` from the cut stage, writes
``reframed/clip_NNN.mp4`` and ``reframes.json``.

Modes (``reframe.mode``):

* ``auto``: track the main face and crop a 9:16 window around it; when no face
  is found for longer than ``no_face_grace_seconds`` (slides, screen
  recordings, B-roll), fall back to ``blur_bg``. If the face detector cannot
  be loaded, a warning is logged and every clip is rendered with ``blur_bg``.
* ``face_crop``: always crop around the tracked face (center crop while no
  face is visible). An unavailable face detector is a stage error.
* ``center_crop``: fixed center crop, no face detection at all.
* ``blur_bg``: the full frame centered over a blurred, enlarged copy of itself.

Face detection uses OpenCV's built-in ``FaceDetectorYN`` (YuNet ONNX model,
about 225 KB) downloaded once from the OpenCV Model Zoo into
``<work_dir>/models/`` (or taken from ``reframe.model_path``). Detection runs
on every Nth frame on a slightly downscaled copy of the frame; the largest
face (with a small preference for central faces) is tracked, its crop center
is smoothed with an EMA and linearly interpolated between detection samples.

Frames are read with OpenCV, composited in Python and piped as raw BGR frames
into an FFmpeg process that encodes libx264 (``reframe.preset`` /
``reframe.crf``) and copies the original audio stream untouched.
"""

from __future__ import annotations

from .progress import clip_progress, report

import hashlib
import logging
import math
import os
import subprocess
import urllib.request
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from .config import Config
from .cut import clip_filename, cuts_path
from .utils import (
    StageError,
    console,
    ffmpeg_exe,
    ffprobe_info,
    file_signature,
    get_logger,
    now_iso,
    read_json,
    tail,
    write_json,
)

#: Name of the reframe manifest inside a work directory.
REFRAMES_FILE = "reframes.json"
#: Folder (inside a work directory) that holds the reframed 9:16 clips.
REFRAMED_DIR = "reframed"
#: Accepted values for ``reframe.mode``.
MODES = ("auto", "face_crop", "center_crop", "blur_bg")

#: YuNet model downloaded on first use (pinned OpenCV Model Zoo revision).
MODEL_FILENAME = "face_detection_yunet_2026may.onnx"
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    "26cc381e4d2594bb9f47a26eb8fd96c94a13660d/models/face_detection_yunet/"
    "face_detection_yunet_2026may.onnx"
)
MODEL_SHA256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"
MODEL_SIZE = 229738

#: Smallest allowed crop/output dimension.
_MIN_DIM = 16


@dataclass
class ReframeResult:
    """Outcome of the reframe stage."""

    data: dict[str, Any]  # payload written to reframes.json
    path: Path  # reframes.json
    outputs: list[Path]  # reframed mp4 files for the current cut clips
    reframed_dir: Path  # work/<video_id>/reframed/
    reframed: int = 0  # clips reframed in this run
    reused: int = 0  # clips reused from cache in this run
    removed: int = 0  # stale reframed files removed in this run

    @property
    def mode(self) -> str:
        """Configured reframe mode stored in the manifest."""
        return str((self.data.get("settings") or {}).get("mode") or "?")

    @property
    def detector_used(self) -> bool:
        """True when the YuNet face detector was available during this run."""
        return str((self.data.get("stats") or {}).get("detector")) == "yunet"

    @property
    def cached(self) -> bool:
        """True when every clip was reused from a previous run."""
        return self.reframed == 0 and self.reused > 0


# --------------------------------------------------------------------------- #
# Geometry & face types
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Face:
    """A detected face box in full-frame pixel coordinates."""

    x: float
    y: float
    w: float
    h: float
    score: float = 1.0

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)


@dataclass(frozen=True)
class DetectionSample:
    """Face detection result for one sampled frame (``face=None`` when no face)."""

    frame: int
    face: Face | None


@dataclass(frozen=True)
class CropGeometry:
    """Source frame size, output size and the 9:16 crop window inside the source."""

    frame_w: int
    frame_h: int
    out_w: int
    out_h: int
    crop_w: int
    crop_h: int
    axis: str | None  # "x": landscape (crop moves horizontally), "y": portrait, None: no crop


@dataclass(frozen=True)
class MotionPath:
    """Crop-center keyframes: ``(frame_index, kind, center_x, center_y)``.

    ``kind`` is ``"crop"`` (9:16 crop around the center) or ``"blur"``
    (full frame over a blurred background). Centers are interpolated linearly
    between keyframes; the later keyframe decides the kind in between so a
    returning face switches back to ``crop`` immediately.
    """

    geometry: CropGeometry
    keys: tuple[tuple[int, str, float, float], ...]

    def state_at(self, frame: int) -> tuple[str, float, float]:
        """Return ``(kind, center_x, center_y)`` for a zero-based frame index."""
        keys = self.keys
        if not keys:
            g = self.geometry
            return "blur", g.frame_w / 2.0, g.frame_h / 2.0
        if frame <= keys[0][0]:
            _, kind, cx, cy = keys[0]
            return kind, cx, cy
        if frame >= keys[-1][0]:
            _, kind, cx, cy = keys[-1]
            return kind, cx, cy
        lo, hi = 0, len(keys) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if keys[mid][0] <= frame:
                lo = mid
            else:
                hi = mid
        f0, k0, x0, y0 = keys[lo]
        f1, k1, x1, y1 = keys[hi]
        if frame == f0:
            return k0, x0, y0
        span = float(f1 - f0)
        t = (frame - f0) / span if span > 0 else 0.0
        return k1, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def reframes_path(work_dir: Path) -> Path:
    """Path of ``reframes.json`` inside a work directory."""
    return Path(work_dir) / REFRAMES_FILE


def reframed_dir(work_dir: Path) -> Path:
    """Folder that holds the reframed 9:16 clips inside a work directory."""
    return Path(work_dir) / REFRAMED_DIR


def reframed_filename(index: int) -> str:
    """File name of one reframed clip: ``clip_NNN.mp4``."""
    return clip_filename(index)


def reframed_relpath(index: int) -> str:
    """Path of one reframed clip relative to the work directory."""
    return f"{REFRAMED_DIR}/{reframed_filename(index)}"


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
def _as_int_setting(value: Any, key: str, low: int, high: int) -> int:
    """Convert a config value to an int inside ``[low, high]`` or raise a config error."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise StageError("config", f"Setting '{key}' must be a number (got {value!r}).") from exc
    if not number.is_integer() or not low <= number <= high:
        raise StageError("config", f"Setting '{key}' must be an integer between {low} and {high} (got {value!r}).")
    return int(number)


def _as_float_setting(value: Any, key: str, low: float, high: float) -> float:
    """Convert a config value to a finite float inside ``[low, high]`` or raise a config error."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise StageError("config", f"Setting '{key}' must be a number (got {value!r}).") from exc
    if not math.isfinite(number) or not low <= number <= high:
        raise StageError("config", f"Setting '{key}' must be a number between {low} and {high} (got {value!r}).")
    return number


def reframe_settings(cfg: Config) -> dict[str, Any]:
    """Return the validated reframe settings from the ``reframe`` config section."""
    raw_mode = str(cfg.get("reframe.mode", "auto")).strip().lower()
    if raw_mode not in MODES:
        raise StageError(
            "config",
            f"Invalid reframe.mode '{cfg.get('reframe.mode')}'. Valid values: {', '.join(MODES)}.",
            hint="Set reframe.mode to auto, face_crop, center_crop or blur_bg in config.yaml (or pass --reframe-mode).",
        )
    width = _as_int_setting(cfg.get("reframe.width", 1080), "reframe.width", _MIN_DIM, 7680)
    height = _as_int_setting(cfg.get("reframe.height", 1920), "reframe.height", _MIN_DIM, 7680)
    if width % 2 or height % 2:
        raise StageError(
            "config",
            f"reframe.width and reframe.height must be even numbers (got {width}x{height}).",
            hint="yuv420p H.264 needs even dimensions, e.g. 1080x1920.",
        )
    preset = str(cfg.get("reframe.preset", "veryfast")).strip()
    if not preset:
        raise StageError("config", "reframe.preset must not be empty.")
    raw_model = cfg.get("reframe.model_path", None)
    model_path = (str(raw_model).strip() or None) if raw_model is not None else None
    return {
        "mode": raw_mode,
        **({"crop_position": _as_float_setting(cfg.get("reframe.crop_position"), "reframe.crop_position", 0, 1)}
           if raw_mode == "center_crop" and cfg.get("reframe.crop_position") is not None else {}),
        "face_detect_every": _as_int_setting(cfg.get("reframe.face_detect_every", 5), "reframe.face_detect_every", 1, 600),
        "smoothing_alpha": _as_float_setting(cfg.get("reframe.smoothing_alpha", 0.15), "reframe.smoothing_alpha", 0.0, 1.0),
        "no_face_grace_seconds": _as_float_setting(
            cfg.get("reframe.no_face_grace_seconds", 1.5), "reframe.no_face_grace_seconds", 0.0, 3600.0
        ),
        "width": width,
        "height": height,
        "score_threshold": _as_float_setting(cfg.get("reframe.score_threshold", 0.6), "reframe.score_threshold", 0.01, 1.0),
        "detect_max_width": _as_int_setting(cfg.get("reframe.detect_max_width", 960), "reframe.detect_max_width", 64, 7680),
        "model_path": model_path,
        "preset": preset,
        "crf": _as_int_setting(cfg.get("reframe.crf", 16), "reframe.crf", 0, 51),
    }


# --------------------------------------------------------------------------- #
# Face selection
# --------------------------------------------------------------------------- #
def faces_from_rows(rows: Any, scale: float = 1.0) -> list[Face]:
    """Convert YuNet output rows (``[x, y, w, h, ...landmarks, score]``) to faces."""
    faces: list[Face] = []
    if rows is None:
        return faces
    try:
        count = len(rows)
    except TypeError:
        return faces
    for row in rows[:count]:
        try:
            if len(row) < 5:
                continue
            x, y, w, h = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            score = float(row[-1])
        except (TypeError, ValueError, IndexError):
            continue
        if not all(math.isfinite(v) for v in (x, y, w, h, score)) or w <= 0 or h <= 0:
            continue
        faces.append(Face(x * scale, y * scale, w * scale, h * scale, score))
    return faces


def choose_face(faces: Sequence[Face], frame_w: int, frame_h: int) -> Face | None:
    """Pick the main face: the largest one, with a mild preference for central faces."""
    if not faces:
        return None
    half_diag = math.hypot(frame_w, frame_h) / 2.0 or 1.0

    def importance(face: Face) -> float:
        distance = math.hypot(face.cx - frame_w / 2.0, face.cy - frame_h / 2.0) / half_diag
        return face.area * (1.0 - 0.35 * min(1.0, distance)) + face.score * 1e-6

    return max(faces, key=importance)


# --------------------------------------------------------------------------- #
# Crop geometry & motion planning
# --------------------------------------------------------------------------- #
def _even(value: float) -> int:
    """Round to the nearest even integer (at least 2)."""
    return max(2, int(round(value / 2.0)) * 2)


def crop_geometry(frame_w: int, frame_h: int, out_w: int, out_h: int) -> CropGeometry:
    """Compute the largest crop window inside a frame that matches the output aspect ratio."""
    if frame_w <= 0 or frame_h <= 0:
        raise StageError("reframe", f"Invalid source frame size {frame_w}x{frame_h}.")
    target = out_w / float(out_h)
    frame_ratio = frame_w / float(frame_h)
    if abs(frame_ratio - target) <= 0.005 * target:
        return CropGeometry(int(frame_w), int(frame_h), int(out_w), int(out_h), int(frame_w), int(frame_h), None)
    if frame_ratio > target:
        crop_w = min(int(frame_w), _even(frame_h * target))
        crop_h = int(frame_h)
        axis = "x"
    else:
        crop_w = int(frame_w)
        crop_h = min(int(frame_h), _even(frame_w / target))
        axis = "y"
    return CropGeometry(int(frame_w), int(frame_h), int(out_w), int(out_h), crop_w, crop_h, axis)


def fixed_crop(g: CropGeometry, position: float) -> MotionPath:
    """Place a fixed crop along the available horizontal or vertical travel."""
    x = g.crop_w / 2 + (g.frame_w - g.crop_w) * position
    y = g.crop_h / 2 + (g.frame_h - g.crop_h) * position
    return MotionPath(g, ((0, "crop", x, y),))


def clamp_center(cx: float, cy: float, geometry: CropGeometry) -> tuple[float, float]:
    """Keep the crop center inside the frame so the crop window never leaves it."""
    g = geometry
    if g.crop_w >= g.frame_w:
        cx = g.frame_w / 2.0
    else:
        half = g.crop_w / 2.0
        cx = min(max(float(cx), half), g.frame_w - half)
    if g.crop_h >= g.frame_h:
        cy = g.frame_h / 2.0
    else:
        half = g.crop_h / 2.0
        cy = min(max(float(cy), half), g.frame_h - half)
    return cx, cy


def crop_rect(cx: float, cy: float, geometry: CropGeometry) -> tuple[int, int, int, int]:
    """Pixel rectangle ``(x0, y0, x1, y1)`` of the crop window for a center."""
    g = geometry
    cx, cy = clamp_center(cx, cy, g)
    x0 = int(round(cx - g.crop_w / 2.0))
    y0 = int(round(cy - g.crop_h / 2.0))
    x0 = min(max(x0, 0), g.frame_w - g.crop_w)
    y0 = min(max(y0, 0), g.frame_h - g.crop_h)
    return x0, y0, x0 + g.crop_w, y0 + g.crop_h


def build_motion_path(
    samples: Sequence[DetectionSample],
    *,
    geometry: CropGeometry,
    mode: str,
    alpha: float,
    grace_seconds: float,
    fps: float,
) -> MotionPath:
    """Turn face detections into per-frame crop-center keyframes.

    The crop center follows the EMA-smoothed face center (``alpha`` per
    detection sample). In ``auto`` mode the path stays on ``crop`` while a
    face was found within the last ``grace_seconds`` and switches to ``blur``
    otherwise; ``face_crop`` always stays on ``crop``.
    """
    g = geometry
    center_x, center_y = clamp_center(g.frame_w / 2.0, g.frame_h / 2.0, g)
    if mode == "blur_bg":
        return MotionPath(g, ((0, "blur", center_x, center_y),))
    if mode == "center_crop":
        return MotionPath(g, ((0, "crop", center_x, center_y),))
    if mode not in ("auto", "face_crop"):
        raise StageError("config", f"Invalid reframe mode '{mode}'. Valid values: {', '.join(MODES)}.")
    ordered = sorted((s for s in samples if s.frame >= 0), key=lambda s: s.frame)
    if not ordered:
        kind = "blur" if mode == "auto" else "crop"
        return MotionPath(g, ((0, kind, center_x, center_y),))

    smoothed_x, smoothed_y = center_x, center_y
    has_track = False
    last_found_t = 0.0
    keys: list[tuple[int, str, float, float]] = []
    for sample in ordered:
        t = sample.frame / fps if fps > 0 else 0.0
        if sample.face is not None:
            target_x, target_y = clamp_center(sample.face.cx, sample.face.cy, g)
            if not has_track:
                smoothed_x, smoothed_y = target_x, target_y
                has_track = True
            else:
                smoothed_x += alpha * (target_x - smoothed_x)
                smoothed_y += alpha * (target_y - smoothed_y)
            last_found_t = t
            active = True
        else:
            active = has_track and (t - last_found_t) <= grace_seconds + 1e-9
        if mode == "face_crop":
            kind = "crop"
        else:
            kind = "crop" if active else "blur"
        keys.append((int(sample.frame), kind, smoothed_x, smoothed_y))
    return MotionPath(g, tuple(keys))


# --------------------------------------------------------------------------- #
# Frame compositing
# --------------------------------------------------------------------------- #
def crop_scale_frame(frame: np.ndarray, geometry: CropGeometry, cx: float, cy: float) -> np.ndarray:
    """Crop the 9:16 window around ``(cx, cy)`` and scale it to the output size."""
    g = geometry
    x0, y0, x1, y1 = crop_rect(cx, cy, g)
    region = frame[y0:y1, x0:x1]
    interp = cv2.INTER_AREA if g.crop_w >= g.out_w else cv2.INTER_LINEAR
    return cv2.resize(region, (g.out_w, g.out_h), interpolation=interp)


def blur_bg_frame(frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Center the full frame over a blurred, enlarged copy of itself (cover fit)."""
    fh, fw = frame.shape[:2]
    scale_small = 270.0 / float(max(fw, fh))
    sw = max(2, int(round(fw * scale_small)))
    sh = max(2, int(round(fh * scale_small)))
    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), 2.5)
    cover = max(out_w / float(sw), out_h / float(sh))
    bw = max(out_w, int(math.ceil(sw * cover)))
    bh = max(out_h, int(math.ceil(sh * cover)))
    background = cv2.resize(blurred, (bw, bh), interpolation=cv2.INTER_LINEAR)
    bx = (bw - out_w) // 2
    by = (bh - out_h) // 2
    canvas = background[by:by + out_h, bx:bx + out_w].copy()

    fit = min(out_w / float(fw), out_h / float(fh))
    fg_w = min(out_w, max(2, int(round(fw * fit / 2.0)) * 2))
    fg_h = min(out_h, max(2, int(round(fh * fit / 2.0)) * 2))
    interp = cv2.INTER_AREA if fit < 1.0 else cv2.INTER_LINEAR
    foreground = cv2.resize(frame, (fg_w, fg_h), interpolation=interp)
    fx = (out_w - fg_w) // 2
    fy = (out_h - fg_h) // 2
    canvas[fy:fy + fg_h, fx:fx + fg_w] = foreground
    return canvas


# --------------------------------------------------------------------------- #
# Face detector (OpenCV YuNet)
# --------------------------------------------------------------------------- #
def default_model_path(cfg: Config) -> Path:
    """Cache location of the downloaded YuNet model: ``<work_dir>/models/...``."""
    return cfg.work_dir / "models" / MODEL_FILENAME


def _file_sha256(path: Path) -> str:
    """Hex SHA-256 of a file (used for the model integrity check and cache key)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_model(url: str, dest: Path, *, timeout: float = 60.0) -> None:
    """Download ``url`` into ``dest`` (separate function so tests can stub the network)."""
    request = urllib.request.Request(url, headers={"User-Agent": "ReelCutter/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response, open(dest, "wb") as handle:
        while True:
            chunk = response.read(64 * 1024)
            if not chunk:
                break
            handle.write(chunk)


def ensure_model(cfg: Config, settings: Mapping[str, Any], logger: logging.Logger | None = None) -> Path:
    """Return the YuNet ONNX model path, downloading it into the cache when needed."""
    logger = logger or get_logger()
    raw = settings.get("model_path")
    if raw:
        path = Path(str(raw)).expanduser()
        if not path.is_absolute():
            path = cfg.project_root / path
        if not path.is_file():
            raise StageError(
                "reframe",
                f"Face detection model not found: {path}",
                hint=(
                    "Set reframe.model_path to an existing YuNet ONNX file, or set it to null to download "
                    f"the model automatically into {default_model_path(cfg)}."
                ),
            )
        return path
    path = default_model_path(cfg)
    if path.is_file() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        logger.info("Downloading YuNet face detection model -> %s", path)
        _download_model(MODEL_URL, part)
        size = part.stat().st_size if part.is_file() else 0
        digest = _file_sha256(part) if size else ""
        if size != MODEL_SIZE or digest != MODEL_SHA256:
            raise ValueError(f"downloaded file failed the integrity check (size {size}, sha256 {digest[:12]}...)")
        os.replace(part, path)
    except Exception as exc:  # noqa: BLE001 - any download/validation error becomes a stage error
        try:
            part.unlink()
        except OSError:
            pass
        raise StageError(
            "reframe",
            f"Could not download the face detection model: {exc}",
            hint=(
                f"Check your internet connection, or download the model manually from {MODEL_URL} and save it as {path} "
                "(or point reframe.model_path to it). You can also use --reframe-mode auto, center_crop or blur_bg."
            ),
        ) from exc
    logger.info("YuNet face model ready: %s", path)
    return path


class FaceDetector:
    """OpenCV ``FaceDetectorYN`` wrapper: downscales frames and picks the main face."""

    def __init__(self, model_path: Path, *, score_threshold: float, detect_max_width: int) -> None:
        self.model_path = Path(model_path)
        self.score_threshold = float(score_threshold)
        self.detect_max_width = int(detect_max_width)
        self._detector: Any = None
        self._input_size: tuple[int, int] | None = None
        self.fingerprint: dict[str, Any] = {
            "available": True,
            "model_sha256": _file_sha256(self.model_path),
        }

    def _ensure(self, width: int, height: int) -> Any:
        """Create (or reuse) the underlying OpenCV detector for an input size."""
        if not hasattr(cv2, "FaceDetectorYN"):
            raise StageError(
                "reframe",
                "This OpenCV build has no FaceDetectorYN (YuNet) support.",
                hint='Upgrade OpenCV in the venv: pip install -U "opencv-python>=5.1".',
            )
        if self._detector is not None and self._input_size == (width, height):
            return self._detector
        try:
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
        except Exception:  # noqa: BLE001 - logging API differs between OpenCV builds
            pass
        try:
            detector = cv2.FaceDetectorYN.create(
                str(self.model_path), "", (width, height), self.score_threshold, 0.3, 5000
            )
            detector.setInputSize((width, height))
        except Exception as exc:  # noqa: BLE001 - cv2.error
            raise StageError(
                "reframe",
                f"Could not load the face detection model {self.model_path}: {exc}",
                hint=(
                    "Delete the model file so it is downloaded again, set reframe.model_path to a valid YuNet ONNX file, "
                    "or use --reframe-mode center_crop or blur_bg."
                ),
            ) from exc
        self._detector = detector
        self._input_size = (width, height)
        return detector

    def warmup(self) -> None:
        """Load the model once so a broken/missing model fails before encoding starts."""
        self._ensure(64, 64)

    def detect(self, frame: np.ndarray) -> list[Face]:
        """Detect faces in a BGR frame; boxes are returned in full-frame coordinates."""
        height, width = frame.shape[:2]
        scale = min(1.0, self.detect_max_width / float(width)) if width > 0 else 1.0
        if scale < 1.0:
            small = cv2.resize(
                frame,
                (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame
        small_h, small_w = small.shape[:2]
        detector = self._ensure(small_w, small_h)
        try:
            _, rows = detector.detect(small)
        except Exception as exc:  # noqa: BLE001 - cv2.error
            raise StageError(
                "reframe",
                f"Face detection failed: {exc}",
                hint="Use --reframe-mode center_crop or blur_bg to skip face detection.",
            ) from exc
        if rows is None:
            return []
        to_full = (width / float(small_w)) if small_w else 1.0
        return faces_from_rows(rows, to_full)


def load_detector(
    cfg: Config, settings: Mapping[str, Any], logger: logging.Logger | None = None
) -> FaceDetector | None:
    """Create the face detector for the configured mode.

    Returns ``None`` for ``center_crop`` / ``blur_bg`` (no detection needed) and
    for ``auto`` when the detector is unavailable (a warning is logged and the
    clips are rendered with ``blur_bg``). ``face_crop`` raises a stage error
    when the detector cannot be used.
    """
    logger = logger or get_logger()
    mode = str(settings.get("mode") or "auto")
    if mode in ("center_crop", "blur_bg"):
        return None
    try:
        model_path = ensure_model(cfg, settings, logger=logger)
        detector = FaceDetector(
            model_path,
            score_threshold=float(settings["score_threshold"]),
            detect_max_width=int(settings["detect_max_width"]),
        )
        detector.warmup()
        return detector
    except StageError as exc:
        if mode != "auto":
            raise StageError(
                "reframe",
                f"Face detection is unavailable: {exc.message}",
                hint=(exc.hint or "") + " Or use --reframe-mode auto (falls back to blur_bg), center_crop or blur_bg.",
            ) from exc
        first_line = (exc.message or "unknown error").splitlines()[0]
        logger.warning("Face detector unavailable (%s); auto mode falls back to blur_bg for every clip.", first_line)
        return None


def scan_faces(clip_path: Path, detector: Any, *, every: int = 5) -> list[DetectionSample]:
    """Detect the main face on every ``every``-th frame of a clip with OpenCV."""
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        cap.release()
        raise StageError(
            "reframe",
            f"Could not open the cut clip with OpenCV: {clip_path}",
            hint='Re-run the cut stage for this clip (python main.py cut "<video>" --force) and try again.',
        )
    samples: list[DetectionSample] = []
    index = 0
    step = max(1, int(every))
    try:
        while True:
            if index % step == 0:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                faces = detector.detect(frame)
                samples.append(DetectionSample(index, choose_face(faces, frame.shape[1], frame.shape[0])))
            else:
                if not cap.grab():
                    break
            index += 1
    finally:
        cap.release()
    return samples


# --------------------------------------------------------------------------- #
# FFmpeg arguments & frame piping
# --------------------------------------------------------------------------- #
def fps_text(fps: float) -> str:
    """Format a frame rate as an FFmpeg rational string (e.g. ``24000/1001`` or ``30``)."""
    try:
        value = float(fps)
    except (TypeError, ValueError) as exc:
        raise StageError("reframe", f"Invalid frame rate for the cut clip: {fps!r}.") from exc
    if not math.isfinite(value) or value <= 0:
        raise StageError("reframe", f"Invalid frame rate for the cut clip: {fps!r}.")
    frac = Fraction(value).limit_denominator(1001)
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


def build_reframe_args(
    src_path: Path,
    out_path: Path,
    *,
    settings: Mapping[str, Any],
    fps: float,
    duration: float | None = None,
) -> list[str]:
    """FFmpeg arguments: raw BGR frames on stdin + original audio -> reframed mp4."""
    args = [
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{int(settings['width'])}x{int(settings['height'])}",
        "-framerate", fps_text(fps),
        "-i", "pipe:0",
        "-i", str(src_path),
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-c:v", "libx264",
        "-preset", str(settings["preset"]),
        "-crf", str(settings["crf"]),
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
    ]
    if duration is not None and float(duration) > 0:
        args += ["-t", f"{float(duration):.3f}"]
    args += ["-movflags", "+faststart", "-sn", "-dn", str(out_path)]
    return args


def encode_reframed(
    src_path: Path,
    out_path: Path,
    *,
    path: MotionPath,
    settings: Mapping[str, Any],
    fps: float,
    duration: float | None = None,
) -> dict[str, Any]:
    """Reframe one clip frame by frame and encode it with FFmpeg (libx264 + copied audio).

    Returns:
        Tracking statistics: ``frames``, ``crop_frames``, ``blur_frames`` and
        ``segments`` (``[{start, end, kind}]`` in seconds).

    Raises:
        StageError: If OpenCV or FFmpeg fails or nothing is written.
    """
    geometry = path.geometry
    args = build_reframe_args(src_path, out_path, settings=settings, fps=fps, duration=duration)
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args]
    get_logger().debug("FFmpeg command: %s", subprocess.list2cmdline(cmd))
    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        cap.release()
        raise StageError(
            "reframe",
            f"Could not open the cut clip with OpenCV: {src_path}",
            hint='Re-run the cut stage for this clip (python main.py cut "<video>" --force) and try again.',
        )
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        cap.release()
        raise StageError(
            "reframe",
            "FFmpeg was not found on PATH.",
            hint="Install it with: winget install -e --id Gyan.FFmpeg  (then open a new terminal).",
        ) from exc

    crop_frames = 0
    blur_frames = 0
    segments: list[dict[str, Any]] = []
    current_kind: str | None = None
    segment_start = 0
    frame_index = 0
    pipe_error: Exception | None = None
    try:
        assert proc.stdin is not None
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            kind, cx, cy = path.state_at(frame_index)
            if kind == "blur":
                out_frame = blur_bg_frame(frame, geometry.out_w, geometry.out_h)
                blur_frames += 1
            else:
                out_frame = crop_scale_frame(frame, geometry, cx, cy)
                crop_frames += 1
            if kind != current_kind:
                if current_kind is not None and frame_index > segment_start:
                    segments.append(
                        {
                            "start": round(segment_start / fps, 3),
                            "end": round(frame_index / fps, 3),
                            "kind": current_kind,
                        }
                    )
                current_kind = kind
                segment_start = frame_index
            try:
                # Avoid allocating a second 6 MB byte string for each 1080p frame.
                proc.stdin.write(memoryview(np.ascontiguousarray(out_frame)).cast("B"))
            except (BrokenPipeError, OSError) as exc:
                pipe_error = exc
                break
            frame_index += 1
            if duration and frame_index % 10 == 0:
                report(frame_index, duration * fps)
        if current_kind is not None and frame_index > segment_start:
            segments.append(
                {"start": round(segment_start / fps, 3), "end": round(frame_index / fps, 3), "kind": current_kind}
            )
        try:
            proc.stdin.close()
        except OSError:
            pass
        stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        returncode = proc.wait()
    except BaseException:
        cap.release()
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001 - best effort cleanup
            pass
        raise
    finally:
        cap.release()

    if isinstance(stderr_bytes, bytes):
        stderr_text = stderr_bytes.decode("utf-8", errors="replace")
    else:
        stderr_text = str(stderr_bytes or "")
    if pipe_error is not None or returncode != 0:
        detail = tail(stderr_text) or "(no FFmpeg output)"
        raise StageError(
            "reframe",
            f"FFmpeg failed while reframing {Path(src_path).name} (exit code {returncode}):\n{detail}",
            hint="Re-run with --verbose to see the full FFmpeg command line.",
        )
    if frame_index == 0:
        raise StageError(
            "reframe",
            f"No video frames could be decoded from {src_path}.",
            hint='Re-run the cut stage for this clip (python main.py cut "<video>" --force) and try again.',
        )
    if not Path(out_path).is_file() or Path(out_path).stat().st_size <= 0:
        raise StageError(
            "reframe",
            f"FFmpeg did not produce a reframed file for {Path(src_path).name}.",
            hint="Re-run with --verbose to see the full FFmpeg command line.",
        )
    return {"frames": frame_index, "crop_frames": crop_frames, "blur_frames": blur_frames, "segments": segments}


# --------------------------------------------------------------------------- #
# Manifest helpers
# --------------------------------------------------------------------------- #
def _remove_quietly(path: Path) -> None:
    """Delete a file, ignoring errors (used for temp/stale files)."""
    try:
        Path(path).unlink()
    except OSError:
        pass


def _load_old_manifest(work_dir: Path) -> dict[str, Any]:
    """Read a previous ``reframes.json``; return an empty dict when unusable."""
    path = reframes_path(work_dir)
    if not path.is_file():
        return {}
    try:
        data = read_json(path)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _is_within(path: Path, parent: Path) -> bool:
    """True if ``path`` resolves to a location inside ``parent``."""
    try:
        Path(path).resolve().relative_to(Path(parent).resolve())
    except (ValueError, OSError):
        return False
    return True


def _can_reuse(entry: Mapping[str, Any] | None, item: Mapping[str, Any]) -> bool:
    """True if a previous reframe entry still matches the planned output."""
    if not entry:
        return False
    if entry.get("plan") != item["plan"]:
        return False
    if str(entry.get("path")) != str(item["relpath"]):
        return False
    out_path = Path(item["out_path"])
    try:
        size = out_path.stat().st_size
    except OSError:
        return False
    return size > 0 and size == entry.get("size_bytes")


def load_cuts(work_dir: Path) -> dict[str, Any]:
    """Read ``cuts.json`` written by the cut stage.

    Raises:
        StageError: If the manifest is missing or malformed.
    """
    path = cuts_path(work_dir)
    if not path.is_file():
        raise StageError(
            "reframe",
            f"No cut clips found in {work_dir} (missing cuts.json).",
            hint='Run the cut stage first: python main.py cut "<video>"  (or python main.py run "<url_or_file>").',
        )
    try:
        data = read_json(path)
    except (OSError, ValueError) as exc:
        raise StageError(
            "reframe",
            f"Could not read {path}: {exc}",
            hint='Re-run the cut stage to rebuild it: python main.py cut "<video>" --force',
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("clips"), list):
        raise StageError(
            "reframe",
            f"{path} is malformed (expected an object with a 'clips' list).",
            hint='Re-run the cut stage to rebuild it: python main.py cut "<video>" --force',
        )
    return data


def _build_plan(
    work_dir: Path,
    cut_clips: Sequence[Any],
    out_dir: Path,
    settings: Mapping[str, Any],
    detector_fp: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Validate the cut manifest entries and map them to reframed clip paths."""
    plan: list[dict[str, Any]] = []
    seen: set[int] = set()
    for position, clip in enumerate(cut_clips, start=1):
        if not isinstance(clip, Mapping):
            raise StageError("reframe", f"cuts.json entry #{position} is not an object.", hint="Re-run the cut stage.")
        try:
            index = int(clip.get("index") or position)
            relpath = str(clip["path"])
        except (KeyError, TypeError, ValueError) as exc:
            raise StageError(
                "reframe",
                f"cuts.json entry #{position} is malformed: {exc}",
                hint='Re-run the cut stage to rebuild cuts.json: python main.py cut "<video>" --force',
            ) from exc
        if index in seen:
            raise StageError(
                "reframe",
                f"Clip index {index} appears more than once in cuts.json.",
                hint='Re-run the cut stage to rebuild cuts.json: python main.py cut "<video>" --force',
            )
        seen.add(index)
        input_path = work_dir / relpath
        if not input_path.is_file():
            raise StageError(
                "reframe",
                f"Cut clip file is missing: {input_path}",
                hint='Re-run the cut stage: python main.py cut "<video>" (add --force to re-cut every clip).',
            )
        title = str(clip.get("title") or f"clip {index}")
        out_path = out_dir / reframed_filename(index)
        input_fp = file_signature(input_path)
        plan.append(
            {
                "index": index,
                "candidate_id": clip.get("candidate_id"),
                "title": title,
                "input_path": input_path,
                "out_path": out_path,
                "relpath": reframed_relpath(index),
                "plan": {
                    "candidate_id": clip.get("candidate_id"),
                    "title": title,
                    "input": input_fp,
                    "output": str(out_path),
                    "settings": dict(settings),
                    "detector": dict(detector_fp) if detector_fp is not None else None,
                },
            }
        )
    return plan


def _manifest_payload(
    *,
    video_id: str,
    video_title: str,
    settings: Mapping[str, Any],
    ordered: Sequence[Mapping[str, Any]],
    planned_count: int,
    reframed_count: int,
    reused_count: int,
    removed: Sequence[str],
    detector_available: bool,
) -> dict[str, Any]:
    """Build the ``reframes.json`` payload from the entries finished so far."""
    return {
        "video_id": video_id,
        "title": video_title,
        "created_at": now_iso(),
        "settings": dict(settings),
        "stats": {
            "clips": len(ordered),
            "planned": planned_count,
            "reframed": reframed_count,
            "reused": reused_count,
            "removed_stale": len(removed),
            "mode": settings["mode"],
            "detector": "yunet" if detector_available else "none",
        },
        "clips": list(ordered),
        "removed_stale": list(removed),
    }


# --------------------------------------------------------------------------- #
# Stage entry point
# --------------------------------------------------------------------------- #
def reframe(
    work_dir: Path,
    cfg: Config,
    *,
    force: bool = False,
    logger: logging.Logger | None = None,
    show_progress: bool = True,
) -> ReframeResult:
    """Reframe the cut clips to vertical 9:16 (``reframed/clip_NNN.mp4``).

    Args:
        work_dir: Per-video work directory (reads ``cuts.json`` and the cut
            clips; writes the reframed clips and ``reframes.json``).
        cfg: Loaded configuration.
        force: Reframe every clip even when a valid cached clip exists.
        logger: Optional logger.
        show_progress: Show a rich progress bar while encoding.

    Raises:
        StageError: On missing cut clips, invalid settings, a missing face
            detector in ``face_crop`` mode, or OpenCV/FFmpeg errors.
    """
    logger = logger or get_logger()
    work_dir = Path(work_dir)
    manifest = load_cuts(work_dir)
    cut_clips = manifest.get("clips") or []
    if not cut_clips:
        raise StageError(
            "reframe",
            "cuts.json contains no clips to reframe.",
            hint='Re-run the cut stage: python main.py cut "<video>"',
        )
    settings = reframe_settings(cfg)
    video_id = str(manifest.get("video_id") or work_dir.name)
    video_title = str(manifest.get("title") or video_id)
    out_dir = reframed_dir(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = load_detector(cfg, settings, logger=logger)
    if settings["mode"] in ("center_crop", "blur_bg"):
        detector_fp: Mapping[str, Any] | None = None
    elif detector is not None:
        detector_fp = getattr(detector, "fingerprint", None) or {"available": True}
    else:
        detector_fp = {"available": False}

    plan = _build_plan(work_dir, cut_clips, out_dir, settings, detector_fp)

    # -- reuse matching reframed clips from a previous run ------------------ #
    old = _load_old_manifest(work_dir)
    old_by_index: dict[int, dict[str, Any]] = {}
    if not force:
        for entry in old.get("clips") or []:
            if isinstance(entry, dict):
                try:
                    old_by_index[int(entry.get("index"))] = entry
                except (TypeError, ValueError):
                    continue

    entries: dict[int, dict[str, Any]] = {}
    to_run: list[dict[str, Any]] = []
    reused = 0
    for item in plan:
        old_entry = None if force else old_by_index.get(int(item["index"]))
        if _can_reuse(old_entry, item):
            entries[int(item["index"])] = dict(old_entry)  # type: ignore[arg-type]
            reused += 1
        else:
            to_run.append(item)

    path = reframes_path(work_dir)
    reframed_count = 0

    def _write_manifest(removed: Sequence[str] = ()) -> dict[str, Any]:
        ordered = [entries[int(item["index"])] for item in plan if int(item["index"]) in entries]
        payload = _manifest_payload(
            video_id=video_id,
            video_title=video_title,
            settings=settings,
            ordered=ordered,
            planned_count=len(plan),
            reframed_count=reframed_count,
            reused_count=reused,
            removed=removed,
            detector_available=detector_fp is not None and bool(detector_fp.get("available", True)),
        )
        write_json(path, payload)
        return payload

    def _reframe_one(item: Mapping[str, Any]) -> dict[str, Any]:
        src_path = Path(item["input_path"])
        out_path = Path(item["out_path"])
        probe = ffprobe_info(src_path, stage="reframe")
        width, height = probe.get("width"), probe.get("height")
        if not probe.get("has_video") or not width or not height:
            raise StageError(
                "reframe",
                f"Cut clip has no usable video stream: {src_path}",
                hint='Re-run the cut stage for this clip (python main.py cut "<video>" --force).',
            )
        fps = probe.get("fps")
        if not isinstance(fps, (int, float)) or isinstance(fps, bool) or not math.isfinite(float(fps)) or float(fps) <= 0:
            raise StageError(
                "reframe",
                f"Could not determine the frame rate of {src_path.name}.",
                hint='Re-run the cut stage for this clip (python main.py cut "<video>" --force).',
            )
        geometry = crop_geometry(int(width), int(height), int(settings["width"]), int(settings["height"]))
        samples: list[DetectionSample] = []
        if settings["mode"] in ("auto", "face_crop") and detector is not None:
            samples = scan_faces(src_path, detector, every=int(settings["face_detect_every"]))
            if not samples:
                raise StageError(
                    "reframe",
                    f"No video frames could be decoded from {src_path}.",
                    hint='Re-run the cut stage for this clip (python main.py cut "<video>" --force).',
                )
        motion = build_motion_path(
            samples,
            geometry=geometry,
            mode=str(settings["mode"]),
            alpha=float(settings["smoothing_alpha"]),
            grace_seconds=float(settings["no_face_grace_seconds"]),
            fps=float(fps),
        )
        if "crop_position" in settings:
            motion = fixed_crop(geometry, settings["crop_position"])
        part_path = out_path.with_name(out_path.stem + ".part" + out_path.suffix)
        try:
            encoded = encode_reframed(
                src_path,
                part_path,
                path=motion,
                settings=settings,
                fps=float(fps),
                duration=probe.get("duration"),
            )
            if not part_path.is_file() or part_path.stat().st_size <= 0:
                raise StageError(
                    "reframe",
                    f"FFmpeg did not produce a file for clip {item['index']} ({out_path.name}).",
                    hint="Re-run with --verbose to see the full FFmpeg command line.",
                )
            os.replace(part_path, out_path)
        except BaseException:
            _remove_quietly(part_path)
            raise
        out_probe = ffprobe_info(out_path, stage="reframe")
        probed_duration = out_probe.get("duration")
        return {
            "index": item["index"],
            "candidate_id": item["candidate_id"],
            "title": item["title"],
            "path": item["relpath"],
            "source": item["plan"]["input"],
            "source_width": int(width),
            "source_height": int(height),
            "width": out_probe.get("width"),
            "height": out_probe.get("height"),
            "duration": round(float(probed_duration), 3) if probed_duration is not None else None,
            "fps": round(float(out_probe.get("fps") or fps), 3),
            "size_bytes": out_path.stat().st_size,
            "video_codec": out_probe.get("video_codec"),
            "audio_codec": out_probe.get("audio_codec"),
            "reframe": {
                "frames": int(encoded.get("frames") or 0),
                "samples": len(samples),
                "faces_found": sum(1 for s in samples if s.face is not None),
                "crop_frames": int(encoded.get("crop_frames") or 0),
                "blur_frames": int(encoded.get("blur_frames") or 0),
                "segments": list(encoded.get("segments") or []),
            },
            "reframed_at": now_iso(),
            "plan": dict(item["plan"]),
        }

    def _run_item(item: Mapping[str, Any]) -> None:
        nonlocal reframed_count
        entry = _reframe_one(item)
        entries[int(item["index"])] = entry
        reframed_count += 1
        _write_manifest()

    # -- reframe the pending clips (persist after every clip for resumability) #
    if to_run:
        progress = Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            transient=True,
        )

        def _run_pending(task_id: Any) -> None:
            for index, item in enumerate(to_run):
                try:
                    with clip_progress(index, len(to_run)):
                        _run_item(item)
                finally:
                    if task_id is not None:
                        progress.advance(task_id, 1.0)

        if show_progress:
            with progress:
                task_id = progress.add_task("Reframing clips", total=float(len(to_run)))
                _run_pending(task_id)
        else:
            _run_pending(None)

    # -- remove reframed files from previous runs that are no longer wanted -- #
    outputs = [Path(item["out_path"]) for item in plan]
    current = {str(out.resolve()).lower() for out in outputs}
    removed: list[str] = []
    for old_entry in old.get("clips") or []:
        if not isinstance(old_entry, dict) or not old_entry.get("path"):
            continue
        old_path = work_dir / str(old_entry["path"])
        if str(old_path.resolve()).lower() in current:
            continue
        if old_path.suffix.lower() != ".mp4" or not old_path.is_file():
            continue
        if not _is_within(old_path, out_dir):
            continue
        _remove_quietly(old_path)
        removed.append(str(old_path))

    payload = _write_manifest(removed)
    logger.info(
        "Reframe done: %d clip(s) (%d new, %d reused, mode %s, detector %s) -> %s",
        len(payload["clips"]),
        reframed_count,
        reused,
        payload["stats"]["mode"],
        payload["stats"]["detector"],
        out_dir,
    )
    return ReframeResult(
        payload,
        path,
        outputs=outputs,
        reframed_dir=out_dir,
        reframed=reframed_count,
        reused=reused,
        removed=len(removed),
    )
