"""Configuration loading and merging.

Precedence (lowest to highest):

1. Built-in :data:`DEFAULTS` (so the tool works even without a ``config.yaml``)
2. ``config.yaml`` next to ``main.py``
3. A file passed with ``--config``
4. CLI flags (applied through :meth:`Config.apply_overrides` with dotted keys)

Null values in CLI overrides are ignored so "flag not given" never clobbers
the configured value.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import yaml

from .utils import StageError

#: Project root = the folder that contains ``main.py`` and ``config.yaml``.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Built-in defaults. Keep in sync with ``config.yaml``.
DEFAULTS: dict[str, Any] = {
    "paths": {
        "work_dir": "work",
        "output_dir": "output",
    },
    "download": {
        "format": None,
        "max_height": 1080,
        "cookies_from_browser": None,
        "cookies_file": None,
    },
    "transcribe": {
        "model": "small",
        "language": None,
        "device": "cuda",
        "compute_type": "int8_float16",
        "cpu_compute_type": "int8",
        "beam_size": 5,
        "vad_filter": True,
        "cpu_threads": 0,
        "download_root": None,
    },
    "segments": {
        "min_len": 30,
        "max_len": 90,
        "target_len": 60,
        "stride": 10,
        "pause_threshold": 0.7,
    },
    "scoring": {
        "llm_model": "gemma4:e2b-it-q4_K_M",
        "ollama_url": "http://localhost:11434",
        "max_llm_candidates": 60,
        "llm_temperature": 0.1,
        "llm_timeout": 180,
        "llm_max_retries": 2,
        "llm_num_ctx": 4096,
        "llm_max_tokens": 220,
        "min_speech_density": 0.35,
        "max_title_words": 8,
        "max_clips": 8,
        "min_score": 0.45,
        "min_gap_seconds": 60,
        "weights": {"llm": 0.5, "heatmap": 0.3, "audio": 0.2},
        "llm_weights": {
            "hook": 0.35,
            "standalone": 0.25,
            "emotion_or_value": 0.25,
            "ending": 0.15,
        },
    },
    "review": {
        "enabled": True,
    },
    "cut": {
        "preset": "veryfast",
        "crf": 16,
        "audio_bitrate": "192k",
    },
    "reframe": {
        "crop_position": None,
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
    },
    "captions": {
        "preset": "custom",
        "enabled": True,
        "font": "Arial",
        "arabic_font": "Segoe UI",
        "font_size": 72,
        "words_per_line": 3,
        "max_line_chars": 24,
        "primary_color": "&H00FFFFFF",
        "highlight_color": "&H0000D7FF",
        "outline_color": "&H00000000",
        "outline": 5,
        "shadow": 0,
        "margin_v": 360,
        "margin_h": 70,
        "uppercase": False,
    },
    "render": {
        "encoder": "auto",
        "nvenc_preset": "p5",
        "nvenc_cq": 23,
        "x264_preset": "veryfast",
        "x264_crf": 21,
        "audio_bitrate": "128k",
        "hook_overlay": False,
        "hook_font_size": None,
        "hook_seconds": 2.5,
        "pad_start": 0.2,
        "pad_end": 0.2,
    },
}


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any] | None) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` and return a new dict.

    Mappings are merged key by key; every other value (including lists and
    ``None``) replaces the base value.
    """
    result: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in (override or {}).items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _read_yaml_file(path: Path) -> dict[str, Any]:
    """Read a YAML file and make sure it contains a mapping."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise StageError(
            "config",
            f"Could not parse YAML in {path}: {exc}",
            hint="Fix the YAML syntax (indentation, colons) and run the command again.",
        ) from exc
    except OSError as exc:
        raise StageError("config", f"Could not read config file {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise StageError("config", f"Config file {path} must contain a YAML mapping (key: value pairs).")
    return dict(data)


class Config:
    """Loaded configuration with dotted-key access and path helpers."""

    def __init__(self, data: Mapping[str, Any], project_root: Path, sources: list[str] | None = None) -> None:
        self._data: dict[str, Any] = copy.deepcopy(dict(data))
        self.project_root = Path(project_root).resolve()
        self.sources: list[str] = list(sources or [])

    # -- access ----------------------------------------------------------- #
    def get(self, key: str, default: Any = None) -> Any:
        """Return the value at a dotted key (e.g. ``"transcribe.model"``).

        Missing keys and explicit ``null`` values return ``default``.
        """
        node: Any = self._data
        for part in key.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return default if node is None else node

    def set(self, key: str, value: Any) -> None:
        """Set the value at a dotted key, creating intermediate mappings."""
        parts = key.split(".")
        node = self._data
        for part in parts[:-1]:
            nxt = node.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                node[part] = nxt
            node = nxt
        node[parts[-1]] = value

    def apply_overrides(self, overrides: Mapping[str, Any] | None) -> "Config":
        """Apply dotted-key overrides; ``None`` values are ignored. Returns self."""
        for key, value in (overrides or {}).items():
            if value is not None:
                self.set(key, value)
        return self

    def section(self, name: str) -> dict[str, Any]:
        """Return a deep copy of a top-level section."""
        value = self._data.get(name)
        return copy.deepcopy(value) if isinstance(value, Mapping) else {}

    def to_dict(self) -> dict[str, Any]:
        """Return a deep copy of the whole configuration."""
        return copy.deepcopy(self._data)

    # -- paths ------------------------------------------------------------ #
    def resolve_dir(self, value: str | Path) -> Path:
        """Resolve a configured directory relative to the project root."""
        path = Path(value).expanduser()
        return path if path.is_absolute() else (self.project_root / path)

    @property
    def work_dir(self) -> Path:
        """Absolute path of the per-video cache directory."""
        return self.resolve_dir(self.get("paths.work_dir", "work"))

    @property
    def output_dir(self) -> Path:
        """Absolute path of the final reels directory."""
        return self.resolve_dir(self.get("paths.output_dir", "output"))


def load_config(
    config_path: str | Path | None = None,
    *,
    project_root: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Load the effective configuration.

    Args:
        config_path: Optional extra YAML file (``--config``). Must exist.
        project_root: Folder that contains ``config.yaml`` and ``main.py``.
            Defaults to the folder above the ``reelcutter`` package.
        overrides: Dotted-key overrides (usually from CLI flags).

    Raises:
        StageError: On unreadable or invalid YAML, or a missing ``--config`` file.
    """
    root = Path(project_root).resolve() if project_root else PROJECT_ROOT
    data = deep_merge({}, DEFAULTS)
    sources = ["built-in defaults"]

    default_file = (root / "config.yaml").resolve()
    seen: set[Path] = set()
    if default_file.is_file():
        data = deep_merge(data, _read_yaml_file(default_file))
        sources.append(str(default_file))
        seen.add(default_file)

    if config_path is not None:
        custom = Path(config_path).expanduser()
        if not custom.is_absolute():
            custom = (Path.cwd() / custom).resolve()
        else:
            custom = custom.resolve()
        if not custom.is_file():
            raise StageError(
                "config",
                f"Config file not found: {custom}",
                hint="Check the --config path, or omit it to use the config.yaml next to main.py.",
            )
        if custom not in seen:
            data = deep_merge(data, _read_yaml_file(custom))
            sources.append(str(custom))

    cfg = Config(data, root, sources)
    cfg.apply_overrides(overrides)
    if overrides:
        cfg.sources.append("CLI overrides")
    return cfg
