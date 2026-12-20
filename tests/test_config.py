"""Unit tests for reelcutter.config (defaults, merging, overrides)."""

from __future__ import annotations

from pathlib import Path

import pytest

from reelcutter.config import DEFAULTS, Config, deep_merge, load_config
from reelcutter.utils import StageError


class TestDeepMerge:
    def test_merges_nested_mappings_without_mutating_inputs(self) -> None:
        base = {"a": {"x": 1, "y": 2}, "b": 3}
        override = {"a": {"y": 20, "z": 30}}
        merged = deep_merge(base, override)
        assert merged == {"a": {"x": 1, "y": 20, "z": 30}, "b": 3}
        assert base["a"]["y"] == 2

    def test_scalars_lists_and_none_replace(self) -> None:
        merged = deep_merge({"a": {"x": 1}, "lst": [1, 2]}, {"a": None, "lst": [3]})
        assert merged == {"a": None, "lst": [3]}

    def test_none_override_returns_copy(self) -> None:
        base = {"a": {"x": 1}}
        merged = deep_merge(base, None)
        merged["a"]["x"] = 99
        assert base["a"]["x"] == 1


class TestConfig:
    def test_dotted_get_and_null_default(self) -> None:
        cfg = Config({"transcribe": {"model": "small", "language": None}}, Path.cwd())
        assert cfg.get("transcribe.model") == "small"
        assert cfg.get("transcribe.language", "auto") == "auto"
        assert cfg.get("missing.key", 42) == 42

    def test_set_creates_intermediate_mappings(self) -> None:
        cfg = Config({}, Path.cwd())
        cfg.set("scoring.weights.llm", 0.7)
        assert cfg.get("scoring.weights.llm") == 0.7

    def test_apply_overrides_ignores_none(self) -> None:
        cfg = Config({"transcribe": {"model": "small"}}, Path.cwd())
        cfg.apply_overrides({"transcribe.model": None, "transcribe.language": "ar", "scoring.max_clips": 3})
        assert cfg.get("transcribe.model") == "small"
        assert cfg.get("transcribe.language") == "ar"
        assert cfg.get("scoring.max_clips") == 3

    def test_work_and_output_dirs_resolve_against_project_root(self, tmp_path: Path) -> None:
        cfg = Config({"paths": {"work_dir": "cache/w", "output_dir": str(tmp_path / "abs_out")}}, tmp_path)
        assert cfg.work_dir == tmp_path / "cache" / "w"
        assert cfg.output_dir == tmp_path / "abs_out"
        assert cfg.work_dir.is_absolute()


class TestLoadConfig:
    def test_defaults_work_without_config_file(self, tmp_path: Path) -> None:
        cfg = load_config(project_root=tmp_path)
        assert cfg.get("transcribe.model") == "small"
        assert cfg.get("scoring.llm_model") == "gemma4:e2b-it-q4_K_M"
        assert cfg.get("scoring.weights.audio") == 0.2
        assert cfg.work_dir == tmp_path / "work"

    def test_precedence_defaults_project_custom_cli(self, tmp_path: Path) -> None:
        (tmp_path / "config.yaml").write_text(
            "transcribe:\n  model: medium\nscoring:\n  max_clips: 5\n", encoding="utf-8"
        )
        custom = tmp_path / "custom.yaml"
        custom.write_text("scoring:\n  max_clips: 3\n  llm_model: qwen3.5:latest\n", encoding="utf-8")
        cfg = load_config(custom, project_root=tmp_path, overrides={"scoring.max_clips": 2, "transcribe.model": None})
        assert cfg.get("transcribe.model") == "medium"  # from config.yaml
        assert cfg.get("scoring.llm_model") == "qwen3.5:latest"  # from custom file
        assert cfg.get("scoring.max_clips") == 2  # CLI wins
        assert "CLI overrides" in cfg.sources

    def test_project_and_custom_same_file_are_not_double_counted(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("scoring:\n  max_clips: 4\n", encoding="utf-8")
        cfg = load_config(cfg_file, project_root=tmp_path)
        assert cfg.get("scoring.max_clips") == 4
        assert sum("config.yaml" in source for source in cfg.sources) == 1

    def test_missing_custom_file_raises_stage_error(self, tmp_path: Path) -> None:
        with pytest.raises(StageError) as info:
            load_config(tmp_path / "nope.yaml", project_root=tmp_path)
        assert info.value.stage == "config"

    def test_invalid_yaml_raises_stage_error(self, tmp_path: Path) -> None:
        (tmp_path / "config.yaml").write_text("scoring: [unclosed\n", encoding="utf-8")
        with pytest.raises(StageError) as info:
            load_config(project_root=tmp_path)
        assert "YAML" in info.value.message

    def test_non_mapping_yaml_raises(self, tmp_path: Path) -> None:
        (tmp_path / "config.yaml").write_text("- just\n- a list\n", encoding="utf-8")
        with pytest.raises(StageError):
            load_config(project_root=tmp_path)

    def test_project_config_matches_defaults_keys(self) -> None:
        project = Path(__file__).resolve().parent.parent
        cfg = load_config(project_root=project)
        for section, values in DEFAULTS.items():
            assert section in cfg.to_dict()
            for key in values:
                assert key in cfg.section(section), f"{section}.{key} missing from config.yaml"
