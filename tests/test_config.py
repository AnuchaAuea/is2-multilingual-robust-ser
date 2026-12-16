from pathlib import Path

import pytest

from ser.utils.config import deep_merge, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_deep_merge_preserves_nested_siblings() -> None:
    base = {"a": {"x": 1, "y": 2}, "keep": True}
    override = {"a": {"y": 9}}

    merged = deep_merge(base, override)

    assert merged == {"a": {"x": 1, "y": 9}, "keep": True}
    assert base == {"a": {"x": 1, "y": 2}, "keep": True}
    assert override == {"a": {"y": 9}}


def test_load_experiment_configs() -> None:
    debug_cfg = load_config(REPO_ROOT / "configs/experiments/debug_local.yaml")
    baseline_cfg = load_config(REPO_ROOT / "configs/experiments/baseline.yaml")
    proposed_cfg = load_config(REPO_ROOT / "configs/experiments/proposed.yaml")

    for cfg in (debug_cfg, baseline_cfg, proposed_cfg):
        assert "defaults" not in cfg
        assert cfg["audio"]["sample_rate"] == 16000
        assert cfg["audio"]["mono"] is True
        assert cfg["evaluation"]["metrics"] == ["uar", "macro_f1", "wa"]

    assert debug_cfg["experiment"]["name"] == "debug_local"
    assert debug_cfg["tracking"]["backend"] == "none"
    assert debug_cfg["tracking"]["project"] == "is2-multilingual-ser"

    assert baseline_cfg["tracking"]["backend"] == "trackio"
    assert baseline_cfg["tracking"]["private"] is True
    assert proposed_cfg["tracking"]["backend"] == "trackio"
    assert proposed_cfg["tracking"]["private"] is True


def test_load_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_load_config_circular_defaults_raises(tmp_path: Path) -> None:
    a_path = tmp_path / "a.yaml"
    b_path = tmp_path / "b.yaml"
    a_path.write_text("defaults:\n  - b.yaml\nval: 1\n", encoding="utf-8")
    b_path.write_text("defaults:\n  - a.yaml\nval: 2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="[Cc]ircular"):
        load_config(a_path)


def test_load_config_non_mapping_root_raises(tmp_path: Path) -> None:
    list_cfg = tmp_path / "list.yaml"
    list_cfg.write_text("- item1\n- item2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="mapping"):
        load_config(list_cfg)


def test_load_config_invalid_yaml_syntax_raises_value_error(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "broken.yaml"
    bad_cfg.write_text("project:\n  seed: [1, 2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid YAML"):
        load_config(bad_cfg)


def test_load_config_env_expansion(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SER_TRACKIO_SPACE_ID", "user/space")
    monkeypatch.delenv("HF_NAMESPACE", raising=False)

    cfg = load_config(REPO_ROOT / "configs/experiments/baseline.yaml")

    assert cfg["tracking"]["space_id"] == "user/space"
    assert cfg["hub"]["namespace"] == "${HF_NAMESPACE}"
