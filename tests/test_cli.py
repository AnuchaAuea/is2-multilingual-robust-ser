from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "module_name",
    [
        "ser.data",
        "ser.audio",
        "ser.models",
        "ser.models.baselines",
        "ser.models.proposed",
        "ser.training",
        "ser.evaluation",
    ],
)
def test_domain_subpackages_importable(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module.__doc__


@pytest.mark.parametrize(
    "script_rel",
    [
        "scripts/prepare_manifests.py",
        "scripts/build_corrupted_eval.py",
        "scripts/train.py",
        "scripts/evaluate.py",
    ],
)
def test_all_scripts_help_succeeds(script_rel: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / script_rel), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--config" in proc.stdout


def test_train_dry_run_resolves_debug_config() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/train.py"),
            "--config",
            str(REPO_ROOT / "configs/experiments/debug_local.yaml"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["experiment"]["name"] == "debug_local"
    assert payload["audio"]["sample_rate"] == 16000


def test_train_missing_config_exits_nonzero() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/train.py"),
            "--config",
            str(REPO_ROOT / "configs/does_not_exist.yaml"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Config file not found" in proc.stderr
