"""Composable YAML configuration loader with deep merge and env expansion."""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict recursively merging ``override`` onto ``base``."""
    merged: dict[str, Any] = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _expand_env_vars(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_VAR_PATTERN.sub(
            lambda m: os.environ.get(m.group(1), m.group(0)),
            value,
        )
    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars(item) for item in value]
    return value


def _load_recursive(config_path: Path, active_stack: set[Path]) -> dict[str, Any]:
    resolved = config_path.resolve()
    if resolved in active_stack:
        raise ValueError(f"Circular config defaults detected: {resolved}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as fh:
        try:
            raw = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML syntax in {resolved}: {exc}") from exc

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {resolved}")

    next_stack = active_stack | {resolved}
    defaults = raw.get("defaults", [])
    if defaults is None:
        defaults = []
    if not isinstance(defaults, list):
        raise ValueError(f"'defaults' in {resolved} must be a list of relative config paths")

    merged: dict[str, Any] = {}
    for rel_default in defaults:
        if not isinstance(rel_default, str):
            raise ValueError(f"Each entry in 'defaults' must be a string path: {resolved}")
        default_path = resolved.parent / rel_default
        merged = deep_merge(merged, _load_recursive(default_path, next_stack))

    current_override = {k: v for k, v in raw.items() if k != "defaults"}
    return deep_merge(merged, current_override)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file, resolving relative ``defaults`` and ``${ENV_VAR}`` values."""
    merged = _load_recursive(Path(path), active_stack=set())
    return _expand_env_vars(merged)
