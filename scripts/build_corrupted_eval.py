#!/usr/bin/env python3
"""Generate deterministic noise, reverb, and telephony corrupted evaluation sets."""

from __future__ import annotations

import argparse
import json
import sys

from ser.utils import load_config, set_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build deterministic corrupted test sets across SNR, RIR, and telephony conditions."
        )
    )
    parser.add_argument(
        "--config", required=True, help="Path to YAML experiment or augmentation config."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, set seed, print resolved configuration, and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    project_cfg = cfg.get("project") or {}
    seed = int(project_cfg.get("seed", 42))
    set_seed(seed)

    if args.dry_run:
        print(json.dumps(cfg, indent=2, sort_keys=True))
        return 0

    print(
        "Corrupted evaluation set builder is not implemented yet. "
        "Add deterministic noise/RIR/telephony transforms in src/ser/audio/.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
