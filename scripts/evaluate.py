#!/usr/bin/env python3
"""Evaluate a trained SER model using balanced metrics across languages and conditions."""

from __future__ import annotations

import argparse
import json
import sys

from ser.utils import load_config, set_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained SER model across languages and acoustic/telephony conditions."
        )
    )
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional local path or Hugging Face Hub model revision to evaluate.",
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
        "Evaluation pipeline is not implemented yet. "
        "Implement UAR, Macro-F1, WA, and per-condition reporting in src/ser/evaluation/.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
