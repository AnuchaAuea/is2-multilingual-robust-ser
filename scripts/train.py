#!/usr/bin/env python3
"""Train a baseline or proposed multilingual robust SER model from a YAML config."""

from __future__ import annotations

import argparse
import json
import sys

from ser.training import MultiTaskTrainer
from ser.utils import create_tracker, load_config, set_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a baseline or proposed multilingual robust SER model."
    )
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional directory to write best.pt and train_history.json.",
    )
    parser.add_argument(
        "--target-language",
        default=None,
        help="Train a Model 2 expert for this language (overrides training.target_language).",
    )
    parser.add_argument(
        "--init-checkpoint",
        default=None,
        help="Warm start from a local .pt or repo_id:path/to/best.pt.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on train/val samples for rapid smoke testing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and tracker settings, set seed, print resolved config, and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_config(args.config)
        for section in ("experiment", "training"):
            cfg[section] = cfg.get(section) or {}
        experiment_cfg = cfg["experiment"]
        if args.target_language:
            cfg["training"]["target_language"] = args.target_language
            base_name = experiment_cfg.get("name", "model2_ser")
            experiment_cfg["name"] = f"{base_name}_{args.target_language}"
        if args.init_checkpoint:
            cfg["training"]["init_checkpoint"] = args.init_checkpoint
        run_name = str(experiment_cfg.get("name") or "unnamed_run")
        create_tracker(cfg.get("tracking"), run_name=run_name)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    project_cfg = cfg.get("project") or {}
    seed = int(project_cfg.get("seed", 42))
    set_seed(seed)

    if args.dry_run:
        print(json.dumps(cfg, indent=2, sort_keys=True))
        return 0

    # A config that lists these keys as null (the per-language expert) needs them from the CLI;
    # training on without them would silently produce a different model.
    for key in ("target_language", "init_checkpoint"):
        if key in cfg["training"] and not cfg["training"][key]:
            print(f"Error: this config requires --{key.replace('_', '-')}", file=sys.stderr)
            return 1

    trainer = MultiTaskTrainer(
        cfg=cfg,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
    )
    try:
        summary = trainer.fit()
    except (ImportError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Training complete ({summary['run_name']}): "
        f"best_epoch={summary['best_epoch']}, "
        f"best_{summary['monitor']}={summary['best_score']:.4f}, "
        f"checkpoint={summary['checkpoint_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
