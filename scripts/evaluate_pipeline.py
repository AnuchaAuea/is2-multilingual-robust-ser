#!/usr/bin/env python3
"""Evaluate the Model 2 pipeline (language ID -> per-language emotion expert)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ser.data import expand_validation_rows, read_eval_manifest_rows
from ser.evaluation.pipeline import PipelineScores, score_pipeline, write_pipeline_report
from ser.evaluation.runner import build_eval_dataset
from ser.utils import load_config, set_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Local folder or repo_id:folder holding model2_lid/best.pt and "
        "model2_ser_<lang>/best.pt.",
    )
    parser.add_argument(
        "--scores-dir",
        default=None,
        help="Offline mode: rebuild reports from saved val_scores.npz and test_scores.npz.",
    )
    parser.add_argument("--output-dir", default="experiments/proposed/model2_pipeline/eval")
    parser.add_argument(
        "--max-windows", type=int, default=5, help="Crops averaged per long clip (odd number)."
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Cap rows for smoke tests.")
    parser.add_argument("--dry-run", action="store_true", help="Print the config and exit.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_config(args.config)
        seed = int((cfg.get("project") or {}).get("seed", 42))
        set_seed(seed)
        if args.dry_run:
            print(json.dumps(cfg, indent=2, sort_keys=True))
            return 0

        out_dir = Path(args.output_dir)
        efficiency = {}
        if args.scores_dir:
            scores_dir = Path(args.scores_dir)
            val = PipelineScores.load(scores_dir / "val_scores.npz")
            test = PipelineScores.load(scores_dir / "test_scores.npz")
            if (scores_dir / "efficiency.json").is_file():
                efficiency = json.loads((scores_dir / "efficiency.json").read_text("utf-8"))
        elif args.models_dir:
            val, test, efficiency = _score(cfg, args, seed, out_dir)
        else:
            print("Error: Provide --models-dir or --scores-dir.", file=sys.stderr)
            return 1
        report = write_pipeline_report(val, test, out_dir, efficiency=efficiency)
    except (ImportError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for row in report["routing_comparison"]:
        print(
            f"{row['windows']:>6}/{row['routing']:<6} UAR={row['emotion_uar'] * 100:.2f}% "
            f"LangAcc={row['language_acc'] * 100:.2f}%{'  <- selected' if row['selected'] else ''}"
        )
    print(f"Reports written to: {out_dir}")
    return 0


def _score(
    cfg: dict, args: argparse.Namespace, seed: int, out_dir: Path
) -> tuple[PipelineScores, PipelineScores, dict]:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            'Scoring checkpoints requires `torch`. Install with: pip install -e ".[ml,hf]" '
            "(or use --scores-dir to rebuild reports on the Mac)."
        ) from exc
    from ser.evaluation.inference import resolve_device

    manifest_dir = Path(cfg["data"]["manifest_dir"])
    val_rows = read_eval_manifest_rows(manifest_dir / "val.csv")[: args.max_samples]
    conditions = (cfg.get("training") or {}).get("val_conditions") or []
    labels = ([str(x) for x in cfg["labels"]], [str(x) for x in cfg["data"]["languages"]])
    datasets = {
        "val": build_eval_dataset(
            cfg,
            manifest_dir / "val.csv",
            *labels,
            rows=expand_validation_rows(val_rows, conditions, base_seed=seed),
            condition_assets="train",
        ),
        "test": build_eval_dataset(cfg, manifest_dir / "eval_conditions.csv", *labels),
    }
    datasets["test"].rows = datasets["test"].rows[: args.max_samples]
    for dataset in datasets.values():
        dataset.preload_hf_datasets()

    device = resolve_device(torch, str((cfg.get("runtime") or {}).get("device", "auto")))
    scores, efficiency = score_pipeline(
        cfg,
        lid_checkpoint=f"{args.models_dir}/model2_lid/best.pt",
        expert_checkpoints={
            lang: f"{args.models_dir}/model2_ser_{lang}/best.pt" for lang in labels[1]
        },
        datasets=datasets,
        device=device,
        max_windows=args.max_windows,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, item in scores.items():
        item.save(out_dir / f"{name}_scores.npz")
    (out_dir / "efficiency.json").write_text(json.dumps(efficiency, indent=2), encoding="utf-8")
    return scores["val"], scores["test"], efficiency


if __name__ == "__main__":
    raise SystemExit(main())
