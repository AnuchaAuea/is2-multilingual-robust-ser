#!/usr/bin/env python3
"""Evaluate a trained SER model using balanced metrics across languages and conditions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ser.evaluation import (
    evaluate_checkpoint,
    evaluate_multitask_predictions,
    read_predictions_csv,
    render_markdown_report,
)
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
        help="Local path or Hugging Face Hub spec (repo_id:path/to/best.pt) to evaluate.",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional override for evaluation manifest CSV (defaults to eval_conditions.csv).",
    )
    parser.add_argument(
        "--predictions-csv",
        default=None,
        help="Offline re-scoring mode: compute metrics & reports from an existing predictions CSV.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write predictions.csv, eval_report.json, and eval_report.md.",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=1,
        help="Crops averaged per long clip (1 = center crop only, as in the Model 1 reports).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on evaluated utterances for quick smoke tests.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, set seed, print resolved configuration, and exit.",
    )
    return parser.parse_args(argv)


def _print_headline(report: dict[str, object], out_dir: Path) -> None:
    oe = report["overall_emotion"]  # type: ignore[index]
    ol = report["overall_language"]  # type: ignore[index]
    rob = report.get("robustness_summary") or {}  # type: ignore[union-attr]
    print(
        f"Overall Emotion: UAR={oe['uar'] * 100:.2f}% | "
        f"Macro-F1={oe['macro_f1'] * 100:.2f}% | WA={oe['wa'] * 100:.2f}%"
    )
    print(f"Overall Language: Acc={ol['wa'] * 100:.2f}% | Macro-F1={ol['macro_f1'] * 100:.2f}%")
    if rob.get("clean_uar") is not None and rob.get("mean_corrupted_uar") is not None:
        print(
            f"Robustness: Clean UAR={rob['clean_uar'] * 100:.2f}% -> "
            f"Mean Corrupted UAR={rob['mean_corrupted_uar'] * 100:.2f}% "
            f"(rel drop {rob['relative_drop_pct']:.2f}%)"
        )
    print(f"Reports written to: {out_dir}")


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

    exp_name = str((cfg.get("experiment") or {}).get("name") or "model1_eval")
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("experiments/proposed") / exp_name / "eval"
    )

    if args.predictions_csv:
        pred_path = Path(args.predictions_csv)
        if not pred_path.is_file():
            print(f"Error: Predictions CSV not found: {pred_path}", file=sys.stderr)
            return 1
        data_cfg = cfg.get("data") or {}
        emotion_labels = [str(x) for x in (cfg.get("labels") or [])]
        language_labels = [str(x) for x in (data_cfg.get("languages") or [])]
        preds = read_predictions_csv(pred_path)
        if args.max_samples is not None and args.max_samples > 0:
            preds = preds[: args.max_samples]
        try:
            report = evaluate_multitask_predictions(
                predictions=preds,
                emotion_labels=emotion_labels,
                language_labels=language_labels,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "eval_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out_dir / "eval_report.md").write_text(
            render_markdown_report(report, title=f"Evaluation Report — {exp_name}"),
            encoding="utf-8",
        )
        _print_headline(report, out_dir)
        return 0

    if not args.checkpoint:
        print(
            "Error: Provide either --checkpoint <path> (for GPU inference) "
            "or --predictions-csv <path> (for offline re-scoring).",
            file=sys.stderr,
        )
        return 1

    try:
        report = evaluate_checkpoint(
            cfg=cfg,
            checkpoint=args.checkpoint,
            manifest_path=args.manifest,
            output_dir=out_dir,
            max_samples=args.max_samples,
            max_windows=args.max_windows,
        )
    except (ImportError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _print_headline(report, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
