#!/usr/bin/env python3
"""Prepare speaker-disjoint multilingual manifests from speech corpora metadata."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from ser.data import (
    assign_speaker_disjoint_splits,
    build_summary,
    cap_neutral_records,
    fetch_corpus_rows,
    harmonize_corpus_rows,
    resolve_hf_token,
    validate_speaker_disjoint,
    write_manifest_csv,
)
from ser.utils import load_config, set_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standardize multilingual SER corpora into speaker-disjoint manifests."
    )
    parser.add_argument("--config", required=True, help="Path to YAML experiment or data config.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional override for output manifest directory (defaults to data.manifest_dir).",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Ignore cached Hugging Face metadata JSONL files and re-fetch from API.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, set seed, print resolved configuration, and exit.",
    )
    return parser.parse_args(argv)


def _format_summary_table(summary: dict[str, Any], labels: list[str]) -> str:
    header_cols = ["Lang", "Total", "Spk", *labels, "Train/Val/Test"]
    rows: list[list[str]] = [header_cols]
    for lang, info in sorted((summary.get("by_language") or {}).items()):
        emos = info.get("emotions", {})
        splits = info.get("splits", {})
        split_str = "/".join(
            str(sum(splits.get(sp, {}).values())) for sp in ("train", "val", "test")
        )
        rows.append(
            [
                lang,
                str(info.get("total", 0)),
                str(info.get("unique_speakers", 0)),
                *[str(emos.get(lbl, 0)) for lbl in labels],
                split_str,
            ]
        )

    widths = [max(len(r[i]) for r in rows) for i in range(len(header_cols))]
    lines = [
        " | ".join(rows[0][i].ljust(widths[i]) for i in range(len(widths))),
        "-+-".join("-" * w for w in widths),
    ]
    for r in rows[1:]:
        lines.append(" | ".join(r[i].ljust(widths[i]) for i in range(len(widths))))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config).resolve()
    try:
        cfg = load_config(config_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    project_cfg = cfg.get("project") or {}
    seed = int(project_cfg.get("seed", 42))
    set_seed(seed)

    if args.dry_run:
        print(json.dumps(cfg, indent=2, sort_keys=True))
        return 0

    data_cfg = cfg.get("data") or {}
    corpora = data_cfg.get("corpora") or []
    if not corpora:
        print("Error: No corpora defined under 'data.corpora' in config.", file=sys.stderr)
        return 1

    canonical_labels = [str(lbl).strip().lower() for lbl in (cfg.get("labels") or [])]
    if not canonical_labels:
        print(
            "Error: No canonical emotion labels defined under 'labels' in config.",
            file=sys.stderr,
        )
        return 1

    output_dir = Path(args.output_dir or data_cfg.get("manifest_dir", "data/manifests"))
    cache_dir = Path(data_cfg.get("cache_dir", "data/manifests/.cache"))
    token = resolve_hf_token()

    all_records = []
    drop_stats_by_corpus: dict[str, dict[str, int]] = {}

    try:
        for corpus_cfg in corpora:
            cname = str(corpus_cfg["name"])
            raw_rows, from_cache = fetch_corpus_rows(
                corpus_cfg=corpus_cfg,
                cache_dir=cache_dir,
                refresh_cache=args.refresh_cache,
                token=token,
                base_dir=config_path.parent,
            )
            recs, drops = harmonize_corpus_rows(
                rows=raw_rows,
                corpus_cfg=corpus_cfg,
                canonical_labels=canonical_labels,
            )
            source_note = "cache" if from_cache else "fetched"
            print(
                f"[{cname}] raw={len(raw_rows)} ({source_note}) -> "
                f"kept={len(recs)}, dropped={sum(drops.values())}"
            )
            all_records.extend(recs)
            drop_stats_by_corpus[cname] = dict(sorted(drops.items()))

        if not all_records:
            print("Error: Zero records remained after label harmonization.", file=sys.stderr)
            return 1

        neutral_cap_ratio = data_cfg.get("neutral_cap_ratio")
        capped_records, cap_stats = cap_neutral_records(
            records=all_records,
            max_ratio=float(neutral_cap_ratio) if neutral_cap_ratio is not None else None,
            seed=seed,
        )

        split_ratios = data_cfg.get("split_ratios")
        split_records = assign_speaker_disjoint_splits(
            records=capped_records,
            split_ratios=split_ratios,
            seed=seed,
        )
        validate_speaker_disjoint(split_records)
    except (FileNotFoundError, RuntimeError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    write_manifest_csv(output_dir / "all.csv", split_records)
    for split_name in ("train", "val", "test"):
        subset = [r for r in split_records if r.split == split_name]
        write_manifest_csv(output_dir / f"{split_name}.csv", subset)

    summary = build_summary(
        records=split_records,
        drop_stats_by_corpus=drop_stats_by_corpus,
        cap_stats=cap_stats,
    )
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== Manifest Summary ===")
    print(_format_summary_table(summary, canonical_labels))
    print(
        f"\nTotal utterances: {summary['total_utterances']} | "
        f"Unique speakers: {summary['total_unique_speakers']} | "
        f"Speaker disjoint: {'PASS' if summary['speaker_disjoint'] else 'FAIL'}"
    )
    print(f"Manifests written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
