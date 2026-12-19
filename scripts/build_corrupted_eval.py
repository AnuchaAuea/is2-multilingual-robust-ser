#!/usr/bin/env python3
"""Generate deterministic noise, reverb, and telephony corrupted evaluation manifests."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from ser.audio import (
    AudioPreprocessor,
    apply_condition,
    derive_condition_seed,
    load_wav_mono,
    save_wav_pcm16,
)
from ser.data import MANIFEST_COLUMNS, read_manifest_csv
from ser.utils import load_config, set_seed

EVAL_MANIFEST_COLUMNS: tuple[str, ...] = (
    *MANIFEST_COLUMNS,
    "condition",
    "corruption_seed",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build deterministic corrupted test manifests across SNR, RIR, and telephony."
        )
    )
    parser.add_argument(
        "--config", required=True, help="Path to YAML experiment or augmentation config."
    )
    parser.add_argument(
        "--input-manifest",
        default=None,
        help="Path to source test manifest CSV (defaults to <data.manifest_dir>/test.csv).",
    )
    parser.add_argument(
        "--output-manifest",
        default=None,
        help="Path to output condition-expanded CSV (defaults to <input_dir>/eval_conditions.csv).",
    )
    parser.add_argument(
        "--render-wav-dir",
        default=None,
        help=(
            "Optional directory to materialize degraded local WAV files "
            "(only applies when input rows point to existing local WAV files)."
        ),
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

    data_cfg = cfg.get("data") or {}
    manifest_dir = Path(data_cfg.get("manifest_dir", "data/manifests"))
    input_path = Path(args.input_manifest) if args.input_manifest else manifest_dir / "test.csv"
    if not input_path.is_file():
        print(f"Error: Input test manifest not found: {input_path}", file=sys.stderr)
        return 1

    output_path = (
        Path(args.output_manifest)
        if args.output_manifest
        else input_path.parent / "eval_conditions.csv"
    )
    conditions = [str(c).strip() for c in (cfg.get("eval_conditions") or ["clean"])]
    if not conditions:
        print("Error: No evaluation conditions defined under 'eval_conditions'.", file=sys.stderr)
        return 1

    records = read_manifest_csv(input_path)
    if not records:
        print(f"Error: Input manifest contains zero rows: {input_path}", file=sys.stderr)
        return 1

    render_dir = Path(args.render_wav_dir) if args.render_wav_dir else None
    preprocessor = AudioPreprocessor.from_config(cfg.get("audio"))
    aug_cfg = cfg.get("augmentation") or {}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    condition_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    rendered_count = 0

    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(EVAL_MANIFEST_COLUMNS))
        writer.writeheader()
        for cond in conditions:
            for rec in records:
                cond_seed = derive_condition_seed(seed, rec.utterance_id, cond)
                row = rec.to_csv_row()
                row["condition"] = cond
                row["corruption_seed"] = str(cond_seed)

                if render_dir is not None and rec.audio_path and not rec.audio_path.startswith("hf://"):
                    src_wav = Path(rec.audio_path)
                    if src_wav.is_file():
                        wav = load_wav_mono(src_wav, target_sr=preprocessor.sample_rate)
                        wav, _ = preprocessor(
                            wav, orig_sr=preprocessor.sample_rate, crop_mode="center"
                        )
                        degraded = apply_condition(
                            wav,
                            sample_rate=preprocessor.sample_rate,
                            condition=cond,
                            aug_cfg=aug_cfg,
                            seed=cond_seed,
                        )
                        out_wav = render_dir / cond / f"{rec.utterance_id}.wav"
                        save_wav_pcm16(out_wav, degraded, sample_rate=preprocessor.sample_rate)
                        row["audio_path"] = str(out_wav)
                        rendered_count += 1

                writer.writerow(row)
                condition_counts[cond] += 1
                language_counts[rec.language] += 1

    total_rows = sum(condition_counts.values())
    print(
        f"Source test clips: {len(records)} | Conditions: {len(conditions)} | "
        f"Total rows: {total_rows}"
    )
    print("Per-condition counts:", dict(condition_counts))
    print("Per-language counts:", dict(sorted(language_counts.items())))
    if render_dir is not None:
        print(f"Rendered local WAV files: {rendered_count} -> {render_dir}")
    print(f"Eval conditions manifest written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
