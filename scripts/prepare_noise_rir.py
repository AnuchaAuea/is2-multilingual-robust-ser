#!/usr/bin/env python3
"""Download and prepare disjoint train/eval real Noise (ESC-50) and real RIR (MIT) WAV assets.

Uses only Python stdlib + NumPy + ser.audio so it runs identically on Mac M4 and Kaggle T4.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import time
import urllib.request
import wave
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from ser.audio import resample_waveform, save_wav_pcm16, to_mono

ESC50_RAW_BASE = "https://raw.githubusercontent.com/karoldvl/ESC-50/master"
MIT_RIR_API_URL = (
    "https://huggingface.co/api/datasets/davidscripka/MIT_environmental_impulse_responses"
)
MIT_RIR_RAW_BASE = (
    "https://huggingface.co/datasets/davidscripka/MIT_environmental_impulse_responses/resolve/main"
)

# Exclude human vocalization classes that could confound speech emotion labels.
EXCLUDED_ESC50_CATEGORIES: frozenset[str] = frozenset(
    {
        "breathing",
        "coughing",
        "crying_baby",
        "laughing",
        "sneezing",
        "snoring",
    }
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare disjoint train/eval real background noise (ESC-50) and "
            "real room impulse responses (MIT IR Survey) under data/noise_and_rir/."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="data/noise_and_rir",
        help="Root directory for noise/{train,eval} and rir/{train,eval}.",
    )
    parser.add_argument("--sample-rate", type=int, default=16000, help="Target sample rate in Hz.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split/sampling seed.")
    parser.add_argument(
        "--max-train-noise",
        type=int,
        default=220,
        help="Stratified cap on train noise WAVs from ESC-50 folds 1-4 (5/class x 44; 0 = all).",
    )
    parser.add_argument(
        "--max-eval-noise",
        type=int,
        default=88,
        help="Stratified cap on eval noise WAVs from ESC-50 fold 5 (2/class x 44; 0 = all).",
    )
    parser.add_argument(
        "--eval-rir-ratio",
        type=float,
        default=0.20,
        help="Fraction of MIT RIR rooms reserved exclusively for eval.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Concurrent download workers for ESC-50 and MIT RIR WAV files.",
    )
    parser.add_argument("--skip-noise", action="store_true", help="Skip ESC-50 noise download.")
    parser.add_argument("--skip-rir", action="store_true", help="Skip MIT RIR download.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing WAV files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved plan without downloading files.",
    )
    return parser.parse_args(argv)


def _fetch_bytes(url: str, retries: int = 3, timeout: int = 30) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _decode_pcm_wav_bytes(raw_bytes: bytes, target_sr: int) -> np.ndarray:
    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        orig_sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((raw_u8.shape[0], 4), dtype=np.uint8)
        padded[:, 1:4] = raw_u8
        data = padded.view("<i4").ravel().astype(np.float32) / 2147483648.0
    elif sampwidth == 4:
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels)
    return resample_waveform(to_mono(data), orig_sr=orig_sr, target_sr=target_sr)


def stratified_select_rows(
    rows: list[dict[str, str]],
    max_items: int,
    seed: int,
    category_key: str = "category",
) -> list[dict[str, str]]:
    """Deterministically select up to ``max_items`` rows balanced across categories."""
    if max_items <= 0 or len(rows) <= max_items:
        return list(rows)

    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_cat[row[category_key]].append(row)

    cats = sorted(by_cat.keys())
    for cat in cats:
        rng.shuffle(by_cat[cat])

    selected: list[dict[str, str]] = []
    idx = 0
    while len(selected) < max_items:
        added_round = False
        for cat in cats:
            bucket = by_cat[cat]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added_round = True
                if len(selected) >= max_items:
                    break
        if not added_round:
            break
        idx += 1
    return selected


def split_rir_filenames(
    filenames: list[str],
    eval_ratio: float = 0.20,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Deterministically partition sorted RIR filenames into disjoint (train, eval) lists."""
    unique_sorted = sorted(set(filenames))
    if not unique_sorted:
        return [], []
    if not (0.0 < eval_ratio < 1.0):
        raise ValueError(f"eval_ratio must be in (0, 1), got {eval_ratio}")

    shuffled = list(unique_sorted)
    random.Random(seed).shuffle(shuffled)
    n_eval = max(1, int(round(len(shuffled) * eval_ratio)))
    if n_eval >= len(shuffled):
        n_eval = max(1, len(shuffled) - 1)
    eval_files = sorted(shuffled[:n_eval])
    train_files = sorted(shuffled[n_eval:])
    return train_files, eval_files


def _download_wav_and_resample(url: str, dest_path: Path, sample_rate: int) -> None:
    raw = _fetch_bytes(url)
    wav = _decode_pcm_wav_bytes(raw, target_sr=sample_rate)
    save_wav_pcm16(dest_path, wav, sample_rate=sample_rate)


def _prepare_esc50_noise(
    out_root: Path,
    sample_rate: int,
    max_train: int,
    max_eval: int,
    seed: int,
    workers: int,
    force: bool,
) -> dict[str, Any]:
    train_dir = out_root / "noise" / "train"
    eval_dir = out_root / "noise" / "eval"
    existing_train = sorted(train_dir.glob("*.wav")) if train_dir.is_dir() else []
    existing_eval = sorted(eval_dir.glob("*.wav")) if eval_dir.is_dir() else []
    if not force and existing_train and existing_eval:
        print(
            f"[Noise] Already prepared: {len(existing_train)} train, "
            f"{len(existing_eval)} eval WAVs (use --force to rebuild).",
            flush=True,
        )
        return {
            "source": "ESC-50 (karoldvl/ESC-50, folds 1-4 train / fold 5 eval)",
            "status": "cached",
            "train_count": len(existing_train),
            "eval_count": len(existing_eval),
            "train_eval_overlap": len(
                {p.name for p in existing_train} & {p.name for p in existing_eval}
            ),
        }

    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    meta_url = f"{ESC50_RAW_BASE}/meta/esc50.csv"
    print(f"[Noise] Fetching ESC-50 metadata from {meta_url} ...", flush=True)
    meta_text = _fetch_bytes(meta_url).decode("utf-8")
    all_rows = list(csv.DictReader(io.StringIO(meta_text)))

    filtered = [
        row
        for row in all_rows
        if row.get("category", "").strip() not in EXCLUDED_ESC50_CATEGORIES
    ]
    train_pool = [r for r in filtered if int(r["fold"]) in (1, 2, 3, 4)]
    eval_pool = [r for r in filtered if int(r["fold"]) == 5]

    train_rows = stratified_select_rows(train_pool, max_items=max_train, seed=seed)
    eval_rows = stratified_select_rows(eval_pool, max_items=max_eval, seed=seed + 1)

    tasks: list[tuple[str, Path]] = []
    for row in train_rows:
        fname = row["filename"].strip()
        cat = row["category"].strip()
        tasks.append((f"{ESC50_RAW_BASE}/audio/{fname}", train_dir / f"{cat}__{fname}"))
    for row in eval_rows:
        fname = row["filename"].strip()
        cat = row["category"].strip()
        tasks.append((f"{ESC50_RAW_BASE}/audio/{fname}", eval_dir / f"{cat}__{fname}"))

    print(
        f"[Noise] Downloading & resampling {len(train_rows)} train + {len(eval_rows)} eval "
        f"ESC-50 clips ({len(tasks)} total) to {sample_rate} Hz mono...",
        flush=True,
    )
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = [
            pool.submit(_download_wav_and_resample, url, dest, sample_rate)
            for url, dest in tasks
        ]
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"[Noise] Progress: {done}/{len(tasks)}", flush=True)

    train_names = {p.name for p in train_dir.glob("*.wav")}
    eval_names = {p.name for p in eval_dir.glob("*.wav")}
    overlap = len(train_names & eval_names)
    assert overlap == 0, f"Train/Eval noise overlap detected: {overlap}"
    return {
        "source": "ESC-50 (karoldvl/ESC-50, folds 1-4 train / fold 5 eval)",
        "status": "downloaded",
        "excluded_categories": sorted(EXCLUDED_ESC50_CATEGORIES),
        "train_count": len(train_names),
        "eval_count": len(eval_names),
        "train_eval_overlap": overlap,
    }


def _prepare_mit_rirs(
    out_root: Path,
    sample_rate: int,
    eval_ratio: float,
    seed: int,
    workers: int,
    force: bool,
) -> dict[str, Any]:
    train_dir = out_root / "rir" / "train"
    eval_dir = out_root / "rir" / "eval"
    existing_train = sorted(train_dir.glob("*.wav")) if train_dir.is_dir() else []
    existing_eval = sorted(eval_dir.glob("*.wav")) if eval_dir.is_dir() else []
    if not force and existing_train and existing_eval:
        print(
            f"[RIR] Already prepared: {len(existing_train)} train, "
            f"{len(existing_eval)} eval WAVs (use --force to rebuild).",
            flush=True,
        )
        return {
            "source": (
                "MIT Environmental Impulse Responses "
                "(davidscripka/MIT_environmental_impulse_responses)"
            ),
            "status": "cached",
            "train_count": len(existing_train),
            "eval_count": len(existing_eval),
            "train_eval_overlap": len(
                {p.name for p in existing_train} & {p.name for p in existing_eval}
            ),
        }

    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    print(f"[RIR] Fetching MIT RIR file list from {MIT_RIR_API_URL} ...", flush=True)
    meta = json.loads(_fetch_bytes(MIT_RIR_API_URL).decode("utf-8"))

    rir_rel_paths = sorted(
        str(s["rfilename"])
        for s in meta.get("siblings", [])
        if str(s.get("rfilename", "")).startswith("16khz/")
        and str(s.get("rfilename", "")).endswith(".wav")
    )
    if not rir_rel_paths:
        raise RuntimeError("No 16khz/*.wav files found in MIT RIR dataset metadata")

    train_paths, eval_paths = split_rir_filenames(rir_rel_paths, eval_ratio=eval_ratio, seed=seed)
    tasks = [
        (f"{MIT_RIR_RAW_BASE}/{rel}", train_dir / Path(rel).name) for rel in train_paths
    ] + [(f"{MIT_RIR_RAW_BASE}/{rel}", eval_dir / Path(rel).name) for rel in eval_paths]
    print(
        f"[RIR] Downloading {len(train_paths)} train + {len(eval_paths)} eval MIT RIR WAVs "
        f"({len(tasks)} total)...",
        flush=True,
    )
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = [
            pool.submit(_download_wav_and_resample, url, dest, sample_rate)
            for url, dest in tasks
        ]
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"[RIR] Progress: {done}/{len(tasks)}", flush=True)

    train_names = {p.name for p in train_dir.glob("*.wav")}
    eval_names = {p.name for p in eval_dir.glob("*.wav")}
    overlap = len(train_names & eval_names)
    assert overlap == 0, f"Train/Eval RIR overlap detected: {overlap}"
    return {
        "source": (
            "MIT Environmental Impulse Responses "
            "(davidscripka/MIT_environmental_impulse_responses)"
        ),
        "status": "downloaded",
        "eval_ratio": eval_ratio,
        "train_count": len(train_names),
        "eval_count": len(eval_names),
        "train_eval_overlap": overlap,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_root = Path(args.output_dir)

    plan = {
        "output_dir": str(out_root),
        "sample_rate": args.sample_rate,
        "seed": args.seed,
        "max_train_noise": args.max_train_noise,
        "max_eval_noise": args.max_eval_noise,
        "eval_rir_ratio": args.eval_rir_ratio,
        "skip_noise": args.skip_noise,
        "skip_rir": args.skip_rir,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    out_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"config": plan}
    if not args.skip_noise:
        summary["noise"] = _prepare_esc50_noise(
            out_root=out_root,
            sample_rate=args.sample_rate,
            max_train=args.max_train_noise,
            max_eval=args.max_eval_noise,
            seed=args.seed,
            workers=args.workers,
            force=args.force,
        )
    if not args.skip_rir:
        summary["rir"] = _prepare_mit_rirs(
            out_root=out_root,
            sample_rate=args.sample_rate,
            eval_ratio=args.eval_rir_ratio,
            seed=args.seed,
            workers=args.workers,
            force=args.force,
        )

    summary_path = out_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Real Noise & RIR summary written to: {summary_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
