"""PyTorch checkpoint evaluation runner (lazy-imports torch & huggingface_hub)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ser.data import ManifestAudioDataset
from ser.evaluation.inference import load_model, resolve_device, run_inference
from ser.evaluation.metrics import evaluate_multitask_predictions
from ser.evaluation.report import render_markdown_report, write_predictions_csv


def build_eval_dataset(
    cfg: dict[str, Any],
    manifest_path: str | Path,
    emotion_labels: list[str],
    language_labels: list[str],
    **kwargs: Any,
) -> ManifestAudioDataset:
    """Build the deterministic evaluation dataset and report which noise/RIR assets it found."""
    dataset = ManifestAudioDataset(
        manifest_path=manifest_path,
        audio_cfg=cfg.get("audio") or {},
        aug_cfg=cfg.get("augmentation") or {},
        emotion_labels=emotion_labels,
        language_labels=language_labels,
        is_train=False,
        seed=int((cfg.get("project") or {}).get("seed", 42)),
        **kwargs,
    )
    print(
        f"[Evaluation] Eval assets: "
        f"{len(dataset._eval_noise_files)} real noise WAVs, "
        f"{len(dataset._eval_rir_files)} real RIR WAVs "
        "(0 = synthetic fallback)"
    )
    return dataset


def evaluate_checkpoint(
    cfg: dict[str, Any],
    checkpoint: str,
    manifest_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    max_samples: int | None = None,
    max_windows: int = 1,
) -> dict[str, Any]:
    """Run Model 1 inference on ``eval_conditions.csv`` or ``test.csv`` and write reports.

    ``max_windows=1`` scores the center crop only; larger values also cover long clips.
    """
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            'Evaluating a checkpoint requires `torch` and `transformers`. '
            'Install ML extras with: pip install -e ".[ml,hf]" '
            "(or use --predictions-csv on Mac for offline re-scoring)."
        ) from exc

    data_cfg = cfg.get("data") or {}
    manifest_dir = Path(data_cfg.get("manifest_dir", "data/manifests/multilingual_5lang"))
    if manifest_path is not None:
        eval_csv = Path(manifest_path)
    elif (manifest_dir / "eval_conditions.csv").is_file():
        eval_csv = manifest_dir / "eval_conditions.csv"
    else:
        eval_csv = manifest_dir / "test.csv"

    device = resolve_device(torch, str((cfg.get("runtime") or {}).get("device", "auto")))
    loaded = load_model(cfg, checkpoint, device)
    if not eval_csv.is_file():
        raise FileNotFoundError(f"Evaluation manifest not found: {eval_csv}")
    emotion_labels, language_labels = loaded.emotion_labels, loaded.language_labels

    dataset = build_eval_dataset(cfg, eval_csv, emotion_labels, language_labels)
    if max_samples is not None and max_samples > 0:
        dataset.rows = dataset.rows[:max_samples]
    dataset.preload_hf_datasets()
    if loaded.tau > 0.0:
        print(
            f"[Evaluation] Applying Val-calibrated logit prior adjustment: tau={loaded.tau:.2f} "
            f"(val UAR {loaded.calibration.get('raw_val_uar', 0.0):.4f} -> "
            f"{loaded.calibration.get('calibrated_val_uar', 0.0):.4f})"
        )

    train_cfg = cfg.get("training") or {}
    scores = run_inference(
        loaded,
        dataset,
        device,
        max_windows=max_windows,
        batch_size=int(train_cfg.get("batch_size", 4)),
        num_workers=int(train_cfg.get("num_workers", 2)),
    )
    mode = "multi" if max_windows > 1 else "center"
    emo, lang = scores["emotion"][mode], scores["language"][mode]
    predictions = [
        {
            "utterance_id": row["utterance_id"],
            "language": row["language"],
            "condition": (row.get("condition") or "clean").strip().lower(),
            "emotion_true": row["emotion"],
            "emotion_pred": emotion_labels[int(emo[i].argmax())],
            "language_true": row["language"],
            "language_pred": language_labels[int(lang[i].argmax())],
            "emotion_conf": float(emo[i].max()),
            "language_conf": float(lang[i].max()),
        }
        for i, row in enumerate(dataset.rows)
    ]
    efficiency = {
        **loaded.model.model_summary(),
        "checkpoint_size_mb": loaded.size_mb,
        "avg_inference_ms": scores["avg_ms"],
        "device": str(device),
        "logit_prior_tau": loaded.tau,
        "max_windows": int(max_windows),
    }

    report = evaluate_multitask_predictions(
        predictions=predictions,
        emotion_labels=emotion_labels,
        language_labels=language_labels,
        efficiency=efficiency,
    )

    exp_name = str((cfg.get("experiment") or {}).get("name") or "model1_eval")
    out_dir = Path(output_dir) if output_dir else Path("experiments/proposed") / exp_name / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    write_predictions_csv(out_dir / "predictions.csv", predictions)
    (out_dir / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "eval_report.md").write_text(
        render_markdown_report(report, title=f"Evaluation Report — {exp_name}"),
        encoding="utf-8",
    )
    return report
