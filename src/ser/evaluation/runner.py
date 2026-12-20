"""PyTorch checkpoint evaluation runner (lazy-imports torch & huggingface_hub)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ser.data import AudioBatchCollator, ManifestAudioDataset
from ser.data.hf_fetcher import resolve_hf_token
from ser.evaluation.metrics import evaluate_multitask_predictions
from ser.evaluation.report import render_markdown_report, write_predictions_csv
from ser.models import MultiTaskSERConfig, build_multitask_ser_model


def _resolve_checkpoint_path(checkpoint: str) -> Path:
    local = Path(checkpoint)
    if local.is_file():
        return local

    # Support HF Hub format: "namespace/repo:path/in/repo/best.pt"
    if ":" in checkpoint and not checkpoint.startswith("/"):
        repo_id, filename = checkpoint.split(":", 1)
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                'Downloading checkpoints from HF Hub requires `huggingface-hub`. '
                'Install with: pip install -e ".[hf]"'
            ) from exc
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="model",
            token=resolve_hf_token(),
        )
        return Path(downloaded)

    raise FileNotFoundError(f"Checkpoint file not found: {checkpoint}")


def _resolve_device(torch_mod: Any, requested: str) -> Any:
    req = str(requested or "auto").strip().lower()
    if req == "auto":
        if torch_mod.cuda.is_available():
            return torch_mod.device("cuda")
        if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
            return torch_mod.device("mps")
        return torch_mod.device("cpu")
    return torch_mod.device(req)


def evaluate_checkpoint(
    cfg: dict[str, Any],
    checkpoint: str,
    manifest_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Run Model 1 inference on ``eval_conditions.csv`` or ``test.csv`` and write reports."""
    try:
        import torch
        from torch.utils.data import DataLoader, Subset
    except ImportError as exc:
        raise ImportError(
            'Evaluating a checkpoint requires `torch` and `transformers`. '
            'Install ML extras with: pip install -e ".[ml,hf]" '
            "(or use --predictions-csv on Mac for offline re-scoring)."
        ) from exc

    ckpt_path = _resolve_checkpoint_path(checkpoint)
    ckpt_size_mb = round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 2)

    runtime_cfg = cfg.get("runtime") or {}
    device = _resolve_device(torch, str(runtime_cfg.get("device", "auto")))
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)

    model_cfg = MultiTaskSERConfig.from_dict(payload.get("model_config") or cfg)
    model = build_multitask_ser_model(model_cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    data_cfg = cfg.get("data") or {}
    emotion_labels = [
        str(x) for x in (payload.get("emotion_labels") or cfg.get("labels") or [])
    ]
    language_labels = [
        str(x) for x in (payload.get("language_labels") or data_cfg.get("languages") or [])
    ]

    manifest_dir = Path(data_cfg.get("manifest_dir", "data/manifests/multilingual_5lang"))
    if manifest_path is not None:
        eval_csv = Path(manifest_path)
    elif (manifest_dir / "eval_conditions.csv").is_file():
        eval_csv = manifest_dir / "eval_conditions.csv"
    else:
        eval_csv = manifest_dir / "test.csv"

    if not eval_csv.is_file():
        raise FileNotFoundError(f"Evaluation manifest not found: {eval_csv}")

    seed = int((cfg.get("project") or {}).get("seed", 42))
    eval_ds: Any = ManifestAudioDataset(
        manifest_path=eval_csv,
        audio_cfg=cfg.get("audio") or {},
        aug_cfg=cfg.get("augmentation") or {},
        emotion_labels=emotion_labels,
        language_labels=language_labels,
        is_train=False,
        seed=seed,
    )
    print(
        f"[Evaluation] Eval assets: "
        f"{len(eval_ds._eval_noise_files)} real noise WAVs, "
        f"{len(eval_ds._eval_rir_files)} real RIR WAVs "
        "(0 = synthetic fallback)"
    )
    if max_samples is not None and max_samples > 0:
        eval_indices = list(range(min(len(eval_ds), max_samples)))
        eval_ds.preload_hf_datasets(eval_indices)
        eval_ds = Subset(eval_ds, eval_indices)
    else:
        eval_ds.preload_hf_datasets()

    train_cfg = cfg.get("training") or {}
    batch_size = int(train_cfg.get("batch_size", 4))
    num_workers = int(train_cfg.get("num_workers", 2))
    loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=AudioBatchCollator(return_tensors="pt"),
        pin_memory=torch.cuda.is_available(),
    )

    calibration = payload.get("emotion_calibration")
    calib_tau = 0.0
    calib_log_priors: Any = None
    if isinstance(calibration, dict):
        tau_val = float(calibration.get("tau", 0.0))
        priors_list = calibration.get("log_priors")
        if (
            tau_val > 0.0
            and isinstance(priors_list, list)
            and len(priors_list) == len(emotion_labels)
        ):
            calib_tau = tau_val
            calib_log_priors = torch.tensor(priors_list, dtype=torch.float32, device=device)
            print(
                f"[Evaluation] Applying Val-calibrated logit prior adjustment: "
                f"tau={calib_tau:.2f} (val UAR {calibration.get('raw_val_uar', 0.0):.4f} -> "
                f"{calibration.get('calibrated_val_uar', 0.0):.4f})"
            )

    predictions: list[dict[str, Any]] = []
    infer_time_sec = 0.0
    total_items = 0

    with torch.no_grad():
        for batch in loader:
            inputs = batch["input_values"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(inputs, attention_mask=mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_time_sec += time.perf_counter() - t0

            emo_logits = out["emotion_logits"]
            if calib_tau > 0.0 and calib_log_priors is not None:
                emo_logits = emo_logits - calib_tau * calib_log_priors.to(emo_logits.dtype)

            emo_probs = torch.softmax(emo_logits, dim=-1)
            lang_probs = torch.softmax(out["language_logits"], dim=-1)
            emo_conf, emo_pred_idx = emo_probs.max(dim=-1)
            lang_conf, lang_pred_idx = lang_probs.max(dim=-1)

            bsz = len(batch["utterance_ids"])
            total_items += bsz
            for i in range(bsz):
                predictions.append(
                    {
                        "utterance_id": batch["utterance_ids"][i],
                        "language": batch["languages"][i],
                        "condition": batch["conditions"][i],
                        "emotion_true": emotion_labels[int(batch["emotion_labels"][i])],
                        "emotion_pred": emotion_labels[int(emo_pred_idx[i].item())],
                        "language_true": language_labels[int(batch["language_labels"][i])],
                        "language_pred": language_labels[int(lang_pred_idx[i].item())],
                        "emotion_conf": float(emo_conf[i].item()),
                        "language_conf": float(lang_conf[i].item()),
                    }
                )

    avg_ms = round((infer_time_sec / max(1, total_items)) * 1000.0, 2)
    efficiency = {
        **model.model_summary(),
        "checkpoint_size_mb": ckpt_size_mb,
        "avg_inference_ms": avg_ms,
        "device": str(device),
        "logit_prior_tau": calib_tau,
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
