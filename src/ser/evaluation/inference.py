"""Shared checkpoint loading and batched inference for Model 1 and the Model 2 pipeline."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ser.data import ManifestAudioDataset, WindowedDataset, collate_windows
from ser.models import MultiTaskSERConfig, build_multitask_ser_model
from ser.utils.checkpoints import resolve_checkpoint_path

WINDOW_MODES = ("center", "multi")


@dataclass
class LoadedModel:
    """A checkpoint ready for inference, with its label order and calibration."""

    model: Any
    emotion_labels: list[str]
    language_labels: list[str]
    calibration: dict[str, Any]
    size_mb: float
    target_language: str | None = None

    @property
    def tau(self) -> float:
        priors = self.calibration.get("log_priors")
        tau = float(self.calibration.get("tau", 0.0))
        return tau if tau > 0.0 and priors and len(priors) == len(self.emotion_labels) else 0.0


def resolve_device(torch_mod: Any, requested: str) -> Any:
    req = str(requested or "auto").strip().lower()
    if req == "auto":
        if torch_mod.cuda.is_available():
            return torch_mod.device("cuda")
        if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
            return torch_mod.device("mps")
        return torch_mod.device("cpu")
    return torch_mod.device(req)


def load_model(cfg: dict[str, Any], checkpoint: str | Path, device: Any) -> LoadedModel:
    """Rebuild a model from its checkpoint; labels and calibration come from the payload."""
    import torch

    path = resolve_checkpoint_path(str(checkpoint))
    payload = torch.load(path, map_location=device, weights_only=False)
    model_cfg = MultiTaskSERConfig.from_dict(payload.get("model_config") or cfg)
    model = build_multitask_ser_model(model_cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    data_cfg = cfg.get("data") or {}
    return LoadedModel(
        model=model,
        emotion_labels=[str(x) for x in (payload.get("emotion_labels") or cfg.get("labels") or [])],
        language_labels=[
            str(x) for x in (payload.get("language_labels") or data_cfg.get("languages") or [])
        ],
        calibration=payload.get("emotion_calibration") or {},
        size_mb=round(path.stat().st_size / (1024.0 * 1024.0), 2),
        target_language=payload.get("target_language"),
    )


def run_inference(
    loaded: LoadedModel,
    dataset: ManifestAudioDataset,
    device: Any,
    indices: Sequence[int] | None = None,
    max_windows: int = 1,
    batch_size: int = 4,
    num_workers: int = 2,
) -> dict[str, Any]:
    """Predict calibrated emotion and language probabilities for dataset rows.

    Returns ``emotion`` and ``language`` dicts keyed by window mode. ``center`` uses only the
    middle crop; ``multi`` averages probabilities over all crops. Rows left out through
    ``indices`` are NaN. ``avg_ms`` is model time per clip, over all its windows.
    """
    import torch
    from torch.utils.data import DataLoader

    rows = list(range(len(dataset))) if indices is None else list(indices)
    loader = DataLoader(
        WindowedDataset(dataset, max_windows=max_windows, indices=rows),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_windows,
        pin_memory=torch.cuda.is_available(),
    )
    sizes = {"emotion": len(loaded.emotion_labels), "language": len(loaded.language_labels)}
    sums = {k: np.zeros((len(dataset), n), dtype=np.float64) for k, n in sizes.items()}
    center = {k: np.full((len(dataset), n), np.nan) for k, n in sizes.items()}
    n_windows = np.zeros(len(dataset), dtype=np.int64)
    log_priors = (
        torch.tensor(loaded.calibration["log_priors"], dtype=torch.float32, device=device)
        if loaded.tau > 0.0
        else None
    )
    seconds = 0.0

    with torch.no_grad():
        for batch in loader:
            inputs = batch["input_values"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = loaded.model(inputs, attention_mask=mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds += time.perf_counter() - t0

            emo_logits = out["emotion_logits"].float()
            if log_priors is not None:
                emo_logits = emo_logits - loaded.tau * log_priors
            probs = {
                "emotion": torch.softmax(emo_logits, dim=-1).cpu().numpy(),
                "language": torch.softmax(out["language_logits"].float(), dim=-1).cpu().numpy(),
            }
            for i, (row, is_center) in enumerate(
                zip(batch["row_indices"], batch["is_center"], strict=True)
            ):
                n_windows[row] += 1
                for key, values in probs.items():
                    sums[key][row] += values[i]
                    if is_center:
                        center[key][row] = values[i]

    result: dict[str, Any] = {"avg_ms": round(seconds / max(1, len(rows)) * 1000.0, 2)}
    for key in sizes:
        averaged = np.full_like(sums[key], np.nan)
        done = n_windows > 0
        averaged[done] = sums[key][done] / n_windows[done, None]
        result[key] = {"center": center[key], "multi": averaged}
    return result
