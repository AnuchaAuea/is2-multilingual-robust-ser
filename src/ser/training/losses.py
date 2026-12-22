"""Class-balanced emotion losses and multi-task loss builders for Model 1 SER."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from ser.data.schema import read_manifest_csv


def compute_class_weights(
    label_counts: dict[str, int],
    labels: list[str] | tuple[str, ...],
    mode: str = "inverse_freq",
    beta: float = 0.999,
) -> list[float]:
    """Compute per-class loss weights ordered by ``labels``.

    Supported modes:
        - ``"none"``: uniform weights ``[1.0, ...]``.
        - ``"inverse_freq"``: ``N / (K * N_c)`` (balanced frequency weighting).
        - ``"effective_num"``: Cui et al. (CVPR 2019) ``(1 - beta) / (1 - beta**N_c)``,
          normalized so the mean weight equals 1.0.
    """
    if not labels:
        raise ValueError("labels must be a non-empty sequence")

    mode_norm = str(mode or "none").strip().lower()
    k = len(labels)
    if mode_norm == "none":
        return [1.0] * k

    counts = [int(label_counts.get(lbl, 0)) for lbl in labels]
    if any(c <= 0 for c in counts):
        missing = [lbl for lbl, c in zip(labels, counts, strict=True) if c <= 0]
        raise ValueError(f"Cannot compute class weights with zero-count labels: {missing}")

    if mode_norm == "inverse_freq":
        total = float(sum(counts))
        return [total / (k * float(c)) for c in counts]

    if mode_norm == "effective_num":
        if not (0.0 < beta < 1.0):
            raise ValueError(f"beta must be in (0, 1), got {beta}")
        raw = [(1.0 - beta) / (1.0 - (beta**c)) for c in counts]
        mean_raw = sum(raw) / float(k)
        return [w / mean_raw for w in raw]

    raise ValueError(
        f"Unsupported class_weight_mode {mode!r}. "
        "Expected one of: 'inverse_freq', 'effective_num', 'none'."
    )


def compute_class_weights_from_manifest(
    manifest_path: str | Path,
    labels: list[str] | tuple[str, ...],
    mode: str = "inverse_freq",
    beta: float = 0.999,
) -> tuple[list[float], dict[str, int]]:
    """Read a training manifest CSV and return ``(class_weights, label_counts)``."""
    records = read_manifest_csv(manifest_path)
    counts = dict(Counter(rec.emotion for rec in records))
    weights = compute_class_weights(counts, labels=labels, mode=mode, beta=beta)
    return weights, counts


def build_multitask_loss(
    emotion_weights: list[float] | None = None,
    emotion_loss: str = "ce",
    label_smoothing: float = 0.05,
    lang_label_smoothing: float = 0.0,
    focal_gamma: float = 2.0,
    lang_loss_weight: float = 0.3,
    emotion_loss_weight: float = 1.0,
) -> Any:
    """Build PyTorch ``MultiTaskSERLoss`` (lazy-imports ``torch``)."""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as f_nn
    except ImportError as exc:
        raise ImportError(
            'Building MultiTaskSERLoss requires `torch`. Install with: pip install -e ".[ml,hf]"'
        ) from exc

    emo_loss_type = str(emotion_loss or "ce").strip().lower()
    if emo_loss_type not in ("ce", "focal"):
        raise ValueError(f"Unsupported emotion_loss {emotion_loss!r}; expected 'ce' or 'focal'")

    class MultiTaskSERLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emotion_loss_type = emo_loss_type
            self.label_smoothing = float(label_smoothing)
            self.lang_label_smoothing = float(lang_label_smoothing)
            self.focal_gamma = float(focal_gamma)
            self.lang_loss_weight = float(lang_loss_weight)
            self.emotion_loss_weight = float(emotion_loss_weight)
            if emotion_weights is not None:
                self.register_buffer(
                    "emo_weights",
                    torch.tensor(emotion_weights, dtype=torch.float32),
                )
            else:
                self.emo_weights = None

        def _compute_emotion_loss(self, logits: Any, targets: Any) -> Any:
            weights = self.emo_weights
            if weights is not None and weights.device != logits.device:
                weights = weights.to(logits.device)

            if self.emotion_loss_type == "ce":
                return f_nn.cross_entropy(
                    logits,
                    targets,
                    weight=weights,
                    label_smoothing=self.label_smoothing,
                )

            # Class-weighted Focal Loss with optional label smoothing
            ce_per_sample = f_nn.cross_entropy(
                logits,
                targets,
                reduction="none",
                label_smoothing=self.label_smoothing,
            )
            log_probs = f_nn.log_softmax(logits, dim=-1)
            pt = torch.exp(log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1))
            focal_factor = (1.0 - pt).clamp(min=0.0) ** self.focal_gamma
            loss = focal_factor * ce_per_sample
            if weights is not None:
                sample_w = weights.gather(dim=0, index=targets)
                loss = loss * sample_w
                return loss.sum() / sample_w.sum().clamp(min=1e-6)
            return loss.mean()

        def forward(
            self,
            emotion_logits: Any,
            language_logits: Any,
            emotion_labels: Any,
            language_labels: Any,
        ) -> dict[str, Any]:
            emo_loss = self._compute_emotion_loss(emotion_logits, emotion_labels)
            lang_loss = f_nn.cross_entropy(
                language_logits,
                language_labels,
                label_smoothing=self.lang_label_smoothing,
            )
            total = self.emotion_loss_weight * emo_loss + self.lang_loss_weight * lang_loss
            return {
                "loss": total,
                "emotion_loss": emo_loss.detach(),
                "language_loss": lang_loss.detach(),
            }

    return MultiTaskSERLoss()
