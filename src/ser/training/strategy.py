"""Pure-Python/NumPy training schedule, early stopping, and epoch metric helpers."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def cosine_lr_multiplier(
    step: int,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> float:
    """Linear warmup followed by cosine decay down to ``min_lr_ratio``."""
    if total_steps <= 0:
        return 1.0
    cur = max(0, int(step))
    warmup = max(0, int(warmup_steps))
    if warmup > 0 and cur < warmup:
        return float(cur + 1) / float(warmup)
    if cur >= total_steps:
        return float(min_lr_ratio)

    decay_steps = max(1, total_steps - warmup)
    progress = float(cur - warmup) / float(decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def staged_cosine_lr_multiplier(
    step: int,
    start_step: int,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> float:
    """Zero multiplier until ``start_step``, then fresh linear warmup + cosine decay.

    Ensures a frozen backbone receives its own warmup after unfreezing instead of
    inheriting a full-peak learning rate from Stage 1 head warmup.
    """
    start = max(0, int(start_step))
    cur = max(0, int(step))
    if cur < start or start >= total_steps:
        return 0.0
    active_total = max(1, int(total_steps) - start)
    return cosine_lr_multiplier(
        step=cur - start,
        warmup_steps=warmup_steps,
        total_steps=active_total,
        min_lr_ratio=min_lr_ratio,
    )


@dataclass
class EarlyStoppingState:
    """Track monitored validation score (e.g. Val Emotion UAR) and trigger early stopping."""

    patience: int = 5
    min_delta: float = 1e-4
    mode: str = "max"
    best_score: float | None = None
    best_epoch: int = -1
    epochs_without_improvement: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("max", "min"):
            raise ValueError(f"mode must be 'max' or 'min', got {self.mode!r}")

    def update(self, score: float, epoch: int) -> tuple[bool, bool]:
        """Record ``score`` at ``epoch`` and return ``(is_best, should_stop)``."""
        improved = False
        if self.best_score is None:
            improved = True
        elif self.mode == "max":
            improved = score > (self.best_score + self.min_delta)
        else:
            improved = score < (self.best_score - self.min_delta)

        if improved:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.epochs_without_improvement = 0
            return True, False

        self.epochs_without_improvement += 1
        should_stop = self.patience > 0 and self.epochs_without_improvement >= self.patience
        return False, should_stop


def quick_epoch_metrics(
    emo_true: Sequence[int],
    emo_pred: Sequence[int],
    lang_true: Sequence[int],
    lang_pred: Sequence[int],
    num_emotions: int = 4,
) -> dict[str, float]:
    """Compute balanced epoch metrics (UAR, Macro-F1, WA, Lang Acc) without external deps."""
    n = len(emo_true)
    if n == 0 or len(emo_pred) != n or len(lang_true) != n or len(lang_pred) != n:
        raise ValueError("All prediction and label sequences must be non-empty and equal length")

    recalls: list[float] = []
    f1s: list[float] = []
    emo_correct = 0

    for c in range(num_emotions):
        tp = sum(1 for yt, yp in zip(emo_true, emo_pred, strict=True) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(emo_true, emo_pred, strict=True) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(emo_true, emo_pred, strict=True) if yt == c and yp != c)
        emo_correct += tp
        support = tp + fn
        if support > 0:
            rec = tp / float(support)
            prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            recalls.append(rec)
            f1s.append(f1)

    uar = sum(recalls) / float(len(recalls)) if recalls else 0.0
    macro_f1 = sum(f1s) / float(len(f1s)) if f1s else 0.0
    wa = emo_correct / float(n)
    lang_acc = sum(1 for yt, yp in zip(lang_true, lang_pred, strict=True) if yt == yp) / float(n)

    return {
        "emo_uar": float(uar),
        "emo_macro_f1": float(macro_f1),
        "emo_wa": float(wa),
        "lang_acc": float(lang_acc),
    }


def compute_corpus_sample_weights(
    corpora: Sequence[str],
    power: float = 0.5,
) -> list[float]:
    """Compute per-sample weights ``(1 / N_corpus)^power`` normalized to mean 1.0.

    Helps prevent large corpora (e.g. ``basis_en``) from dominating small ones
    (e.g. ``basis_zh``) and reduces corpus-channel shortcuts in the language head.
    """
    n = len(corpora)
    if n == 0:
        return []
    p = float(power)
    if p <= 0.0:
        return [1.0] * n
    counts = Counter(str(c) for c in corpora)
    raw = [(1.0 / float(counts[str(c)])) ** p for c in corpora]
    mean_w = sum(raw) / float(n)
    return [w / mean_w for w in raw]


def tune_logit_prior_tau(
    val_logits: np.ndarray,
    val_true: Sequence[int],
    train_counts: Sequence[int],
    tau_grid: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    min_gain: float = 0.002,
) -> dict[str, Any]:
    """Post-hoc Val-set logit prior adjustment (Menon et al., ICLR 2021) for Emotion UAR.

    Adjusts logits via ``logits - tau * log(priors)`` and selects ``tau`` maximizing Val UAR
    only if it improves over ``tau = 0.0`` by at least ``min_gain``.
    """
    logits = np.asarray(val_logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty val_logits, got shape {logits.shape}")
    num_classes = logits.shape[1]
    if len(val_true) != logits.shape[0]:
        raise ValueError("val_true length must match val_logits rows")
    if len(train_counts) != num_classes:
        raise ValueError("train_counts length must match num_classes")

    counts_arr = np.asarray(train_counts, dtype=np.float64)
    if np.any(counts_arr <= 0):
        raise ValueError("All train_counts must be positive")
    priors = counts_arr / counts_arr.sum()
    log_priors = np.log(np.clip(priors, 1e-12, 1.0))

    def _uar_for_tau(tau_val: float) -> float:
        adj = logits - float(tau_val) * log_priors[None, :]
        preds = adj.argmax(axis=-1).tolist()
        recalls: list[float] = []
        for c in range(num_classes):
            tp = sum(1 for yt, yp in zip(val_true, preds, strict=True) if yt == c and yp == c)
            sup = sum(1 for yt in val_true if yt == c)
            if sup > 0:
                recalls.append(tp / float(sup))
        return sum(recalls) / float(len(recalls)) if recalls else 0.0

    raw_uar = _uar_for_tau(0.0)
    best_tau = 0.0
    best_uar = raw_uar
    for cand in tau_grid:
        score = _uar_for_tau(float(cand))
        if score > best_uar:
            best_uar = score
            best_tau = float(cand)

    if best_uar < raw_uar + float(min_gain):
        best_tau = 0.0
        best_uar = raw_uar

    return {
        "tau": float(best_tau),
        "log_priors": [round(float(x), 6) for x in log_priors.tolist()],
        "raw_val_uar": round(float(raw_uar), 6),
        "calibrated_val_uar": round(float(best_uar), 6),
    }
