"""Pure-Python/NumPy training schedule, early stopping, and epoch metric helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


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
