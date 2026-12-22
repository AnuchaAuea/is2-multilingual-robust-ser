"""Training loops, class-balanced losses, checkpointing, and Hugging Face Hub upload."""

from ser.training.losses import (
    build_multitask_loss,
    compute_class_weights,
    compute_class_weights_from_manifest,
)
from ser.training.strategy import (
    EarlyStoppingState,
    compute_corpus_sample_weights,
    compute_language_sample_weights,
    cosine_lr_multiplier,
    ema_decay_at,
    expected_label_counts,
    macro_recall,
    quick_epoch_metrics,
    staged_cosine_lr_multiplier,
    tune_logit_prior_tau,
)
from ser.training.trainer import MultiTaskTrainer

__all__ = [
    "EarlyStoppingState",
    "MultiTaskTrainer",
    "build_multitask_loss",
    "compute_class_weights",
    "compute_class_weights_from_manifest",
    "compute_corpus_sample_weights",
    "compute_language_sample_weights",
    "cosine_lr_multiplier",
    "ema_decay_at",
    "expected_label_counts",
    "macro_recall",
    "quick_epoch_metrics",
    "staged_cosine_lr_multiplier",
    "tune_logit_prior_tau",
]
