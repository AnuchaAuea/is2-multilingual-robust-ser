"""Training loops, class-balanced losses, checkpointing, and Hugging Face Hub upload."""

from ser.training.losses import (
    build_multitask_loss,
    compute_class_weights,
    compute_class_weights_from_manifest,
)
from ser.training.strategy import EarlyStoppingState, cosine_lr_multiplier, quick_epoch_metrics
from ser.training.trainer import MultiTaskTrainer

__all__ = [
    "EarlyStoppingState",
    "MultiTaskTrainer",
    "build_multitask_loss",
    "compute_class_weights",
    "compute_class_weights_from_manifest",
    "cosine_lr_multiplier",
    "quick_epoch_metrics",
]
