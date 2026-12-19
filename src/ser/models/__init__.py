"""Baseline and proposed multilingual robust Speech Emotion Recognition models."""

from ser.models.proposed import MultiTaskSERConfig, build_multitask_ser_model

__all__ = [
    "MultiTaskSERConfig",
    "build_multitask_ser_model",
]
