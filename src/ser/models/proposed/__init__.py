"""Proposed noise- and channel-robust multilingual SER model architectures."""

from ser.models.proposed.multitask_ser import MultiTaskSERConfig, build_multitask_ser_model

__all__ = [
    "MultiTaskSERConfig",
    "build_multitask_ser_model",
]
