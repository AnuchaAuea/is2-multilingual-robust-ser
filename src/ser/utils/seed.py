"""Random seed utilities for reproducible experiments across CPU, CUDA, and MPS."""

from __future__ import annotations

import os
import random


def set_seed(seed: int, deterministic: bool = False) -> int:
    """Seed Python, NumPy, and PyTorch (when installed) and return the seed."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        pass
    else:
        np.random.seed(seed)

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        pass
    else:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True)

    return seed
