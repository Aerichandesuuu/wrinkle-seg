"""Reproducibility settings shared by training and evaluation."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_reproducibility(seed: int) -> None:
    """Seed Python, NumPy, PyTorch and CUDA and request deterministic kernels.

    CUDA operations without a deterministic implementation are warnings rather
    than silent fallbacks; this matches the completed Phase 3 baseline policy.
    """
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
