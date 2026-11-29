"""Device and mixed-precision policy for the Phase 3 baseline."""

from __future__ import annotations

import torch


def select_device(requested: str) -> torch.device:
    """Honor the configured device without silently changing the experiment."""
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config requests CUDA, but torch.cuda.is_available() is false")
    return torch.device(requested)


def amp_is_enabled(configured: bool, device: torch.device) -> bool:
    """Enable AMP only when both the config and CUDA device allow it."""
    return bool(configured and device.type == "cuda")


def autocast_context(device: torch.device, enabled: bool):
    """Create the shared autocast context used by train/validation/test."""
    return torch.amp.autocast(device_type=device.type, enabled=enabled)


def create_grad_scaler(device: torch.device, enabled: bool) -> torch.amp.GradScaler:
    """Create a GradScaler using the same AMP policy as the original baseline."""
    return torch.amp.GradScaler(device.type, enabled=enabled)
