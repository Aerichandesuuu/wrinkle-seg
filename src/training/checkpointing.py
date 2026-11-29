"""Checkpoint persistence and Phase 3 compatibility loading."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


def build_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_dice: float,
    config: dict[str, Any],
    epoch_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Create the unchanged Phase 3 checkpoint schema."""
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_dice": best_val_dice,
        "config": config,
        "epoch_metrics": epoch_metrics,
    }


def save_checkpoint(checkpoint: dict[str, Any], path: Path) -> None:
    """Atomically save a checkpoint so interrupted writes cannot corrupt it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(path: Path, map_location: torch.device | str) -> dict[str, Any]:
    """Load current or legacy Phase 3 checkpoints without rewriting them.

    Completed Phase 3 files use a dictionary with `model_state_dict`. A plain
    state-dict fallback is accepted for older exports while returning the same
    normalized interface to evaluators.
    """
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"checkpoint must be a dictionary: {path}")
    if "model_state_dict" in payload:
        return payload
    if payload and all(isinstance(value, torch.Tensor) for value in payload.values()):
        return {"model_state_dict": payload, "epoch": None, "best_val_dice": None}
    raise ValueError(f"unsupported checkpoint schema: {path}")


def restore_model(
    model: torch.nn.Module, path: Path, map_location: torch.device | str
) -> dict[str, Any]:
    """Load model weights and return checkpoint metadata for reporting."""
    checkpoint = load_checkpoint(path, map_location)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint
