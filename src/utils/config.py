"""Configuration and project-path helpers for the supervised baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_CONFIG_KEYS = {
    "seed",
    "image_size",
    "input_channels",
    "num_classes",
    "base_channels",
    "bilinear",
    "train_csv",
    "val_csv",
    "test_csv",
    "batch_size",
    "epochs",
    "learning_rate",
    "optimizer",
    "num_workers",
    "amp",
    "device",
    "normalization",
    "ce_weight",
    "dice_weight",
    "dice_smooth",
    "checkpoint_dir",
    "output_dir",
    "visualization_samples",
    "all_background_patience",
}


def load_config(path: Path) -> dict[str, Any]:
    """Load and guard the Phase 3 configuration.

    The validation keeps baseline-defining choices explicit so a malformed or
    edited config cannot silently turn a structural refactor into an experiment.
    """
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"config must be a mapping: {path}")

    missing = REQUIRED_CONFIG_KEYS.difference(config)
    if missing:
        raise ValueError(f"config missing keys: {sorted(missing)}")
    if config["seed"] != 42 or config["image_size"] != 1024:
        raise ValueError("Phase 03 requires seed=42 and image_size=1024")
    if config["normalization"] != "zero_one":
        raise ValueError("Phase 03 baseline supports only fixed [0,1] normalization")
    if config["optimizer"] != "Adam":
        raise ValueError("Phase 03 baseline config must use Adam")
    return config


def resolve_path(path_text: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    """Resolve a config/CLI path relative to the repository root."""
    path = Path(path_text)
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def project_relative_text(path: Path, project_root: Path = PROJECT_ROOT) -> str:
    """Return a portable project-relative path when the target is inside the repo."""
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return "external/" + path.name
