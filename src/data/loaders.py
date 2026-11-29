"""Deterministic DataLoader construction for fixed train/validation/test splits."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.dataset import WrinkleDataset
from src.data.transforms import PairedTransform, build_evaluation_transform, build_train_transform
from src.utils.config import resolve_path


SPLIT_CONFIG_KEYS = {"train": "train_csv", "val": "val_csv", "test": "test_csv"}
SPLIT_SEED_OFFSETS = {"train": 0, "val": 1, "test": 2}


def seed_worker(worker_id: int) -> None:
    """Derive NumPy/Python worker seeds from PyTorch's deterministic seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    """Build a reproducible loader without changing sampling behavior."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def create_split_loader(
    config: dict[str, Any],
    project_root: Path,
    split: str,
    device: torch.device,
    train_transform: PairedTransform | None = None,
    evaluation_transform: PairedTransform | None = None,
) -> tuple[WrinkleDataset, DataLoader]:
    """Create one dataset/loader pair from the matching fixed-split config key."""
    if split not in SPLIT_CONFIG_KEYS:
        raise ValueError(f"unknown split {split!r}; expected one of {sorted(SPLIT_CONFIG_KEYS)}")
    if split == "train":
        selected_transform = train_transform or build_train_transform(config)
    else:
        selected_transform = evaluation_transform or build_evaluation_transform()
    dataset = WrinkleDataset(
        resolve_path(config[SPLIT_CONFIG_KEYS[split]], project_root),
        project_root,
        config["image_size"],
        transform=selected_transform,
    )
    loader = create_dataloader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=split == "train",
        num_workers=config["num_workers"],
        seed=config["seed"] + SPLIT_SEED_OFFSETS[split],
        pin_memory=device.type == "cuda",
    )
    return dataset, loader


def create_train_val_loaders(
    config: dict[str, Any], project_root: Path, device: torch.device
) -> tuple[WrinkleDataset, WrinkleDataset, DataLoader, DataLoader]:
    """Create the train and validation data flow used by smoke and full training."""
    train_transform = build_train_transform(config)
    evaluation_transform = build_evaluation_transform()
    train_dataset, train_loader = create_split_loader(
        config, project_root, "train", device,
        train_transform=train_transform,
        evaluation_transform=evaluation_transform,
    )
    val_dataset, val_loader = create_split_loader(
        config, project_root, "val", device,
        train_transform=train_transform,
        evaluation_transform=evaluation_transform,
    )
    return train_dataset, val_dataset, train_loader, val_loader
