"""Deterministic morphology measurements for binary wrinkle masks.

This module intentionally contains no training logic.  Ground-truth and
prediction masks pass through the same functions so measurement differences
cannot come from two subtly different implementations.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from tqdm import tqdm

from src.data.loaders import create_split_loader
from src.morphometry.skeleton import morphological_skeleton
from src.models.unet import build_unet
from src.training.checkpointing import restore_model
from src.utils.device import amp_is_enabled, autocast_context, select_device
from src.utils.seed import set_reproducibility


TINY_COMPONENT_MAX_PIXELS = 20
EXPECTED_SIZE = (1024, 1024)


def sha256_file(path: Path) -> str:
    """Hash the frozen checkpoint/config evidence without modifying it."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_binary_mask(path: Path) -> np.ndarray:
    """Load a strict 1024² grayscale PNG and return a boolean array."""
    with Image.open(path) as image:
        image.load()
        if image.format != "PNG" or image.mode != "L" or image.size != EXPECTED_SIZE[::-1]:
            raise ValueError(
                f"expected PNG L {EXPECTED_SIZE[::-1]}, got "
                f"{image.format} {image.mode} {image.size}: {path}"
            )
        array = np.asarray(image, dtype=np.uint8).copy()
    values = np.unique(array)
    if not np.all(np.isin(values, (0, 255))):
        raise ValueError(f"mask is not binary 0/255 ({values.tolist()}): {path}")
    return array == 255


def face_mask_from_parsing(path: Path) -> np.ndarray:
    """Reconstruct the fixed eligible face region from labels 1 (skin) and 10 (nose)."""
    parsed = np.load(path, allow_pickle=False)
    if parsed.shape != (512, 512) or not np.issubdtype(parsed.dtype, np.integer):
        raise ValueError(f"invalid parsed label shape/dtype: {path} {parsed.shape} {parsed.dtype}")
    parsed = parsed.astype(np.int64, copy=False)
    if parsed.size == 0 or int(parsed.min()) < 0 or int(parsed.max()) > 18:
        raise ValueError(f"parsed label range outside [0,18]: {path}")
    low_resolution = (parsed == 1) | (parsed == 10)
    return np.repeat(np.repeat(low_resolution, 2, axis=0), 2, axis=1)


def weighted_skeleton_length(skeleton: np.ndarray) -> float:
    """Measure an 8-neighbor skeleton graph in pixel units.

    Each undirected horizontal/vertical edge contributes 1 and each diagonal
    edge contributes sqrt(2).  An isolated skeleton pixel contributes 1 so a
    one-pixel fragment is not silently assigned zero length.
    """
    skeleton = np.asarray(skeleton, dtype=bool)
    horizontal = np.count_nonzero(skeleton[:, :-1] & skeleton[:, 1:])
    vertical = np.count_nonzero(skeleton[:-1, :] & skeleton[1:, :])
    diagonal_a = np.count_nonzero(skeleton[:-1, :-1] & skeleton[1:, 1:])
    diagonal_b = np.count_nonzero(skeleton[:-1, 1:] & skeleton[1:, :-1])
    neighbors = ndimage.convolve(
        skeleton.astype(np.uint8),
        np.asarray([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8),
        mode="constant",
        cval=0,
    )
    isolated = np.count_nonzero(skeleton & (neighbors == 0))
    return float(horizontal + vertical + math.sqrt(2.0) * (diagonal_a + diagonal_b) + isolated)


def measure_wrinkle_mask(
    mask: np.ndarray, eligible_face: np.ndarray
) -> tuple[dict[str, float | int], np.ndarray]:
    """Extract region and topology proxies from one binary wrinkle mask.

    Density counts wrinkle pixels inside the same reconstructed face region
    for GT and prediction. Other features describe the complete input mask.
    """
    mask = np.asarray(mask)
    eligible_face = np.asarray(eligible_face)
    if mask.shape != EXPECTED_SIZE or eligible_face.shape != EXPECTED_SIZE:
        raise ValueError(f"unexpected mask/face shapes: {mask.shape}, {eligible_face.shape}")
    if mask.dtype != np.bool_ or eligible_face.dtype != np.bool_:
        raise ValueError("measure_wrinkle_mask expects boolean mask and eligible_face arrays")

    area = int(mask.sum())
    eligible_pixels = int(eligible_face.sum())
    if eligible_pixels == 0:
        raise ValueError("eligible face mask is empty")

    label_count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    component_areas = stats[1:, cv2.CC_STAT_AREA].astype(np.int64)
    skeleton = morphological_skeleton(mask)
    if bool(np.any(skeleton & ~mask)):
        raise RuntimeError("skeleton escaped the wrinkle region")

    distance = ndimage.distance_transform_edt(mask)
    thickness = 2.0 * distance[skeleton]
    neighbor_kernel = np.ones((3, 3), dtype=np.uint8)
    neighbor_kernel[1, 1] = 0
    neighbors = ndimage.convolve(
        skeleton.astype(np.uint8), neighbor_kernel, mode="constant", cval=0
    )
    endpoints = skeleton & (neighbors == 1)
    branch_pixels = skeleton & (neighbors >= 3)
    branch_clusters = cv2.connectedComponents(
        branch_pixels.astype(np.uint8), connectivity=8
    )[0] - 1

    features: dict[str, float | int] = {
        "area": area,
        "density": float(np.count_nonzero(mask & eligible_face) / eligible_pixels),
        "eligible_face_pixels": eligible_pixels,
        "component_count": int(label_count - 1),
        "skeleton_length": weighted_skeleton_length(skeleton),
        "skeleton_pixel_count": int(skeleton.sum()),
        "endpoint_count": int(endpoints.sum()),
        "branch_count": int(branch_clusters),
        "mean_thickness": float(thickness.mean()) if thickness.size else 0.0,
        "median_thickness": float(np.median(thickness)) if thickness.size else 0.0,
        "largest_component_ratio": (
            float(component_areas.max() / area) if component_areas.size and area else 0.0
        ),
        "tiny_fragment_count": int(
            np.count_nonzero(component_areas <= TINY_COMPONENT_MAX_PIXELS)
        ),
    }
    if not all(np.isfinite(float(value)) for value in features.values()):
        raise FloatingPointError(f"non-finite morphometry features: {features}")
    return features, skeleton


def measure_mask(
    mask: np.ndarray, eligible_face: np.ndarray
) -> tuple[dict[str, float | int], np.ndarray]:
    """Compatibility wrapper for historical Phase 9/10 imports."""
    return measure_wrinkle_mask(mask, eligible_face)


def segmentation_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float | int]:
    """Compute per-image foreground overlap with the established empty-mask policy."""
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    tp = int(np.count_nonzero(prediction & target))
    fp = int(np.count_nonzero(prediction & ~target))
    fn = int(np.count_nonzero(~prediction & target))
    dice_denominator = 2 * tp + fp + fn
    iou_denominator = tp + fp + fn
    return {
        "segmentation_dice": 2.0 * tp / dice_denominator if dice_denominator else 1.0,
        "segmentation_iou": tp / iou_denominator if iou_denominator else 1.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _save_binary_png(mask: np.ndarray, path: Path) -> None:
    """Atomically save a Phase 9 prediction without touching prior artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.png")
    try:
        Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(temporary, format="PNG")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def infer_prediction_masks(
    config: dict[str, Any],
    project_root: Path,
    checkpoint_path: Path,
    prediction_dir: Path,
    expected_metrics: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the frozen model once and save all 100 argmax masks for Phase 9.

    Pixel TP/FP/FN counts must exactly reproduce the persisted Phase 5 test
    evaluation. This proves checkpoint/config/inference identity before masks
    become morphometry inputs.
    """
    existing = list(prediction_dir.glob("*.png")) if prediction_dir.exists() else []
    if existing:
        raise FileExistsError(
            f"prediction directory is non-empty; refusing to overwrite: {prediction_dir}"
        )

    device = select_device(config["device"])
    set_reproducibility(int(config["seed"]))
    dataset, loader = create_split_loader(config, project_root, "test", device)
    model = build_unet(config, device)
    checkpoint = restore_model(model, checkpoint_path, device)
    model.eval()
    amp_enabled = amp_is_enabled(bool(config["amp"]), device)
    records: list[dict[str, Any]] = []

    with torch.inference_mode():
        for batch in tqdm(loader, desc="Phase 9 frozen inference", unit="sample", mininterval=1.0):
            images = batch["image"].to(device, non_blocking=True)
            targets = batch["mask"].to(device, non_blocking=True)
            with autocast_context(device, amp_enabled):
                logits = model(images)
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("frozen inference produced NaN/Inf logits")
            predictions = torch.argmax(logits, dim=1)
            for index, raw_id in enumerate(batch["id"]):
                sample_id = str(raw_id).zfill(5)
                prediction = predictions[index].cpu().numpy().astype(bool)
                target = targets[index].cpu().numpy().astype(bool)
                measured = segmentation_metrics(prediction, target)
                expected = expected_metrics[sample_id]
                actual_counts = (measured["tp"], measured["fp"], measured["fn"])
                expected_counts = tuple(int(expected[name]) for name in ("tp", "fp", "fn"))
                if actual_counts != expected_counts:
                    raise RuntimeError(
                        f"{sample_id}: inference mismatch {actual_counts} != {expected_counts}"
                    )
                destination = prediction_dir / f"{sample_id}.png"
                _save_binary_png(prediction, destination)
                records.append(
                    {
                        "id": sample_id,
                        "prediction_path": destination.relative_to(project_root).as_posix(),
                        "foreground_pixels": int(prediction.sum()),
                        **measured,
                    }
                )

    ids = [row["id"] for row in records]
    if len(dataset) != 100 or len(records) != 100 or len(set(ids)) != 100:
        raise RuntimeError(
            f"prediction coverage invalid: dataset={len(dataset)} rows={len(records)} unique={len(set(ids))}"
        )
    metadata = {
        "status": "completed",
        "samples": len(records),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "device": str(device),
        "amp": amp_enabled,
        "inference_policy": "two-class logits -> argmax; no threshold tuning",
    }
    return records, metadata

