"""Deterministic face-parsing-guided ROI definitions for Phase 10.

The parsing maps do not provide wrinkle ROIs directly.  Eye/brow and mouth/lip
labels therefore anchor horizontal bands, while the label-1/10 face support
clips every ROI.  Left/right always means image-left/image-right; this avoids
silently changing convention when parsed semantic side labels swap with pose.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.morphometry.whole_face import measure_wrinkle_mask


ROI_NAMES = (
    "forehead",
    "left_eye",
    "right_eye",
    "left_cheek",
    "right_cheek",
    "mouth",
    "chin",
)

ROI_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "forehead": (230, 25, 75),
    "left_eye": (60, 180, 75),
    "right_eye": (0, 130, 200),
    "left_cheek": (245, 130, 48),
    "right_cheek": (145, 30, 180),
    "mouth": (70, 240, 240),
    "chin": (240, 50, 230),
}


@dataclass(frozen=True)
class ROIResult:
    """Seven disjoint masks plus validation metadata for one parsed face."""

    masks: dict[str, np.ndarray]
    face_support: np.ndarray
    metadata: dict[str, Any]


def _median_anchor(parsed: np.ndarray, labels: tuple[int, ...], axis: int) -> float | None:
    coordinates = np.where(np.isin(parsed, labels))[axis]
    return float(np.median(coordinates) * 2.0 + 0.5) if coordinates.size else None


def _ordered_boundaries(eye_y: float, mouth_y: float, y0: int, height: int) -> tuple[int, int, int, int]:
    """Turn semantic anchors into stable bands with minimum separation."""
    top = float(y0)
    bottom = float(y0 + height)
    forehead_end = np.clip(eye_y - 0.06 * height, top + 0.15 * height, top + 0.36 * height)
    eye_end = np.clip(eye_y + 0.14 * height, forehead_end + 0.08 * height, top + 0.55 * height)
    mouth_start = np.clip(mouth_y - 0.14 * height, eye_end + 0.08 * height, top + 0.72 * height)
    chin_start = np.clip(mouth_y + 0.12 * height, mouth_start + 0.08 * height, top + 0.90 * height)
    values = tuple(int(round(value)) for value in (forehead_end, eye_end, mouth_start, chin_start))
    if not (y0 < values[0] < values[1] < values[2] < values[3] < bottom):
        raise RuntimeError(f"invalid ordered ROI boundaries: {values}, bbox={y0}:{bottom}")
    return values


def define_rois(parsed_path: Path) -> ROIResult:
    """Build a reproducible seven-way partition of the parsed face support.

    Labels 2–5 anchor the eye/brow height and labels 11–13 anchor the mouth/lip
    height. Missing anchors use documented face-box-relative fallbacks.  All
    ROI masks are clipped to the full label-1/10 support, not rectangular crops.
    """
    parsed = np.load(parsed_path, allow_pickle=False)
    if parsed.shape != (512, 512) or not np.issubdtype(parsed.dtype, np.integer):
        raise ValueError(f"invalid parsed label: {parsed_path} {parsed.shape} {parsed.dtype}")
    parsed = parsed.astype(np.int64, copy=False)
    if parsed.size == 0 or int(parsed.min()) < 0 or int(parsed.max()) > 18:
        raise ValueError(f"parsed labels outside expected [0,18]: {parsed_path}")

    face_low = (parsed == 1) | (parsed == 10)
    face_support = np.repeat(np.repeat(face_low, 2, axis=0), 2, axis=1)
    ys, xs = np.where(face_support)
    if not xs.size:
        raise ValueError(f"empty labels-1/10 face support: {parsed_path}")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    width, height = x1 - x0, y1 - y0
    if width < 128 or height < 128:
        raise ValueError(f"implausibly small face support bbox: {parsed_path} {(x0,y0,x1,y1)}")

    eye_anchor = _median_anchor(parsed, (2, 3, 4, 5), axis=0)
    mouth_anchor = _median_anchor(parsed, (11, 12, 13), axis=0)
    nose_x = _median_anchor(parsed, (10,), axis=1)
    eye_fallback = eye_anchor is None
    mouth_fallback = mouth_anchor is None
    eye_y = eye_anchor if eye_anchor is not None else y0 + 0.32 * height
    mouth_y = mouth_anchor if mouth_anchor is not None else y0 + 0.74 * height
    boundaries = _ordered_boundaries(eye_y, mouth_y, y0, height)
    forehead_end, eye_end, mouth_start, chin_start = boundaries
    mid_x = int(round((x0 + x1) / 2.0))

    yy, xx = np.indices(face_support.shape)
    masks = {
        "forehead": face_support & (yy < forehead_end),
        "left_eye": face_support & (yy >= forehead_end) & (yy < eye_end) & (xx < mid_x),
        "right_eye": face_support & (yy >= forehead_end) & (yy < eye_end) & (xx >= mid_x),
        "left_cheek": face_support & (yy >= eye_end) & (yy < mouth_start) & (xx < mid_x),
        "right_cheek": face_support & (yy >= eye_end) & (yy < mouth_start) & (xx >= mid_x),
        "mouth": face_support & (yy >= mouth_start) & (yy < chin_start),
        "chin": face_support & (yy >= chin_start),
    }

    stack = np.stack([masks[name] for name in ROI_NAMES], axis=0)
    overlap_pixels = int(np.count_nonzero(stack.sum(axis=0) > 1))
    uncovered_pixels = int(np.count_nonzero(face_support & ~stack.any(axis=0)))
    outside_pixels = int(np.count_nonzero(stack.any(axis=0) & ~face_support))
    if overlap_pixels or uncovered_pixels or outside_pixels:
        raise RuntimeError(
            f"ROI partition invalid: overlap={overlap_pixels}, uncovered={uncovered_pixels}, outside={outside_pixels}"
        )

    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        face_support.astype(np.uint8), connectivity=8
    )
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.int64)
    largest_fraction = float(areas.max() / areas.sum()) if areas.size else 0.0
    eye_norm = float((eye_y - y0) / height)
    mouth_norm = float((mouth_y - y0) / height)
    nose_norm = float((nose_x - x0) / width) if nose_x is not None else 0.5
    pose_or_anchor_flag = bool(
        eye_fallback
        or mouth_fallback
        or not 0.22 <= eye_norm <= 0.40
        or not 0.65 <= mouth_norm <= 0.82
        or abs(nose_norm - 0.5) > 0.18
    )
    fragmented_support_flag = bool(component_count - 1 > 1 and largest_fraction < 0.80)
    face_pixels = int(face_support.sum())
    roi_pixels = {name: int(masks[name].sum()) for name in ROI_NAMES}
    too_small = [name for name, area in roi_pixels.items() if area < 0.01 * face_pixels]
    if too_small:
        raise RuntimeError(f"ROI area below 1% of face support: {parsed_path} {too_small}")

    metadata = {
        "bbox_x0": x0,
        "bbox_y0": y0,
        "bbox_x1": x1,
        "bbox_y1": y1,
        "bbox_width": width,
        "bbox_height": height,
        "mid_x": mid_x,
        "eye_anchor_y": float(eye_y),
        "mouth_anchor_y": float(mouth_y),
        "nose_anchor_x": float(nose_x) if nose_x is not None else None,
        "eye_anchor_normalized": eye_norm,
        "mouth_anchor_normalized": mouth_norm,
        "nose_anchor_normalized": nose_norm,
        "eye_anchor_fallback": eye_fallback,
        "mouth_anchor_fallback": mouth_fallback,
        "forehead_end_y": forehead_end,
        "eye_end_y": eye_end,
        "mouth_start_y": mouth_start,
        "chin_start_y": chin_start,
        "face_pixel_count": face_pixels,
        "face_component_count": int(component_count - 1),
        "largest_face_component_fraction": largest_fraction,
        "pose_or_anchor_flag": pose_or_anchor_flag,
        "fragmented_or_multiface_suspected": fragmented_support_flag,
        "roi_overlap_pixels": overlap_pixels,
        "roi_uncovered_face_pixels": uncovered_pixels,
        "roi_outside_face_pixels": outside_pixels,
        **{f"{name}_pixel_count": value for name, value in roi_pixels.items()},
    }
    return ROIResult(masks=masks, face_support=face_support, metadata=metadata)


def build_wrinkle_rois(parsed_path: Path) -> ROIResult:
    """Stable public adapter for the unchanged Phase-10 ROI geometry."""
    return define_rois(parsed_path)


def measure_roi_morphometry(
    prediction: np.ndarray, roi_masks: dict[str, np.ndarray]
) -> dict[str, dict[str, float | int]]:
    """Measure one prediction inside each unchanged Phase-10 ROI support."""
    return {
        name: measure_wrinkle_mask(prediction & support, support)[0]
        for name, support in roi_masks.items()
    }


def roi_label_map(result: ROIResult) -> np.ndarray:
    """Encode the seven masks as 1..7 for visual overlays."""
    labels = np.zeros(result.face_support.shape, dtype=np.uint8)
    for index, name in enumerate(ROI_NAMES, start=1):
        labels[result.masks[name]] = index
    return labels


def colorize_roi_map(result: ROIResult) -> np.ndarray:
    """Return a black-background RGB map with one fixed color per ROI."""
    color = np.zeros((*result.face_support.shape, 3), dtype=np.uint8)
    for name in ROI_NAMES:
        color[result.masks[name]] = ROI_COLORS_RGB[name]
    return color

