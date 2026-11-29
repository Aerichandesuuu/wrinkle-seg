"""Deterministic APPA-REAL geometry for the frozen FFHQ compatibility pilot.

The functions operate only on official ``_face.jpg`` crops and released MAT
metadata.  They do not detect faces, infer new landmarks, or alter raw files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.io import loadmat


MODEL_SIZE = 1024
LANDMARK_COUNT = 29
RELEASED_CROP_MARGIN = 0.40


@dataclass(frozen=True)
class StandardizationGeometry:
    """Record the aspect-preserving resize and symmetric black padding."""

    source_width: int
    source_height: int
    resized_width: int
    resized_height: int
    pad_left: int
    pad_top: int
    scale_x: float
    scale_y: float


@dataclass(frozen=True)
class ReleasedLandmarks:
    """Landmark coordinates mapped from the rotated detector canvas to face crop."""

    valid: bool
    points_face_crop: np.ndarray | None
    visibility_flags: np.ndarray | None
    rotation_degrees: float
    face_location: np.ndarray
    confidence: float
    mapping_note: str


def load_official_face_rgb(path: Path) -> np.ndarray:
    """Decode an official face crop and deterministically convert it to RGB."""
    with Image.open(path) as image:
        image.load()
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def standardize_face_crop(
    image_rgb: np.ndarray, output_size: int = MODEL_SIZE
) -> tuple[np.ndarray, StandardizationGeometry]:
    """Preserve aspect ratio, black-pad to square, and resize RGB bilinearly.

    PIL bilinear interpolation matches the intended continuous-image geometry;
    no photometric normalization beyond the existing [0,1] tensor conversion
    is performed here.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError(f"expected uint8 RGB HxWx3, got {image_rgb.shape} {image_rgb.dtype}")
    height, width = image_rgb.shape[:2]
    if width <= 0 or height <= 0:
        raise ValueError("empty source image")
    scale = min(output_size / width, output_size / height)
    resized_width = max(1, min(output_size, int(round(width * scale))))
    resized_height = max(1, min(output_size, int(round(height * scale))))
    resized = np.asarray(
        Image.fromarray(image_rgb, mode="RGB").resize(
            (resized_width, resized_height), resample=Image.Resampling.BILINEAR
        ),
        dtype=np.uint8,
    )
    pad_left = (output_size - resized_width) // 2
    pad_top = (output_size - resized_height) // 2
    canvas = np.zeros((output_size, output_size, 3), dtype=np.uint8)
    canvas[pad_top : pad_top + resized_height, pad_left : pad_left + resized_width] = resized
    geometry = StandardizationGeometry(
        source_width=width,
        source_height=height,
        resized_width=resized_width,
        resized_height=resized_height,
        pad_left=pad_left,
        pad_top=pad_top,
        scale_x=resized_width / width,
        scale_y=resized_height / height,
    )
    return canvas, geometry


def standardize_binary_mask(
    mask: np.ndarray, geometry: StandardizationGeometry, output_size: int = MODEL_SIZE
) -> np.ndarray:
    """Apply the recorded image geometry to a binary mask using nearest only."""
    if mask.shape != (geometry.source_height, geometry.source_width):
        raise ValueError(f"mask/source mismatch: {mask.shape} vs {geometry}")
    resized = cv2.resize(
        mask.astype(np.uint8),
        (geometry.resized_width, geometry.resized_height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    canvas = np.zeros((output_size, output_size), dtype=bool)
    canvas[
        geometry.pad_top : geometry.pad_top + geometry.resized_height,
        geometry.pad_left : geometry.pad_left + geometry.resized_width,
    ] = resized
    return canvas


def transform_points_to_standardized(
    points: np.ndarray, geometry: StandardizationGeometry
) -> np.ndarray:
    """Map face-crop coordinates through the exact standardization geometry."""
    mapped = np.asarray(points, dtype=np.float64).copy()
    mapped[:, 0] = mapped[:, 0] * geometry.scale_x + geometry.pad_left
    mapped[:, 1] = mapped[:, 1] * geometry.scale_y + geometry.pad_top
    return mapped


def load_released_landmarks(
    mat_path: Path, face_crop_size: tuple[int, int]
) -> ReleasedLandmarks:
    """Parse and map the released 29-point vector without fabricating values.

    The released vector has 87 entries: 29 x coordinates, 29 y coordinates,
    and 29 binary visibility/occlusion flags. Coordinates are on the rotated
    detector canvas. The official crop is the detector box plus the documented
    40% margin, so the mapping normalizes that crop rectangle to the actual
    released face-crop dimensions. Phase 13 validates this interpretation with
    explicit overlays before it may be used for support masking.
    """
    payload = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    info = payload["fileinfo"]
    valid = bool(int(getattr(info, "valid_landmarks")))
    location = np.asarray(getattr(info, "face_location"), dtype=np.float64).ravel()
    rotation = float(getattr(info, "rotation"))
    confidence = float(getattr(info, "landmarks_conf"))
    if location.size < 4:
        raise ValueError(f"invalid face_location in {mat_path}: {location}")
    vector = np.asarray(getattr(info, "p", []), dtype=np.float64).ravel()
    if not valid:
        return ReleasedLandmarks(
            False,
            None,
            None,
            rotation,
            location,
            confidence,
            "released valid_landmarks=0; no coordinates fabricated",
        )
    if vector.size != LANDMARK_COUNT * 3:
        raise ValueError(f"valid landmark vector must have 87 values: {mat_path} {vector.shape}")
    x = vector[:LANDMARK_COUNT]
    y = vector[LANDMARK_COUNT : 2 * LANDMARK_COUNT]
    flags = vector[2 * LANDMARK_COUNT :]
    if not np.isin(flags, (0.0, 1.0)).all():
        raise ValueError(f"landmark flags are not binary in {mat_path}")
    x1, y1, x2, y2 = location[:4]
    box_width = x2 - x1
    box_height = y2 - y1
    if box_width <= 0 or box_height <= 0:
        raise ValueError(f"invalid released detector box in {mat_path}: {location[:4]}")
    crop_left = x1 - RELEASED_CROP_MARGIN * box_width
    crop_top = y1 - RELEASED_CROP_MARGIN * box_height
    crop_width = (1.0 + 2.0 * RELEASED_CROP_MARGIN) * box_width
    crop_height = (1.0 + 2.0 * RELEASED_CROP_MARGIN) * box_height
    face_width, face_height = face_crop_size
    points = np.column_stack(
        (
            (x - crop_left) * face_width / crop_width,
            (y - crop_top) * face_height / crop_height,
        )
    )
    return ReleasedLandmarks(
        True,
        points,
        flags.astype(np.uint8),
        rotation,
        location,
        confidence,
        "p=[29 x,29 y,29 binary flags]; detector box + documented 40% margin mapped to released crop",
    )


def landmark_mapping_diagnostics(
    landmarks: ReleasedLandmarks, face_crop_size: tuple[int, int]
) -> dict[str, float | int | bool]:
    """Quantify whether mapped points lie within the released face crop."""
    if not landmarks.valid or landmarks.points_face_crop is None:
        return {"valid": False, "point_count": 0, "inside_count": 0, "inside_ratio": 0.0}
    width, height = face_crop_size
    points = landmarks.points_face_crop
    inside = (
        (points[:, 0] >= 0)
        & (points[:, 0] < width)
        & (points[:, 1] >= 0)
        & (points[:, 1] < height)
    )
    return {
        "valid": True,
        "point_count": int(len(points)),
        "inside_count": int(inside.sum()),
        "inside_ratio": float(inside.mean()),
        "x_min": float(points[:, 0].min()),
        "x_max": float(points[:, 0].max()),
        "y_min": float(points[:, 1].min()),
        "y_max": float(points[:, 1].max()),
    }


def landmark_face_support(
    face_crop_size: tuple[int, int], points: np.ndarray
) -> np.ndarray:
    """Create a fixed approximate landmark-guided face support ellipse.

    The landmark bounding box anchors the ellipse. Fixed margins extend it by
    12% laterally, 65% above the top landmarks for forehead coverage, and 8%
    below the lowest landmark. This is an engineering support region—not a
    skin mask, FFHQ parsing mask, or anatomical ground truth.
    """
    width, height = face_crop_size
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (LANDMARK_COUNT, 2) or not np.isfinite(points).all():
        raise ValueError(f"invalid points for support: {points.shape}")
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    landmark_width = max(1.0, x_max - x_min)
    landmark_height = max(1.0, y_max - y_min)
    left = x_min - 0.12 * landmark_width
    right = x_max + 0.12 * landmark_width
    top = y_min - 0.65 * landmark_height
    bottom = y_max + 0.08 * landmark_height
    left = float(np.clip(left, 0, width - 1))
    right = float(np.clip(right, 0, width - 1))
    top = float(np.clip(top, 0, height - 1))
    bottom = float(np.clip(bottom, 0, height - 1))
    if right <= left or bottom <= top:
        raise ValueError("degenerate landmark support ellipse")
    mask = np.zeros((height, width), dtype=np.uint8)
    center = (int(round((left + right) / 2)), int(round((top + bottom) / 2)))
    axes = (
        max(1, int(round((right - left) / 2))),
        max(1, int(round((bottom - top) / 2))),
    )
    cv2.ellipse(mask, center, axes, 0.0, 0.0, 360.0, color=1, thickness=-1)
    return mask.astype(bool)


def apply_face_support(image_rgb: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Black pixels outside an approximate support without changing inside RGB."""
    if support.shape != image_rgb.shape[:2] or support.dtype != np.bool_:
        raise ValueError("support must be boolean and match the RGB spatial shape")
    result = np.zeros_like(image_rgb)
    result[support] = image_rgb[support]
    return result

