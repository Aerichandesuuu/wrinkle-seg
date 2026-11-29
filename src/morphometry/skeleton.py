"""Neutral home for the exact morphology-skeleton algorithm used since Phase 4."""

from __future__ import annotations

import cv2
import numpy as np


def morphological_skeleton(mask: np.ndarray) -> np.ndarray:
    """Return the deterministic 1-pixel skeleton using unchanged OpenCV operations."""
    current = np.asarray(mask, dtype=bool).astype(np.uint8) * 255
    skeleton = np.zeros_like(current)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(current) > 0:
        opened = cv2.morphologyEx(current, cv2.MORPH_OPEN, element)
        skeleton = cv2.bitwise_or(skeleton, cv2.subtract(current, opened))
        current = cv2.erode(current, element)
    return skeleton > 0

