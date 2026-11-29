"""Canonical Wrinkle-Based Aging Level (WBAL) implementation.

WBAL compares two already-computed whole-face morphometry values with the
frozen 100-image Phase-9 prediction distribution. It does not load age labels,
run inference, alter ROIs, or tune cutoffs.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config.paths import WBAL_REFERENCE
from src.config.assets import verify_wbal_reference


DEPRECATED_WAI_STATUS = "DEPRECATED_EXPLORATORY_SCORE"
WBAL_LABELS = {
    0: {"label_en": "MINIMAL", "label_vi": "Rất thấp"},
    1: {"label_en": "MILD", "label_vi": "Nhẹ"},
    2: {"label_en": "MODERATE", "label_vi": "Trung bình"},
    3: {"label_en": "HIGH", "label_vi": "Cao"},
}
ROI_DISPLAY_NAMES = {
    "forehead": "forehead band",
    "left_eye": "image-left periocular band",
    "right_eye": "image-right periocular band",
    "left_cheek": "image-left cheek band",
    "right_cheek": "image-right cheek band",
    "mouth": "mouth/perioral band",
    "chin": "chin/lower-face band",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_wbal_reference(phase9_csv: Path = WBAL_REFERENCE) -> dict[str, Any]:
    """Load only the two frozen Phase-9 prediction features used by WBAL."""
    source = Path(phase9_csv).resolve()
    verify_wbal_reference(source)
    phase9 = pd.read_csv(source)
    if len(phase9) != 100:
        raise ValueError(f"expected 100 frozen FFHQ reference rows, got {len(phase9)}")
    required = {"pred_density", "pred_skeleton_length"}
    missing = required.difference(phase9.columns)
    if missing:
        raise ValueError(f"Phase-9 reference is missing columns: {sorted(missing)}")
    if "id" in phase9 and phase9["id"].astype(str).nunique() != 100:
        raise ValueError("Phase-9 WBAL reference IDs must be 100 unique samples")
    reference: dict[str, Any] = {
        "global_density": phase9["pred_density"].to_numpy(dtype=np.float64),
        "global_skeleton_length": phase9["pred_skeleton_length"].to_numpy(
            dtype=np.float64
        ),
        "metadata": {
            "source": source.name,
            "sha256": _sha256(source),
            "sample_count": 100,
            "features": ["pred_density", "pred_skeleton_length"],
            "frozen": True,
        },
    }
    for name in ("global_density", "global_skeleton_length"):
        values = reference[name]
        if values.size != 100 or not np.isfinite(values).all():
            raise ValueError(f"invalid WBAL reference feature: {name}")
    return reference


def compute_empirical_percentile(value: float, reference: np.ndarray) -> float:
    """Return the deterministic empirical midrank percentile in [0, 100]."""
    values = np.asarray(reference, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0 or not np.isfinite(value):
        raise ValueError("value and empirical reference must be finite and non-empty")
    below = int(np.count_nonzero(values < value))
    equal = int(np.count_nonzero(values == value))
    percentile = 100.0 * (below + 0.5 * equal) / values.size
    return float(np.clip(percentile, 0.0, 100.0))


def compute_wrinkle_burden_percentile(
    density: float,
    skeleton_length: float,
    reference_distributions: dict[str, Any],
) -> dict[str, float]:
    """Average unweighted density and skeleton-length percentiles."""
    density_percentile = compute_empirical_percentile(
        density, reference_distributions["global_density"]
    )
    skeleton_length_percentile = compute_empirical_percentile(
        skeleton_length, reference_distributions["global_skeleton_length"]
    )
    burden = float(np.mean([density_percentile, skeleton_length_percentile]))
    if not 0.0 <= burden <= 100.0:
        raise RuntimeError(f"burden percentile escaped [0,100]: {burden}")
    return {
        "density_percentile": density_percentile,
        "skeleton_length_percentile": skeleton_length_percentile,
        "burden_percentile": burden,
    }


def assign_wbal_grade(burden_percentile: float) -> dict[str, int | str]:
    """Map frozen reference-relative quartiles to WBAL Grades 0-3."""
    if not 0.0 <= burden_percentile <= 100.0:
        raise ValueError(f"burden percentile must be in [0,100], got {burden_percentile}")
    if burden_percentile < 25.0:
        grade = 0
    elif burden_percentile < 50.0:
        grade = 1
    elif burden_percentile < 75.0:
        grade = 2
    else:
        grade = 3
    return {"grade": grade, **WBAL_LABELS[grade]}


def rank_roi_burden(
    roi_features: dict[str, dict[str, float | int]],
) -> list[dict[str, float | int | str]]:
    """Rank heuristic ROI bands for interpretation; this does not affect WBAL."""
    missing = set(ROI_DISPLAY_NAMES).difference(roi_features)
    if missing:
        raise ValueError(f"missing ROI features: {sorted(missing)}")
    rows = [
        {
            "roi": roi,
            "display_name": ROI_DISPLAY_NAMES[roi],
            "area": int(roi_features[roi]["area"]),
            "density": float(roi_features[roi]["density"]),
            "skeleton_length": float(roi_features[roi]["skeleton_length"]),
        }
        for roi in ROI_DISPLAY_NAMES
    ]
    rows.sort(key=lambda row: (-float(row["density"]), str(row["roi"])))
    return [{"rank": index, **row} for index, row in enumerate(rows, start=1)]


def compute_wbal(
    whole_face: dict[str, float | int],
    roi_features: dict[str, dict[str, float | int]],
    reference_distributions: dict[str, Any],
) -> dict[str, Any]:
    """Compute the primary project-specific ordinal wrinkle-burden grade."""
    density = float(whole_face["density"])
    skeleton_length = float(whole_face["skeleton_length"])
    percentiles = compute_wrinkle_burden_percentile(
        density, skeleton_length, reference_distributions
    )
    grade = assign_wbal_grade(percentiles["burden_percentile"])
    reference_metadata = dict(reference_distributions.get("metadata", {}))
    reference_metadata.setdefault("sample_count", len(reference_distributions["global_density"]))
    reference_metadata.setdefault("features", ["pred_density", "pred_skeleton_length"])
    return {
        "method": "WBAL",
        "primary_aging_output": "WBAL",
        "reference_domain": "FFHQ Phase-9 frozen prediction distribution",
        "reference_sample_count": int(reference_metadata["sample_count"]),
        "reference_features": list(reference_metadata["features"]),
        "reference_metadata": reference_metadata,
        "percentile_method": (
            "empirical midrank: 100*(count(reference < value) + "
            "0.5*count(reference == value))/n"
        ),
        "density": density,
        "density_percentile": percentiles["density_percentile"],
        "skeleton_length": skeleton_length,
        "skeleton_length_percentile": percentiles["skeleton_length_percentile"],
        "burden_percentile": percentiles["burden_percentile"],
        **grade,
        "grade_cutoffs": {
            "name": "REFERENCE-RELATIVE QUARTILE CUTS",
            "grade_0": "0 <= percentile < 25",
            "grade_1": "25 <= percentile < 50",
            "grade_2": "50 <= percentile < 75",
            "grade_3": "75 <= percentile <= 100",
            "clinical_cutoffs": False,
        },
        "top_roi_regions": rank_roi_burden(roi_features),
        "roi_role": "interpretation only; ROI metrics do not affect WBAL",
        "whole_face_area_role": "reported only; excluded from WBAL to avoid double-counting density",
        "old_wai_status": DEPRECATED_WAI_STATUS,
        "scientific_boundary": (
            "Project-specific relative ordinal grading based on predicted wrinkle burden. "
            "Not chronological age, biological age, a clinical skin-aging score, a "
            "dermatologist severity grade, or a validated aging scale."
        ),
        "scientific_boundary_metadata": {
            "project_relative": True,
            "chronological_age": False,
            "clinical_score": False,
            "validated_aging_scale": False,
        },
    }

