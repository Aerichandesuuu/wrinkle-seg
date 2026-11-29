"""General single-image core pipeline ending in the primary WBAL output.

This module composes already-validated components.  It does not train, tune a
threshold, change model weights, or interpret WBAL as chronological/clinical age.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from src.data.transforms import image_to_tensor
from src.aging.wbal import compute_wbal, load_wbal_reference
from src.config.paths import (
    PARSER_CHECKPOINT,
    PARSER_CHECKPOINT_SHA256,
    PARSER_COMMIT,
    PARSER_SOURCE,
    PROJECT_ROOT,
    SEGMENTATION_CHECKPOINT,
    SEGMENTATION_CHECKPOINT_SHA256,
    SEGMENTATION_CONFIG,
    WBAL_REFERENCE,
    RUNTIME_ROOT,
)
from src.config.assets import verify_runtime_assets
from src.morphometry.whole_face import measure_wrinkle_mask
from src.morphometry.roi import (
    ROI_NAMES,
    ROIResult,
    build_wrinkle_rois,
    colorize_roi_map,
    measure_roi_morphometry,
)
from src.models.unet import build_unet
from src.preprocessing.appa_compatibility import (
    StandardizationGeometry,
    load_official_face_rgb,
    standardize_binary_mask,
    standardize_face_crop,
)
from src.preprocessing.face_parser_bridge import FaceParserBridge, support_from_parsing
from src.training.checkpointing import restore_model
from src.utils.config import load_config, project_relative_text, resolve_path
from src.utils.device import amp_is_enabled, autocast_context, select_device
from src.utils.io import (
    atomic_csv as _atomic_csv,
    atomic_json as _atomic_json,
    atomic_npy as _atomic_npy,
    atomic_text as _atomic_text,
    save_png as _save_png,
)
from src.utils.seed import set_reproducibility


OUTPUT_ROOT = RUNTIME_ROOT
DEFAULT_REPORT = None
CONFIG_PATH = SEGMENTATION_CONFIG
WRINKLE_CHECKPOINT = SEGMENTATION_CHECKPOINT
WRINKLE_SHA256 = SEGMENTATION_CHECKPOINT_SHA256
PARSER_SHA256 = PARSER_CHECKPOINT_SHA256
PHASE9_REFERENCE = WBAL_REFERENCE
MIN_SUPPORT_RATIO = 0.04
EXPECTED_PYTHON = (3, 10, 20)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def _verify_phase19_path(path: Path, expected_root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(expected_root.resolve())
    except ValueError as error:
        raise ValueError(f"output must stay inside {expected_root}: {resolved}") from error
    return resolved


def _verify_environment_and_artifacts(input_mode: str) -> dict[str, Any]:
    """Enforce frozen files and runtime before preprocessing or model loading."""
    if sys.version_info[:3] != EXPECTED_PYTHON:
        raise RuntimeError(f"Application requires Python 3.10.20, got {sys.version.split()[0]}")
    evidence = verify_runtime_assets(input_mode)
    return {**evidence, "python": sys.version.split()[0],
            "python_executable": Path(sys.executable).name, "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available())}


def runtime_relative_text(path: Path) -> str:
    """Export runtime-root-relative artifact names so custom output roots remain usable."""
    return Path(path).resolve().relative_to(OUTPUT_ROOT.resolve()).as_posix()


def _load_standardized_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        image.load()
        if image.format not in {"PNG", "JPEG"}:
            raise ValueError(f"standardized input must be PNG/JPEG, got {image.format}")
        if image.mode != "RGB":
            raise ValueError(f"standardized input must already be RGB, got mode={image.mode}")
        if image.size != (1024, 1024):
            raise ValueError(f"standardized input must be 1024x1024, got {image.size}")
        return np.asarray(image, dtype=np.uint8).copy()


def _standardize_parsing(
    parsing_512: np.ndarray, geometry: StandardizationGeometry
) -> np.ndarray:
    """Map all parser labels through the same nearest-neighbor square geometry."""
    native = cv2.resize(
        parsing_512.astype(np.uint8),
        (geometry.source_width, geometry.source_height),
        interpolation=cv2.INTER_NEAREST,
    )
    resized = cv2.resize(
        native,
        (geometry.resized_width, geometry.resized_height),
        interpolation=cv2.INTER_NEAREST,
    )
    canvas = np.zeros((1024, 1024), dtype=np.uint8)
    canvas[
        geometry.pad_top : geometry.pad_top + geometry.resized_height,
        geometry.pad_left : geometry.pad_left + geometry.resized_width,
    ] = resized
    # Phase-10 ROI code consumes a 512 map and expands it exactly 2x.
    return cv2.resize(canvas, (512, 512), interpolation=cv2.INTER_NEAREST)


def _align_rois_to_exact_support(result: ROIResult, support: np.ndarray) -> ROIResult:
    """Apply Phase-10 boundaries to the exact 1024 parser-bridge support.

    Phase 10 expands a 512 parsing map by integer repeat.  The bridge preserves
    its direct 1024 nearest-neighbor support instead, so this adapter keeps the
    already-derived anchors/boundaries while preventing a 512 round-trip from
    changing the model input mask.
    """
    metadata = dict(result.metadata)
    yy, xx = np.indices(support.shape)
    forehead_end = int(metadata["forehead_end_y"])
    eye_end = int(metadata["eye_end_y"])
    mouth_start = int(metadata["mouth_start_y"])
    chin_start = int(metadata["chin_start_y"])
    mid_x = int(metadata["mid_x"])
    masks = {
        "forehead": support & (yy < forehead_end),
        "left_eye": support & (yy >= forehead_end) & (yy < eye_end) & (xx < mid_x),
        "right_eye": support & (yy >= forehead_end) & (yy < eye_end) & (xx >= mid_x),
        "left_cheek": support & (yy >= eye_end) & (yy < mouth_start) & (xx < mid_x),
        "right_cheek": support & (yy >= eye_end) & (yy < mouth_start) & (xx >= mid_x),
        "mouth": support & (yy >= mouth_start) & (yy < chin_start),
        "chin": support & (yy >= chin_start),
    }
    stack = np.stack([masks[name] for name in ROI_NAMES], axis=0)
    overlap = int(np.count_nonzero(stack.sum(axis=0) > 1))
    uncovered = int(np.count_nonzero(support & ~stack.any(axis=0)))
    outside = int(np.count_nonzero(stack.any(axis=0) & ~support))
    if overlap or uncovered or outside:
        raise RuntimeError(
            f"exact-support ROI partition failed: overlap={overlap}, uncovered={uncovered}, outside={outside}"
        )
    face_pixels = int(support.sum())
    roi_pixels = {name: int(masks[name].sum()) for name in ROI_NAMES}
    too_small = [name for name, area in roi_pixels.items() if area < 0.01 * face_pixels]
    if too_small:
        raise RuntimeError(f"exact-support ROI area below 1%: {too_small}")
    metadata.update(
        {
            "face_pixel_count": face_pixels,
            "roi_overlap_pixels": overlap,
            "roi_uncovered_face_pixels": uncovered,
            "roi_outside_face_pixels": outside,
            **{f"{name}_pixel_count": value for name, value in roi_pixels.items()},
        }
    )
    return ROIResult(masks=masks, face_support=support, metadata=metadata)


def _prepare_input(
    input_path: Path,
    input_mode: str,
    output_dir: Path,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, ROIResult, Path, dict[str, Any]]:
    """Create the fixed 1024² masked RGB input and parsing-guided support."""
    if input_mode == "external":
        original = load_official_face_rgb(input_path)
        parser = FaceParserBridge(PARSER_SOURCE, PARSER_CHECKPOINT, device)
        parsing = parser.predict(original)
        native_support = cv2.resize(
            support_from_parsing(parsing).astype(np.uint8),
            (original.shape[1], original.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        canvas, geometry = standardize_face_crop(original)
        direct_support = standardize_binary_mask(native_support, geometry)
        roi_parsing = _standardize_parsing(parsing, geometry)
        parser_status = "PASS"
        parser_note = "Pinned parser; labels 1|10; nearest-neighbor label geometry"
    else:
        original = _load_standardized_rgb(input_path)
        canvas = original.copy()
        direct_support = np.any(canvas != 0, axis=2)
        roi_parsing = cv2.resize(
            direct_support.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST
        )
        parser_status = "BYPASSED_STANDARDIZED_INPUT"
        parser_note = "Support inferred from non-black pixels; semantic anchors unavailable, so ROI fallbacks apply"

    _save_png(output_dir / "input_image.png", original, "RGB")
    parsed_path = output_dir / "parser_labels.npy"
    _atomic_npy(parsed_path, roi_parsing.astype(np.uint8))
    low_resolution_roi = build_wrinkle_rois(parsed_path)
    mismatch = int(np.count_nonzero(low_resolution_roi.face_support != direct_support))
    mismatch_ratio = float(mismatch / direct_support.size)
    if mismatch_ratio > 0.005:
        raise RuntimeError(
            f"ROI/parser support resampling mismatch is too large: {mismatch} pixels ({mismatch_ratio:.6f})"
        )
    roi_result = _align_rois_to_exact_support(low_resolution_roi, direct_support)
    support = roi_result.face_support
    support_ratio = float(support.mean())
    if support_ratio < MIN_SUPPORT_RATIO:
        raise RuntimeError(
            f"parser support is too small: ratio={support_ratio:.6f}, minimum={MIN_SUPPORT_RATIO:.2f}"
        )
    standardized = np.where(support[..., None], canvas, 0).astype(np.uint8)
    if np.any(standardized[~support] != 0):
        raise RuntimeError("standardized input contains non-black pixels outside parser support")
    _save_png(output_dir / "parser_support.png", support.astype(np.uint8) * 255, "L")
    _save_png(output_dir / "standardized_input.png", standardized, "RGB")
    metadata = {
        "parser_status": parser_status,
        "parser_note": parser_note,
        "source_shape": list(original.shape),
        "standardized_shape": list(standardized.shape),
        "support_pixel_count": int(support.sum()),
        "support_ratio": support_ratio,
        "direct_vs_roi_support_mismatch_pixels": mismatch,
        "direct_vs_roi_support_mismatch_ratio": mismatch_ratio,
        "roi_metadata": roi_result.metadata,
    }
    return standardized, support, roi_result, parsed_path, metadata


def _infer(standardized: np.ndarray, device: torch.device) -> tuple[np.ndarray, dict[str, Any]]:
    config = load_config(CONFIG_PATH)
    required = {
        "seed": 42,
        "image_size": 1024,
        "input_channels": 3,
        "num_classes": 2,
        "base_channels": 64,
        "bilinear": True,
        "normalization": "zero_one",
        "loss_name": "weighted_cross_entropy_dice",
    }
    drift = {key: (config.get(key), value) for key, value in required.items() if config.get(key) != value}
    if drift:
        raise RuntimeError(f"frozen reference config drift: {drift}")
    set_reproducibility(int(config["seed"]))
    amp = amp_is_enabled(bool(config["amp"]), device)
    model = build_unet(config, device)
    checkpoint = restore_model(model, WRINKLE_CHECKPOINT, device)
    if int(checkpoint.get("epoch", -1)) != 16:
        raise RuntimeError(f"frozen checkpoint epoch mismatch: {checkpoint.get('epoch')}")
    model.eval()
    tensor = image_to_tensor(standardized).unsqueeze(0).to(device)
    with torch.inference_mode(), autocast_context(device, amp):
        logits = model(tensor)
    prediction = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    if prediction.shape != (1024, 1024) or not np.isin(prediction, (0, 1)).all():
        raise RuntimeError(f"invalid prediction: shape={prediction.shape}, values={np.unique(prediction)}")
    return prediction.astype(bool), {
        "checkpoint": project_relative_text(WRINKLE_CHECKPOINT),
        "checkpoint_sha256": WRINKLE_SHA256,
        "checkpoint_epoch": 16,
        "architecture": "U-Net; RGB 3-channel; 2 classes; base_channels=64; bilinear decoder",
        "training_loss_lineage": "Weighted CrossEntropy + Dice; no augmentation",
        "inference": "torch.inference_mode + two-class argmax; no threshold tuning",
        "device": str(device),
        "amp": amp,
    }


def _blend(base: np.ndarray, color: np.ndarray, support: np.ndarray, alpha: float) -> np.ndarray:
    output = base.copy()
    output[support] = np.round(
        (1.0 - alpha) * output[support].astype(np.float32)
        + alpha * color[support].astype(np.float32)
    ).astype(np.uint8)
    return output


def _render_outputs(
    standardized: np.ndarray,
    prediction: np.ndarray,
    roi_result: ROIResult,
    output_dir: Path,
    wbal: dict[str, Any],
) -> dict[str, str]:
    red = np.zeros_like(standardized)
    red[prediction] = (255, 32, 32)
    overlay = _blend(standardized, red, prediction, 0.62)
    roi_map = colorize_roi_map(roi_result)
    roi_overlay = _blend(standardized, roi_map, roi_result.face_support, 0.36)
    _save_png(output_dir / "predicted_mask.png", prediction.astype(np.uint8) * 255, "L")
    _save_png(output_dir / "overlay.png", overlay, "RGB")
    _save_png(output_dir / "roi_map.png", roi_map, "RGB")
    _save_png(output_dir / "roi_overlay.png", roi_overlay, "RGB")

    tiles = [
        (np.asarray(Image.open(output_dir / "input_image.png").convert("RGB")), "Input"),
        (np.repeat((roi_result.face_support * 255)[..., None], 3, axis=2).astype(np.uint8), "Parser support"),
        (standardized, "Standardized input"),
        (np.repeat((prediction * 255)[..., None], 3, axis=2).astype(np.uint8), "Predicted mask"),
        (overlay, "Wrinkle overlay"),
        (roi_map, "ROI map"),
        (roi_overlay, "ROI overlay"),
    ]
    tile_size = (400, 400)
    panel = Image.new("RGB", (tile_size[0] * 4, (tile_size[1] + 32) * 2), "white")
    draw = ImageDraw.Draw(panel)
    for index, (array, title) in enumerate(tiles):
        image = Image.fromarray(array, mode="RGB")
        image.thumbnail(tile_size, Image.Resampling.LANCZOS)
        tile = Image.new("RGB", tile_size, "black")
        tile.paste(image, ((tile_size[0] - image.width) // 2, (tile_size[1] - image.height) // 2))
        x = (index % 4) * tile_size[0]
        y = (index // 4) * (tile_size[1] + 32)
        panel.paste(tile, (x, y))
        draw.text((x + 8, y + tile_size[1] + 8), title, fill="black")
    text_x = 3 * tile_size[0] + 18
    text_y = tile_size[1] + 72
    draw.multiline_text(
        (text_x, text_y),
        "Wrinkle-Based Aging Level (WBAL)\n"
        f"Burden percentile: {wbal['burden_percentile']:.2f}\n"
        f"Grade: {wbal['grade']} / 3\n"
        f"Level: {wbal['label_en']} / {wbal['label_vi']}\n\n"
        "Not chronological,\nbiological, or clinical age.",
        fill="black",
        spacing=8,
    )
    panel_path = output_dir / "summary_panel.png"
    temporary = panel_path.with_name(f".{panel_path.stem}.{os.getpid()}.tmp.png")
    panel.save(temporary, format="PNG")
    os.replace(temporary, panel_path)
    return {
        "predicted_mask": runtime_relative_text(output_dir / "predicted_mask.png"),
        "overlay": runtime_relative_text(output_dir / "overlay.png"),
        "roi_map": runtime_relative_text(output_dir / "roi_map.png"),
        "roi_overlay": runtime_relative_text(output_dir / "roi_overlay.png"),
        "summary_panel": runtime_relative_text(panel_path),
    }


def _write_core_report(
    report_path: Path,
    input_path: Path,
    input_mode: str,
    output_dir: Path,
    preprocessing: dict[str, Any],
    inference: dict[str, Any],
    whole: dict[str, float | int],
    roi_rows: list[dict[str, Any]],
    wbal: dict[str, Any],
) -> None:
    """Write the general WBAL report without Phase-19 case assumptions."""
    ranked = sorted(roi_rows, key=lambda row: float(row["density"]), reverse=True)
    roi_table = "\n".join(
        f"| {row['roi']} | {int(row['area'])} | {float(row['density']):.6f} | "
        f"{float(row['skeleton_length']):.2f} |"
        for row in roi_rows
    )
    report = f"""# Core single-image wrinkle segmentation and WBAL result

## Objective

Run the frozen core path: P2 standardization, U-Net segmentation, whole-face
and ROI morphometry, then WBAL. No training, tuning, augmentation, or age label
is used.

## Input and preprocessing

- Input: `{project_relative_text(input_path)}`
- Mode: `{input_mode}`
- Parser status: `{preprocessing['parser_status']}`
- Standardized shape: `{preprocessing['standardized_shape']}`
- Face-support ratio: {preprocessing['support_ratio']:.6f}

## Frozen segmentation model

- Checkpoint: `{inference['checkpoint']}`
- SHA-256: `{inference['checkpoint_sha256']}`
- Epoch: {inference['checkpoint_epoch']}
- Inference: {inference['inference']}

## Whole-face morphometry

| Feature | Value |
|---|---:|
| Area | {int(whole['area'])} px |
| Density | {float(whole['density']):.12f} |
| Skeleton length | {float(whole['skeleton_length']):.12f} px |
| Components | {int(whole['component_count'])} |
| Endpoints | {int(whole['endpoint_count'])} |
| Branch proxies | {int(whole['branch_count'])} |

## ROI morphometry

| ROI | Area | Density | Skeleton length |
|---|---:|---:|---:|
{roi_table}

The ROI geometry is unchanged from Phase 10. Left/right means image-left and
image-right. ROI values are interpretation-only and do not affect WBAL.

## WBAL

- Density percentile: **{wbal['density_percentile']:.2f}**
- Skeleton-length percentile: **{wbal['skeleton_length_percentile']:.2f}**
- Burden percentile: **{wbal['burden_percentile']:.2f}**
- Grade: **{wbal['grade']} / 3**
- Label: **{wbal['label_en']} / {wbal['label_vi']}**

WBAL uses the frozen 100-image Phase-9 prediction reference and empirical
midranks. It is project-specific and relative; it is not chronological age,
biological age, a clinical score, a diagnosis, or a validated aging scale.

## Artifacts

- Directory: `{runtime_relative_text(output_dir)}`
- Predicted mask: `{runtime_relative_text(output_dir / 'predicted_mask.png')}`
- Morphometry: `{runtime_relative_text(output_dir / 'morphometry_summary.json')}`
- WBAL: `{runtime_relative_text(output_dir / 'aging_assessment.json')}`
"""
    _atomic_text(report_path, report)


def run_single_image_demo(
    input_image: Path,
    output_dir: Path,
    input_mode: str = "external",
    report_path: Path | None = DEFAULT_REPORT,
) -> dict[str, Any]:
    """Compatibility entry point for the general new-image-to-WBAL pipeline."""
    return analyze_single_image(input_image, output_dir, input_mode, report_path)


def analyze_single_image(
    input_image: Path,
    output_dir: Path,
    input_mode: str = "external",
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Run P2, frozen segmentation, morphometry, ROI analysis, and WBAL."""
    if input_mode not in {"external", "standardized"}:
        raise ValueError(f"input_mode must be external or standardized, got {input_mode}")
    input_path = resolve_path(input_image)
    if not input_path.is_file():
        raise FileNotFoundError(f"input image does not exist: {input_path}")
    output_path = _verify_phase19_path(resolve_path(output_dir), OUTPUT_ROOT)
    report = (
        output_path / "report.md"
        if report_path is None
        else _verify_phase19_path(resolve_path(report_path), OUTPUT_ROOT)
    )
    if report.suffix.lower() != ".md":
        raise ValueError("report must be a Markdown file")
    if output_path.exists() and any(output_path.iterdir()):
        raise FileExistsError(f"output directory is not empty; refusing to overwrite: {output_path}")
    if report.exists():
        raise FileExistsError(f"report already exists; refusing to overwrite: {report}")
    output_path.mkdir(parents=True, exist_ok=True)

    status_path = output_path / "run_status.json"
    try:
        evidence = _verify_environment_and_artifacts(input_mode)
        config = load_config(CONFIG_PATH)
        device = select_device(str(config["device"]))
        print(f"Input path: {input_path}")
        print(f"Input mode: {input_mode}")
        print(f"Checkpoint: {project_relative_text(WRINKLE_CHECKPOINT)}")

        standardized, support, roi_result, parsed_path, preprocessing = _prepare_input(
            input_path, input_mode, output_path, device
        )
        print(f"Parser status: {preprocessing['parser_status']}")
        prediction, inference = _infer(standardized, device)
        print("Inference status: PASS")

        whole, _ = measure_wrinkle_mask(prediction, support)
        roi_features = measure_roi_morphometry(prediction, roi_result.masks)
        roi_rows = [{"roi": roi, **roi_features[roi]} for roi in ROI_NAMES]
        print("Morphometry status: PASS")

        reference = load_wbal_reference(PHASE9_REFERENCE)
        wbal = compute_wbal(whole, roi_features, reference)
        image_paths = _render_outputs(standardized, prediction, roi_result, output_path, wbal)

        morphometry_payload = {
            "status": "PASS",
            "whole_face": whole,
            "roi": roi_features,
            "primary_features": ["area", "density", "skeleton_length"],
            "excluded_from_wbal": ["area", "mean_thickness", "median_thickness", "tiny_fragment_count"],
            "support": {
                "pixel_count": int(support.sum()),
                "ratio": float(support.mean()),
            },
        }
        _atomic_json(output_path / "morphometry_summary.json", morphometry_payload)
        _atomic_csv(output_path / "roi_morphometry.csv", roi_rows)
        _atomic_json(output_path / "aging_assessment.json", wbal)

        phase_status = "PASS_ENGINEERING_DEMO_PARTIAL_SCIENTIFIC_READINESS"
        case_row = {
            "phase_status": phase_status,
            "input_image": project_relative_text(input_path),
            "input_mode": input_mode,
            "parser_status": preprocessing["parser_status"],
            "checkpoint": inference["checkpoint"],
            "checkpoint_epoch": inference["checkpoint_epoch"],
            "whole_face_area": whole["area"],
            "whole_face_density": whole["density"],
            "whole_face_skeleton_length": whole["skeleton_length"],
            "primary_aging_output": "WBAL",
            "density_percentile": wbal["density_percentile"],
            "skeleton_length_percentile": wbal["skeleton_length_percentile"],
            "burden_percentile": wbal["burden_percentile"],
            "wbal_grade": wbal["grade"],
            "wbal_label_en": wbal["label_en"],
            "wbal_label_vi": wbal["label_vi"],
            "output_directory": runtime_relative_text(output_path),
            "report_path": runtime_relative_text(report),
        }
        _atomic_csv(output_path / "case_summary.csv", [case_row])
        _write_core_report(
            report,
            input_path,
            input_mode,
            output_path,
            preprocessing,
            inference,
            whole,
            roi_rows,
            wbal,
        )
        usage = f"""# General single-image WBAL usage

Run with the separately configured Python 3.10.20 environment and authorized assets:

```powershell
python scripts/run_single_image_demo.py --input_image <path> --input_mode external --output_dir runtime/demo/<case_name>
```

Use `--input_mode standardized` only for an already-masked RGB 1024×1024 image. Choose a new empty output directory; the script never overwrites an existing case or report. The default report is written inside that output directory.
"""
        _atomic_text(output_path / "README_case_usage.md", usage)
        status = {
            "status": phase_status,
            "input": project_relative_text(input_path),
            "input_mode": input_mode,
            "environment": evidence,
            "preprocessing": preprocessing,
            "inference": inference,
            "wbal": {
                "burden_percentile": wbal["burden_percentile"],
                "grade": wbal["grade"],
                "label_en": wbal["label_en"],
                "label_vi": wbal["label_vi"],
            },
            "outputs": image_paths,
            "protected_artifacts_modified": False,
        }
        _atomic_json(status_path, status)

        result = {
            "phase_status": phase_status,
            "input": {
                "path": project_relative_text(input_path),
                "mode": input_mode,
            },
            "preprocessing": preprocessing,
            "segmentation": {**inference, "artifacts": image_paths},
            "whole_face": whole,
            "roi": roi_features,
            "wbal": wbal,
            "warnings": [wbal["scientific_boundary"]],
            "artifacts": {
                **image_paths,
                "morphometry": runtime_relative_text(output_path / "morphometry_summary.json"),
                "wbal": runtime_relative_text(output_path / "aging_assessment.json"),
                "report": runtime_relative_text(report),
                "output_directory": runtime_relative_text(output_path),
            },
        }
        _atomic_json(output_path / "result.json", result)
        print(
            f"WBAL result: grade {wbal['grade']} "
            f"({wbal['label_en']}); burden percentile={wbal['burden_percentile']:.4f}"
        )
        print(f"Output path: {output_path}")
        return result
    except Exception as error:
        _atomic_json(
            status_path,
            {
                "status": "FAIL",
                "input": str(input_path),
                "input_mode": input_mode,
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise
