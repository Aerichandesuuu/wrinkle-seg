#!/usr/bin/env python3
"""Create deterministic RGB face-masked images for the supervised baseline."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from tqdm import tqdm


EXPECTED_MANIFEST_COUNT = 1_000
ORIGINAL_SIZE = (1024, 1024)
PARSED_SHAPE = (512, 512)
VALID_LABEL_MIN = 0
VALID_LABEL_MAX = 18
FACE_LABELS = (1, 10)
REPORT_FIELDS = (
    "id",
    "status",
    "original_path",
    "parsed_path",
    "output_path",
    "face_pixel_count",
    "face_pixel_ratio",
    "error",
)


def project_root_from_script() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    root = project_root_from_script()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=root)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/manifests/supervised_baseline_manifest.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/masked_face_images"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/processed/manifests/preprocessing_report.csv"),
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without writing outputs or report.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files explicitly.")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N manifest rows.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.dry_run and args.overwrite:
        parser.error("--dry-run and --overwrite cannot be used together")
    return args


def resolve_from_root(path: Path, project_root: Path) -> Path:
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def display_path(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def ensure_not_inside_raw(path: Path, raw_root: Path, description: str) -> None:
    try:
        path.resolve().relative_to(raw_root.resolve())
    except ValueError:
        return
    raise ValueError(f"{description} must not be inside raw data: {path}")


def read_manifest(manifest_path: Path, project_root: Path) -> list[dict[str, str]]:
    required = {"id", "original_path", "manual_mask_path", "face_parsed_path"}
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_columns = required.difference(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(f"manifest missing columns: {sorted(missing_columns)}")
        rows = list(reader)

    seen: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        sample_id = row["id"].strip()
        if len(sample_id) != 5 or not sample_id.isdigit():
            raise ValueError(f"manifest row {row_number} has invalid five-digit id: {sample_id!r}")
        if sample_id in seen:
            raise ValueError(f"manifest contains duplicate id: {sample_id}")
        seen.add(sample_id)
        row["id"] = sample_id
        for field in required - {"id"}:
            if not row[field].strip():
                raise ValueError(f"manifest row {row_number} has empty {field}")
            row[field] = str(resolve_from_root(Path(row[field]), project_root))
    return rows


def validate_id_mapping(sample_id: str, path: Path, description: str) -> None:
    if path.stem != sample_id:
        raise ValueError(f"{description} filename stem {path.stem!r} does not match id {sample_id!r}")


def load_rgb_original(path: Path, sample_id: str) -> np.ndarray:
    validate_id_mapping(sample_id, path, "original")
    if not path.is_file():
        raise FileNotFoundError(f"original not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"original is empty: {path}")
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError(f"original format must be PNG, got {image.format!r}")
        if image.mode != "RGB":
            raise ValueError(f"original mode must be RGB, got {image.mode!r}")
        if image.size != ORIGINAL_SIZE:
            raise ValueError(f"original size must be {ORIGINAL_SIZE}, got {image.size}")
        image.load()
        return np.asarray(image, dtype=np.uint8).copy()


def validate_manual_mask(path: Path, sample_id: str) -> None:
    """Validate mapping/readability only; manual-mask pixels are never transformed or saved."""
    validate_id_mapping(sample_id, path, "manual mask")
    if not path.is_file():
        raise FileNotFoundError(f"manual mask not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"manual mask is empty: {path}")
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError(f"manual mask format must be PNG, got {image.format!r}")
        if image.mode != "L":
            raise ValueError(f"manual mask mode must be L, got {image.mode!r}")
        if image.size != ORIGINAL_SIZE:
            raise ValueError(f"manual mask size must be {ORIGINAL_SIZE}, got {image.size}")
        image.load()


def load_parsed_labels(path: Path, sample_id: str) -> np.ndarray:
    validate_id_mapping(sample_id, path, "face-parsed label")
    if not path.is_file():
        raise FileNotFoundError(f"face-parsed label not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"face-parsed label is empty: {path}")
    parsed = np.load(path, allow_pickle=False)
    if parsed.shape != PARSED_SHAPE:
        raise ValueError(f"parsed shape must be {PARSED_SHAPE}, got {parsed.shape}")
    if not np.issubdtype(parsed.dtype, np.integer):
        raise ValueError(f"parsed dtype must be integer, got {parsed.dtype}")
    label_min = int(parsed.min())
    label_max = int(parsed.max())
    if label_min < VALID_LABEL_MIN or label_max > VALID_LABEL_MAX:
        raise ValueError(
            f"parsed labels must be in [{VALID_LABEL_MIN}, {VALID_LABEL_MAX}], "
            f"got [{label_min}, {label_max}]"
        )
    return parsed.astype(np.int16, copy=False)


def resize_labels_nearest(parsed: np.ndarray) -> np.ndarray:
    label_image = Image.fromarray(parsed.astype(np.int32, copy=False))
    resized = label_image.resize(ORIGINAL_SIZE, resample=Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.int16)


def create_face_mask(parsed: np.ndarray) -> np.ndarray:
    resized = resize_labels_nearest(parsed)
    return np.logical_or(resized == FACE_LABELS[0], resized == FACE_LABELS[1])


def validate_existing_output(path: Path) -> None:
    if not path.is_file():
        raise ValueError(f"output path exists but is not a file: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"existing output is empty; refusing to overwrite without --overwrite: {path}")
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.format != "PNG":
                raise ValueError(f"format is {image.format!r}, expected PNG")
            if image.mode != "RGB":
                raise ValueError(f"mode is {image.mode!r}, expected RGB")
            if image.size != ORIGINAL_SIZE:
                raise ValueError(f"size is {image.size}, expected {ORIGINAL_SIZE}")
            image.load()
    except Exception as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(("format", "mode", "size")):
            detail = str(exc)
        else:
            detail = f"{type(exc).__name__}: {exc}"
        raise ValueError(
            f"existing output is invalid ({detail}); refusing to overwrite without --overwrite: {path}"
        ) from exc


def save_png_atomic(rgb: np.ndarray, output_path: Path) -> None:
    temp_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    try:
        Image.fromarray(rgb).save(
            temp_path,
            format="PNG",
            compress_level=6,
            optimize=False,
        )
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def new_report_row(
    row: dict[str, str], output_path: Path, project_root: Path
) -> dict[str, str | int | float]:
    return {
        "id": row["id"],
        "status": "",
        "original_path": display_path(Path(row["original_path"]), project_root),
        "parsed_path": display_path(Path(row["face_parsed_path"]), project_root),
        "output_path": display_path(output_path, project_root),
        "face_pixel_count": "",
        "face_pixel_ratio": "",
        "error": "",
    }


def process_one(
    row: dict[str, str],
    output_dir: Path,
    project_root: Path,
    dry_run: bool,
    overwrite: bool,
) -> dict[str, str | int | float]:
    sample_id = row["id"]
    output_path = output_dir / f"{sample_id}.png"
    report_row = new_report_row(row, output_path, project_root)
    try:
        original = load_rgb_original(Path(row["original_path"]), sample_id)
        validate_manual_mask(Path(row["manual_mask_path"]), sample_id)
        parsed = load_parsed_labels(Path(row["face_parsed_path"]), sample_id)
        face_mask = create_face_mask(parsed)
        face_pixel_count = int(np.count_nonzero(face_mask))
        face_pixel_ratio = face_pixel_count / face_mask.size
        report_row["face_pixel_count"] = face_pixel_count
        report_row["face_pixel_ratio"] = f"{face_pixel_ratio:.10f}"
        if face_pixel_count == 0:
            raise ValueError("face mask is empty (no class 1 or 10 pixels)")

        if output_path.exists() and not overwrite:
            validate_existing_output(output_path)
            report_row["status"] = "skipped"
            return report_row

        if dry_run:
            report_row["status"] = "dry_run"
            return report_row

        masked = np.zeros_like(original, dtype=np.uint8)
        masked[face_mask] = original[face_mask]
        save_png_atomic(masked, output_path)
        report_row["status"] = "processed"
    except Exception as exc:
        report_row["status"] = "failed"
        report_row["error"] = f"{type(exc).__name__}: {exc}"
    return report_row


def write_report(path: Path, rows: Iterable[dict[str, object]]) -> None:
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temp_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    manifest_path = resolve_from_root(args.manifest, project_root)
    output_dir = resolve_from_root(args.output_dir, project_root)
    report_path = resolve_from_root(args.report, project_root)
    raw_root = (project_root / "data" / "raw").resolve()

    try:
        ensure_not_inside_raw(output_dir, raw_root, "output directory")
        ensure_not_inside_raw(report_path, raw_root, "report")
        rows = read_manifest(manifest_path, project_root)
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.limit is None and len(rows) != EXPECTED_MANIFEST_COUNT:
        print(
            f"FATAL: expected {EXPECTED_MANIFEST_COUNT} manifest rows, found {len(rows)}",
            file=sys.stderr,
        )
        return 2
    selected_rows = rows[: args.limit] if args.limit is not None else rows

    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)

    report_rows: list[dict[str, object]] = []
    counts = {"processed": 0, "skipped": 0, "failed": 0, "dry_run": 0}
    progress = tqdm(selected_rows, desc="masked faces", unit="sample")
    for row in progress:
        result = process_one(row, output_dir, project_root, args.dry_run, args.overwrite)
        report_rows.append(result)
        status = str(result["status"])
        counts[status] += 1
        detail = f"{result['id']}: {status}"
        if result["error"]:
            detail += f" - {result['error']}"
        tqdm.write(detail)
        progress.set_postfix(
            processed=counts["processed"],
            skipped=counts["skipped"],
            failed=counts["failed"],
        )

    if not args.dry_run:
        write_report(report_path, report_rows)

    print(
        "Summary: "
        f"processed={counts['processed']} skipped={counts['skipped']} "
        f"failed={counts['failed']} dry_run={counts['dry_run']}"
    )
    if args.dry_run:
        print("Dry run: no outputs or report were written.")
    else:
        print(f"Report: {display_path(report_path, project_root)}")
    return 0 if counts["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
