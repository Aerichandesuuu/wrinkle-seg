#!/usr/bin/env python3
"""Validate deterministic masked-face outputs against manifest inputs pixel by pixel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

try:
    from .create_masked_faces import (
        EXPECTED_MANIFEST_COUNT,
        ORIGINAL_SIZE,
        create_face_mask,
        display_path,
        load_parsed_labels,
        load_rgb_original,
        project_root_from_script,
        read_manifest,
        resolve_from_root,
        validate_manual_mask,
    )
except ImportError:  # Support direct execution: python src/preprocessing/validate_processed_faces.py
    from create_masked_faces import (  # type: ignore[no-redef]
        EXPECTED_MANIFEST_COUNT,
        ORIGINAL_SIZE,
        create_face_mask,
        display_path,
        load_parsed_labels,
        load_rgb_original,
        project_root_from_script,
        read_manifest,
        resolve_from_root,
        validate_manual_mask,
    )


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
    parser.add_argument("--expected-count", type=int, default=EXPECTED_MANIFEST_COUNT)
    parser.add_argument("--limit", type=int, default=None, help="Validate only the first N manifest rows.")
    parser.add_argument("--outlier-count", type=int, default=5)
    args = parser.parse_args()
    if args.expected_count < 1:
        parser.error("--expected-count must be at least 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.outlier_count < 1:
        parser.error("--outlier-count must be at least 1")
    return args


def load_output(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"output not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"output file size is zero: {path}")
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError(f"output format must be PNG, got {image.format!r}")
        if image.mode != "RGB":
            raise ValueError(f"output mode must be RGB, got {image.mode!r}")
        if image.size != ORIGINAL_SIZE:
            raise ValueError(f"output size must be {ORIGINAL_SIZE}, got {image.size}")
        image.load()
        return np.asarray(image, dtype=np.uint8).copy()


def validate_one(row: dict[str, str], output_dir: Path) -> dict[str, object]:
    sample_id = row["id"]
    output_path = output_dir / f"{sample_id}.png"
    result: dict[str, object] = {
        "id": sample_id,
        "valid": False,
        "face_pixel_count": 0,
        "face_pixel_ratio": 0.0,
        "output_bytes": 0,
        "all_black": False,
        "error": "",
    }
    try:
        original = load_rgb_original(Path(row["original_path"]), sample_id)
        validate_manual_mask(Path(row["manual_mask_path"]), sample_id)
        parsed = load_parsed_labels(Path(row["face_parsed_path"]), sample_id)
        face_mask = create_face_mask(parsed)
        face_pixel_count = int(np.count_nonzero(face_mask))
        result["face_pixel_count"] = face_pixel_count
        result["face_pixel_ratio"] = face_pixel_count / face_mask.size

        output = load_output(output_path)
        result["output_bytes"] = output_path.stat().st_size
        if np.any(output[~face_mask] != 0):
            raise ValueError("pixels outside face mask are not all zero")
        if not np.array_equal(output[face_mask], original[face_mask]):
            raise ValueError("pixels inside face mask are not pixel-identical to original RGB")
        if not np.any(output):
            result["all_black"] = True
            raise ValueError("output is unexpectedly all black")
        result["valid"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def format_ids(records: list[dict[str, object]]) -> str:
    return ", ".join(f"{record['id']} ({float(record['face_pixel_ratio']):.6f})" for record in records)


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    manifest_path = resolve_from_root(args.manifest, project_root)
    output_dir = resolve_from_root(args.output_dir, project_root)

    try:
        rows = read_manifest(manifest_path, project_root)
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    manifest_count_ok = len(rows) == args.expected_count
    if args.limit is None and not manifest_count_ok:
        print(f"ERROR: expected {args.expected_count} manifest rows, found {len(rows)}")
    selected_rows = rows[: args.limit] if args.limit is not None else rows
    expected_ids = {row["id"] for row in selected_rows}

    actual_pngs = sorted(
        path for path in output_dir.iterdir() if path.is_file() and path.suffix.lower() == ".png"
    ) if output_dir.is_dir() else []
    actual_ids = {path.stem for path in actual_pngs}
    missing_ids = sorted(expected_ids - actual_ids)
    extra_ids = sorted(actual_ids - expected_ids)
    duplicate_output_ids = len(actual_ids) != len(actual_pngs)
    expected_selected_count = len(selected_rows)
    output_count_ok = len(actual_pngs) == expected_selected_count

    records: list[dict[str, object]] = []
    progress = tqdm(selected_rows, desc="validate faces", unit="sample")
    for row in progress:
        result = validate_one(row, output_dir)
        records.append(result)
        if not result["valid"]:
            tqdm.write(f"{result['id']}: failed - {result['error']}")
        progress.set_postfix(valid=sum(bool(record["valid"]) for record in records), failed=sum(not bool(record["valid"]) for record in records))

    valid_count = sum(bool(record["valid"]) for record in records)
    failed_records = [record for record in records if not record["valid"]]
    ratios = np.asarray([record["face_pixel_ratio"] for record in records], dtype=np.float64)
    total_output_size = sum(path.stat().st_size for path in actual_pngs)
    all_black_ids = [str(record["id"]) for record in records if record["all_black"]]

    structurally_ok = (
        (manifest_count_ok or args.limit is not None)
        and output_count_ok
        and not missing_ids
        and not extra_ids
        and not duplicate_output_ids
    )
    passed = structurally_ok and not failed_records

    print(f"Manifest rows: {len(rows)} (expected {args.expected_count})")
    print(f"Selected/expected outputs: {expected_selected_count}")
    print(f"PNG outputs found: {len(actual_pngs)}")
    print(f"Valid: {valid_count}; failed: {len(failed_records)}")
    print(f"Total output size: {total_output_size} bytes")
    if ratios.size:
        print(
            "Face pixel ratio min/mean/max: "
            f"{ratios.min():.10f} / {ratios.mean():.10f} / {ratios.max():.10f}"
        )
        ordered = sorted(records, key=lambda record: float(record["face_pixel_ratio"]))
        count = min(args.outlier_count, len(ordered))
        print(f"Lowest-ratio IDs: {format_ids(ordered[:count])}")
        print(f"Highest-ratio IDs: {format_ids(list(reversed(ordered[-count:])))}")
    print(f"Missing IDs: {', '.join(missing_ids[:20]) if missing_ids else 'none'}")
    print(f"Extra IDs: {', '.join(extra_ids[:20]) if extra_ids else 'none'}")
    print(f"All-black IDs: {', '.join(all_black_ids[:20]) if all_black_ids else 'none'}")
    if duplicate_output_ids:
        print("ERROR: duplicate output ID stems detected")
    if failed_records:
        print("Failed samples:")
        for record in failed_records[:20]:
            print(f"  {record['id']}: {record['error']}")
    print(f"Output directory: {display_path(output_dir, project_root)}")
    print(f"VALIDATION: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
