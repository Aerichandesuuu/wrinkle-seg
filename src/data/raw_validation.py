"""Deeply validate raw FFHQ-Wrinkle files and emit per-file statistics."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.catalog import GROUPS, all_files, extract_id, project_root_from_script, relative_text


EXPECTED = {
    "original": {"suffix": ".png", "mode": "RGB", "size": (1024, 1024)},
    "manual": {"suffix": ".png", "mode": "L", "size": (1024, 1024)},
    "weak": {"suffix": ".png", "mode": "L", "size": (1024, 1024)},
    "parsed": {"suffix": ".npy", "shape": (512, 512)},
}


def parse_args() -> argparse.Namespace:
    root = project_root_from_script()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=root)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def numeric_stats(array: np.ndarray) -> dict:
    unique = np.unique(array)
    return {
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array, dtype=np.float64)),
        "unique_count": int(unique.size),
        "unique_values": unique.tolist() if unique.size <= 32 else None,
    }


def validate_one(task: tuple[str, Path, Path]) -> dict:
    key, path, project_root = task
    expected = EXPECTED[key]
    result = {
        "group": key,
        "id": extract_id(path) or "",
        "path": relative_text(path, project_root),
        "extension": path.suffix.lower(),
        "bytes": path.stat().st_size,
        "valid": True,
        "issues": [],
    }
    if path.suffix.lower() != expected["suffix"]:
        result["issues"].append(f"extension_expected_{expected['suffix']}")
    if not result["id"]:
        result["issues"].append("filename_is_not_five_digit_id")
    try:
        if key == "parsed":
            array = np.load(path, allow_pickle=False)
            result.update({"shape": list(array.shape), "dtype": str(array.dtype), "mode": ""})
            result.update(numeric_stats(array))
            if array.shape != expected["shape"]:
                result["issues"].append(f"shape_expected_{expected['shape']}")
        else:
            with Image.open(path) as image:
                image.load()
                array = np.asarray(image)
                result.update({"shape": list(array.shape), "size": list(image.size), "mode": image.mode})
            result.update(numeric_stats(array))
            if tuple(result["size"]) != expected["size"]:
                result["issues"].append(f"size_expected_{expected['size']}")
            if result["mode"] != expected["mode"]:
                result["issues"].append(f"mode_expected_{expected['mode']}")
            if key == "weak":
                values = result["unique_values"]
                binary_like = values is not None and len(values) <= 2 and set(values).issubset({0, 1, 255})
                result["suspected_manual_mask_as_weak_texture"] = binary_like
                if binary_like:
                    result["issues"].append("weak_texture_is_binary_like_possible_manual_mask")
    except Exception as exc:
        result["issues"].append(f"unreadable:{type(exc).__name__}:{exc}")
    result["valid"] = not result["issues"]
    return result


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    raw_root = (args.raw_root or project_root / "data" / "raw").resolve()
    output_dir = (args.output_dir or project_root / "data" / "processed" / "manifests").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for group in GROUPS:
        tasks.extend((group.key, path, project_root) for path in sorted(all_files(raw_root / group.directory)))
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        records = list(pool.map(validate_one, tasks))

    csv_path = output_dir / "validation_records.csv"
    fields = [
        "group", "id", "path", "extension", "bytes", "mode", "size", "shape", "dtype",
        "min", "max", "mean", "unique_count", "unique_values", "suspected_manual_mask_as_weak_texture",
        "valid", "issues",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = record.copy()
            for key in ("size", "shape", "unique_values", "issues"):
                if key in row:
                    row[key] = json.dumps(row[key], ensure_ascii=False)
            writer.writerow(row)

    invalid = [record for record in records if not record["valid"]]
    suspected = [record for record in records if record.get("suspected_manual_mask_as_weak_texture")]
    by_group = {}
    for group in GROUPS:
        group_records = [record for record in records if record["group"] == group.key]
        by_group[group.key] = {
            "files": len(group_records),
            "valid": sum(record["valid"] for record in group_records),
            "invalid": sum(not record["valid"] for record in group_records),
            "bytes": sum(record["bytes"] for record in group_records),
        }
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "groups": by_group,
        "invalid_count": len(invalid),
        "suspected_manual_mask_as_weak_texture_count": len(suspected),
        "invalid_files": [{"path": r["path"], "issues": r["issues"]} for r in invalid],
        "suspected_manual_mask_as_weak_texture": [r["path"] for r in suspected],
        "records_csv": relative_text(csv_path, project_root),
    }
    summary_path = output_dir / "validation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Validated {len(records)} files; invalid/flagged: {len(invalid)}")
    print(f"Possible manual-mask-as-weak-texture: {len(suspected)}")
    print(f"Records: {csv_path}")
    print(f"Summary: {summary_path}")
    return 0 if not invalid else 2


if __name__ == "__main__":
    raise SystemExit(main())
