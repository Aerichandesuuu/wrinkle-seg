#!/usr/bin/env python3
"""Build immutable-data manifests and report structural/basic media issues."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from dataset_common import GROUPS, all_files, extract_id, project_root_from_script, relative_text


CSV_FIELDS = ["id", "original_path", "manual_mask_path", "weak_texture_path", "face_parsed_path"]
KEY_TO_FIELD = {
    "original": "original_path",
    "manual": "manual_mask_path",
    "weak": "weak_texture_path",
    "parsed": "face_parsed_path",
}


def parse_args() -> argparse.Namespace:
    root = project_root_from_script()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=root)
    parser.add_argument("--raw-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def inspect_basic(path: Path, key: str) -> dict:
    try:
        if key == "parsed":
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            return {"ok": True, "shape": list(array.shape), "dtype": str(array.dtype)}
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return {"ok": True, "size": list(image.size), "mode": image.mode, "format": image.format}
    except Exception as exc:  # report corrupt/unreadable files without touching raw data
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def exactly_one_readable(indexed: dict, inspections: dict, key: str, item_id: str, root: Path) -> bool:
    paths = indexed[key].get(item_id, [])
    return len(paths) == 1 and inspections[relative_text(paths[0], root)].get("ok", False)


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    raw_root = (args.raw_root or project_root / "data" / "raw").resolve()
    output_dir = (args.output_dir or project_root / "data" / "processed" / "manifests").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    indexed: dict[str, dict[str, list[Path]]] = {
        group.key: defaultdict(list) for group in GROUPS
    }
    invalid_extensions: list[dict] = []
    invalid_ids: list[dict] = []
    inspections: dict[str, dict] = {}
    counts: dict[str, int] = {}

    for group in GROUPS:
        directory = raw_root / group.directory
        paths = sorted(all_files(directory), key=lambda item: item.as_posix())
        counts[group.key] = len(paths)
        for path in paths:
            suffix = path.suffix.lower()
            if suffix not in group.extensions:
                invalid_extensions.append({
                    "group": group.key,
                    "path": relative_text(path, project_root),
                    "extension": path.suffix,
                    "expected": sorted(group.extensions),
                })
                continue
            item_id = extract_id(path)
            if item_id is None:
                invalid_ids.append({"group": group.key, "path": relative_text(path, project_root)})
                continue
            indexed[group.key][item_id].append(path)
            inspections[relative_text(path, project_root)] = inspect_basic(path, group.key)

    duplicates = []
    for group in GROUPS:
        for item_id, paths in sorted(indexed[group.key].items()):
            if len(paths) > 1:
                duplicates.append({
                    "group": group.key,
                    "id": item_id,
                    "paths": [relative_text(path, project_root) for path in paths],
                })

    # The official weak-supervision universe is fixed at IDs 00000..49999.
    expected_weak_ids = {f"{value:05d}" for value in range(50_000)}
    all_ids = sorted(expected_weak_ids.union(*(set(indexed[group.key]) for group in GROUPS)))
    stage2_candidate_ids = set(indexed["manual"]).union(indexed["parsed"])
    rows = []
    complete_ids = []
    baseline_usable_ids = []
    missing_by_id: dict[str, list[str]] = {}
    missing_baseline_by_id: dict[str, list[str]] = {}
    weak_stage_usable_ids = []
    missing_weak_stage_by_id: dict[str, list[str]] = {}
    for item_id in all_ids:
        row = {"id": item_id}
        missing = []
        unambiguous = True
        for group in GROUPS:
            paths = indexed[group.key].get(item_id, [])
            selected = paths[0] if len(paths) == 1 else None
            row[KEY_TO_FIELD[group.key]] = relative_text(selected, project_root)
            if len(paths) != 1:
                missing.append(group.key if not paths else f"{group.key}:duplicate")
                unambiguous = False
            elif not inspections[relative_text(selected, project_root)].get("ok", False):
                missing.append(f"{group.key}:unreadable")
                unambiguous = False
        if unambiguous and item_id in stage2_candidate_ids:
            complete_ids.append(item_id)
        elif item_id in stage2_candidate_ids:
            missing_by_id[item_id] = missing
        if item_id in stage2_candidate_ids:
            baseline_missing = [
                key for key in ("original", "manual", "parsed")
                if not exactly_one_readable(indexed, inspections, key, item_id, project_root)
            ]
            if baseline_missing:
                missing_baseline_by_id[item_id] = baseline_missing
            else:
                baseline_usable_ids.append(item_id)
        weak_missing = [
            key for key in ("original", "weak")
            if not exactly_one_readable(indexed, inspections, key, item_id, project_root)
        ]
        if item_id in expected_weak_ids and not weak_missing:
            weak_stage_usable_ids.append(item_id)
        elif item_id in expected_weak_ids:
            missing_weak_stage_by_id[item_id] = weak_missing
        rows.append(row)

    manifest_path = output_dir / "manifest.csv"
    baseline_path = output_dir / "supervised_baseline_manifest.csv"
    supervised_path = output_dir / "supervised_stage2_manifest.csv"
    write_csv(manifest_path, rows)
    write_csv(baseline_path, [row for row in rows if row["id"] in set(baseline_usable_ids)])
    write_csv(supervised_path, [row for row in rows if row["id"] in set(complete_ids)])
    missing_path = output_dir / "missing_files.csv"
    with missing_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["stage", "id", "missing_groups"])
        writer.writeheader()
        for item_id, missing in sorted(missing_weak_stage_by_id.items()):
            writer.writerow({"stage": "weak_stage", "id": item_id, "missing_groups": ";".join(missing)})
        for item_id, missing in sorted(missing_baseline_by_id.items()):
            writer.writerow({"stage": "supervised_baseline", "id": item_id, "missing_groups": ";".join(missing)})
        for item_id, missing in sorted(missing_by_id.items()):
            writer.writerow({"stage": "supervised_stage2", "id": item_id, "missing_groups": ";".join(missing)})

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "raw_root": str(raw_root),
        "definition": {
            "weak_stage_usable": "ID 00000..49999 with exactly one readable original and weak texture",
            "supervised_stage2_candidate": "ID present in manual masks or face-parsed labels",
            "supervised_baseline_usable": "candidate with exactly one readable original, manual mask, and face-parsed label; weak texture is optional",
            "supervised_stage2_usable": "candidate with exactly one readable original, manual, weak, and parsed file; preprocessing is intentionally not run",
        },
        "counts": counts,
        "ids_seen": len(all_ids),
        "supervised_stage2_candidate_ids": len(stage2_candidate_ids),
        "supervised_baseline_usable_ids": len(baseline_usable_ids),
        "complete_ids": len(complete_ids),
        "weak_stage_usable_ids": len(weak_stage_usable_ids),
        "supervised_stage2_usable_ids": len(complete_ids),
        "missing_by_id": missing_by_id,
        "missing_supervised_baseline_by_id": missing_baseline_by_id,
        "missing_weak_stage_by_id": missing_weak_stage_by_id,
        "duplicate_ids": duplicates,
        "invalid_extensions": invalid_extensions,
        "invalid_filename_ids": invalid_ids,
        "basic_inspections": inspections,
        "manifest": relative_text(manifest_path, project_root),
        "supervised_baseline_manifest": relative_text(baseline_path, project_root),
        "supervised_manifest": relative_text(supervised_path, project_root),
        "missing_files_csv": relative_text(missing_path, project_root),
    }
    report_path = output_dir / "manifest_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Manifest: {manifest_path}")
    print(f"Stage-2 usable manifest: {supervised_path}")
    print(f"Report: {report_path}")
    print(
        f"IDs indexed: {len(all_ids)}; weak-stage usable: {len(weak_stage_usable_ids)}; "
        f"stage-2 candidates: {len(stage2_candidate_ids)}; baseline usable: {len(baseline_usable_ids)}; "
        f"4-channel stage-2 usable: {len(complete_ids)}"
    )
    print(f"Duplicates: {len(duplicates)}; invalid extensions: {len(invalid_extensions)}")
    return 0 if not duplicates and not invalid_extensions and not invalid_ids else 2


if __name__ == "__main__":
    raise SystemExit(main())
