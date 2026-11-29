"""Create and audit the deterministic image-level supervised baseline splits."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable


SEED = 42
EXPECTED_TOTAL = 1_000
SPLIT_SIZES = {"train": 800, "val": 100, "test": 100}
INPUT_FIELDS = {"id", "original_path", "manual_mask_path", "face_parsed_path"}
OUTPUT_FIELDS = (
    "id",
    "original_path",
    "masked_face_path",
    "manual_mask_path",
    "face_parsed_path",
)
LIMITATION = (
    "Image-level split only. The repository/dataset provides no reliable identity "
    "grouping, so subject-disjointness cannot be guaranteed; identity was not "
    "inferred from facial appearance."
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
    parser.add_argument("--output-dir", type=Path, default=Path("data/splits"))
    return parser.parse_args()


def resolve_from_root(path: Path, project_root: Path) -> Path:
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def relative_text(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def ensure_safe_output_dir(output_dir: Path, project_root: Path) -> None:
    protected = (
        (project_root / "data" / "raw").resolve(),
        (project_root / "data" / "processed" / "masked_face_images").resolve(),
    )
    resolved_output = output_dir.resolve()
    for protected_root in protected:
        try:
            resolved_output.relative_to(protected_root)
        except ValueError:
            continue
        raise ValueError(f"split output directory must not be inside {protected_root}")


def read_manifest(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_fields = INPUT_FIELDS.difference(reader.fieldnames or ())
        if missing_fields:
            raise ValueError(f"manifest missing required columns: {sorted(missing_fields)}")
        rows = list(reader)
    if len(rows) != EXPECTED_TOTAL:
        raise ValueError(f"expected {EXPECTED_TOTAL} manifest rows, found {len(rows)}")
    return rows


def validate_manifest_rows(rows: list[dict[str, str]], project_root: Path) -> None:
    ids = [row["id"].strip() for row in rows]
    duplicates = sorted(sample_id for sample_id, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate manifest IDs: {duplicates}")

    errors: list[str] = []
    for row_number, row in enumerate(rows, start=2):
        sample_id = row["id"].strip()
        if len(sample_id) != 5 or not sample_id.isdigit():
            errors.append(f"row {row_number}: invalid five-digit id {sample_id!r}")
            continue

        paths = {
            "original_path": row["original_path"].strip(),
            "masked_face_path": f"data/processed/masked_face_images/{sample_id}.png",
            "manual_mask_path": row["manual_mask_path"].strip(),
            "face_parsed_path": row["face_parsed_path"].strip(),
        }
        for field, path_text in paths.items():
            if not path_text:
                errors.append(f"{sample_id}: empty {field}")
                continue
            path = resolve_from_root(Path(path_text), project_root)
            if path.stem != sample_id:
                errors.append(
                    f"{sample_id}: {field} filename stem {path.stem!r} does not match ID"
                )
            if not path.is_file():
                errors.append(f"{sample_id}: {field} does not exist: {path}")
            elif path.stat().st_size == 0:
                errors.append(f"{sample_id}: {field} is empty: {path}")

    if errors:
        preview = "\n".join(f"  - {error}" for error in errors[:50])
        remaining = len(errors) - min(len(errors), 50)
        suffix = f"\n  ... and {remaining} more" if remaining else ""
        raise ValueError(f"manifest/path validation failed with {len(errors)} issue(s):\n{preview}{suffix}")


def make_output_row(row: dict[str, str]) -> dict[str, str]:
    sample_id = row["id"].strip()
    return {
        "id": sample_id,
        "original_path": row["original_path"].strip().replace("\\", "/"),
        "masked_face_path": f"data/processed/masked_face_images/{sample_id}.png",
        "manual_mask_path": row["manual_mask_path"].strip().replace("\\", "/"),
        "face_parsed_path": row["face_parsed_path"].strip().replace("\\", "/"),
    }


def create_split_rows(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    # Sorting first makes membership independent of the input CSV row ordering.
    shuffled = sorted((make_output_row(row) for row in rows), key=lambda row: row["id"])
    random.Random(SEED).shuffle(shuffled)
    train_end = SPLIT_SIZES["train"]
    val_end = train_end + SPLIT_SIZES["val"]
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def audit_splits(
    splits: dict[str, list[dict[str, str]]], manifest_ids: set[str]
) -> dict[str, object]:
    split_ids = {name: [row["id"] for row in splits[name]] for name in SPLIT_SIZES}
    split_sets = {name: set(ids) for name, ids in split_ids.items()}
    duplicate_by_split = {
        name: len(ids) - len(split_sets[name]) for name, ids in split_ids.items()
    }
    all_split_ids = split_ids["train"] + split_ids["val"] + split_ids["test"]
    total_duplicate_count = len(all_split_ids) - len(set(all_split_ids))
    overlaps = {
        "train_val": sorted(split_sets["train"] & split_sets["val"]),
        "train_test": sorted(split_sets["train"] & split_sets["test"]),
        "val_test": sorted(split_sets["val"] & split_sets["test"]),
    }
    union_ids = split_sets["train"] | split_sets["val"] | split_sets["test"]
    missing_ids = sorted(manifest_ids - union_ids)
    extra_ids = sorted(union_ids - manifest_ids)
    counts = {name: len(split_ids[name]) for name in SPLIT_SIZES}
    count_checks = {name: counts[name] == SPLIT_SIZES[name] for name in SPLIT_SIZES}
    audit_pass = (
        all(count_checks.values())
        and total_duplicate_count == 0
        and all(not ids for ids in overlaps.values())
        and len(union_ids) == EXPECTED_TOTAL
        and not missing_ids
        and not extra_ids
    )
    return {
        "counts": counts,
        "count_checks": count_checks,
        "duplicate_by_split": duplicate_by_split,
        "duplicate_count": total_duplicate_count,
        "overlaps": overlaps,
        "total_unique_ids": len(union_ids),
        "missing_ids": missing_ids,
        "extra_ids": extra_ids,
        "audit_pass": audit_pass,
    }


def print_audit(audit: dict[str, object], label: str) -> None:
    counts = audit["counts"]
    overlaps = audit["overlaps"]
    assert isinstance(counts, dict)
    assert isinstance(overlaps, dict)
    print(f"Audit ({label})")
    print(f"  train samples: {counts['train']}")
    print(f"  val samples: {counts['val']}")
    print(f"  test samples: {counts['test']}")
    print(f"  duplicate count: {audit['duplicate_count']}")
    print(f"  train intersect val: {len(overlaps['train_val'])}")
    print(f"  train intersect test: {len(overlaps['train_test'])}")
    print(f"  val intersect test: {len(overlaps['val_test'])}")
    print(f"  total unique IDs: {audit['total_unique_ids']}")
    print(f"  missing IDs: {audit['missing_ids'] or 'none'}")
    print(f"  extra IDs: {audit['extra_ids'] or 'none'}")
    print(f"  AUDIT: {'PASS' if audit['audit_pass'] else 'FAIL'}")


def write_csv(path: Path, rows: Iterable[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_split_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != OUTPUT_FIELDS:
            raise ValueError(f"unexpected columns in {path}: {reader.fieldnames}")
        return list(reader)


def build_summary(audit: dict[str, object], manifest_path: Path, project_root: Path) -> dict[str, object]:
    counts = audit["counts"]
    overlaps = audit["overlaps"]
    assert isinstance(counts, dict)
    assert isinstance(overlaps, dict)
    return {
        "seed": SEED,
        "total_samples": EXPECTED_TOTAL,
        "train_count": counts["train"],
        "val_count": counts["val"],
        "test_count": counts["test"],
        "duplicate_count": audit["duplicate_count"],
        "overlap_checks": {
            "train_val_count": len(overlaps["train_val"]),
            "train_test_count": len(overlaps["train_test"]),
            "val_test_count": len(overlaps["val_test"]),
        },
        "total_unique_ids": audit["total_unique_ids"],
        "missing_ids": audit["missing_ids"],
        "extra_ids": audit["extra_ids"],
        "audit_pass": audit["audit_pass"],
        "split_level": "image_id",
        "shuffle_method": "random.Random(42).shuffle over IDs sorted ascending",
        "source_manifest": relative_text(manifest_path, project_root),
        "limitation": LIMITATION,
    }


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    manifest_path = resolve_from_root(args.manifest, project_root)
    output_dir = resolve_from_root(args.output_dir, project_root)

    try:
        ensure_safe_output_dir(output_dir, project_root)
        rows = read_manifest(manifest_path)
        validate_manifest_rows(rows, project_root)
        manifest_ids = {row["id"].strip() for row in rows}
        splits = create_split_rows(rows)
        pre_save_audit = audit_splits(splits, manifest_ids)
        print_audit(pre_save_audit, "before save")
        if not pre_save_audit["audit_pass"]:
            print("Refusing to write split files because the pre-save audit failed.", file=sys.stderr)
            return 1

        output_dir.mkdir(parents=True, exist_ok=True)
        final_paths = {name: output_dir / f"{name}.csv" for name in SPLIT_SIZES}
        summary_path = output_dir / "split_summary.json"
        temp_paths = {
            name: path.with_name(f".{path.name}.{os.getpid()}.tmp")
            for name, path in final_paths.items()
        }
        temp_summary = summary_path.with_name(f".{summary_path.name}.{os.getpid()}.tmp")
        try:
            for name in SPLIT_SIZES:
                write_csv(temp_paths[name], splits[name])
            temp_splits = {name: read_split_csv(temp_paths[name]) for name in SPLIT_SIZES}
            temp_audit = audit_splits(temp_splits, manifest_ids)
            if not temp_audit["audit_pass"]:
                raise RuntimeError("audit of temporary split CSV files failed")

            summary = build_summary(temp_audit, manifest_path, project_root)
            temp_summary.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            for name in SPLIT_SIZES:
                os.replace(temp_paths[name], final_paths[name])
            os.replace(temp_summary, summary_path)
        finally:
            for path in (*temp_paths.values(), temp_summary):
                if path.exists():
                    path.unlink()

        saved_splits = {name: read_split_csv(final_paths[name]) for name in SPLIT_SIZES}
        post_save_audit = audit_splits(saved_splits, manifest_ids)
        print_audit(post_save_audit, "saved CSV files")
        if not post_save_audit["audit_pass"]:
            return 1
        print(f"Summary: {relative_text(summary_path, project_root)}")
        print(f"Limitation: {LIMITATION}")
        return 0
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
