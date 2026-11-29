#!/usr/bin/env python3
"""Download official FFHQ-Wrinkle label archives without overwriting raw data."""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

from dataset_common import project_root_from_script


OFFICIAL = {
    "manual": {
        "file_id": "1vzbx847hq1hgKjMtMmxLzmzLrYb4t0QX",
        "archive": "manual_wrinkle_masks.zip",
        "expected_bytes": 2_847_102,
    },
    "parsed": {
        "file_id": "1Oje4gsfgsScBfLMwP-OobgoFK-DHOGqc",
        "archive": "face_parsed_labels.zip",
        "expected_bytes": 5_693_451,
    },
    "weak": {
        "file_id": "1dLl7_ChsJNrZSQIbNGj21sm45hmH0ZxC",
        "archive": "weak_wrinkle_masks.zip",
        "expected_bytes": 7_455_490_740,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("components", nargs="+", choices=sorted(OFFICIAL))
    parser.add_argument("--project-root", type=Path, default=project_root_from_script())
    parser.add_argument("--extract", action="store_true", help="Extract after ZIP integrity verification")
    parser.add_argument("--chunk-mib", type=int, default=8)
    return parser.parse_args()


def download_drive_file(file_id: str, destination: Path, expected_bytes: int, chunk_size: int) -> None:
    if destination.exists():
        if destination.stat().st_size == expected_bytes and zipfile.is_zipfile(destination):
            print(f"[skip] Valid archive already exists: {destination}")
            return
        raise RuntimeError(f"Refusing to overwrite existing invalid archive: {destination}")

    part = destination.with_suffix(destination.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    print(f"[download] {destination.name} (resume offset: {offset} bytes)")
    with urlopen(Request(url, headers=headers), timeout=120) as response:
        content_type = response.headers.get("Content-Type", "").lower()
        if "text/html" in content_type:
            raise RuntimeError("Google Drive returned HTML instead of the requested archive; source may require access")
        append = offset > 0 and response.status == 206
        mode = "ab" if append else "wb"
        if offset and not append:
            print("[resume] Server did not honor Range; safely restarting the .part file")
        with part.open(mode) as handle:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                handle.write(chunk)

    if part.stat().st_size != expected_bytes:
        raise RuntimeError(
            f"Downloaded size mismatch: expected {expected_bytes}, got {part.stat().st_size} bytes"
        )
    if not zipfile.is_zipfile(part):
        raise RuntimeError(f"Downloaded file is not a ZIP archive: {part}")
    part.replace(destination)
    print(f"[verified] {destination} ({destination.stat().st_size} bytes)")


def safe_extract_no_overwrite(archive: Path, raw_root: Path, component: str) -> None:
    desired_directory = {
        "manual": "manual_wrinkle_masks",
        "weak": "weak_wrinkle_masks",
        "parsed": "face_parsed_labels",
    }[component]
    known_top_levels = {
        "manual-wrinkle-masks": "manual_wrinkle_masks",
        "manual_wrinkle_masks": "manual_wrinkle_masks",
        "weak-wrinkle-masks": "weak_wrinkle_masks",
        "weak_wrinkle_masks": "weak_wrinkle_masks",
        "face-parsed-labels": "face_parsed_labels",
        "face_parsed_labels": "face_parsed_labels",
    }
    raw_root_resolved = raw_root.resolve()
    with zipfile.ZipFile(archive) as zipped:
        bad_member = zipped.testzip()
        if bad_member:
            raise RuntimeError(f"ZIP CRC check failed at member: {bad_member}")
        for member in zipped.infolist():
            member_name = member.filename.replace("\\", "/")
            parts = [part for part in Path(member_name).parts if part not in ("", ".")]
            # Normalize an official top-level name, or add the requested group
            # directory when the official archive contains flat files/ID blocks.
            if parts and parts[0] in known_top_levels:
                parts[0] = known_top_levels[parts[0]]
            elif parts:
                parts.insert(0, desired_directory)
            target = raw_root.joinpath(*parts)
            try:
                target.resolve().relative_to(raw_root_resolved)
            except ValueError as exc:
                raise RuntimeError(f"Unsafe ZIP path: {member.filename}") from exc
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.stat().st_size == member.file_size and target.stat().st_size > 0:
                    print(f"[skip] Existing non-empty raw file: {target}")
                    continue
                raise RuntimeError(f"Refusing to overwrite existing raw file: {target}")
            print(f"[extract] {member.filename} -> {target}")
            with zipped.open(member) as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
            if target.stat().st_size <= 0:
                raise RuntimeError(f"Extracted empty file: {target}")


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    download_dir = project_root / "data" / ".downloads"
    raw_root = project_root / "data" / "raw"
    download_dir.mkdir(parents=True, exist_ok=True)
    raw_root.mkdir(parents=True, exist_ok=True)
    for component in args.components:
        spec = OFFICIAL[component]
        archive = download_dir / spec["archive"]
        download_drive_file(
            spec["file_id"], archive, spec["expected_bytes"], max(1, args.chunk_mib) * 1024 * 1024
        )
        if args.extract:
            safe_extract_no_overwrite(archive, raw_root, component)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
