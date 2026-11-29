#!/usr/bin/env python3
"""Selectively download official FFHQ 1024x1024 images using NVIDIA metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

from dataset_common import ID_RE, all_files, extract_id, project_root_from_script


METADATA = {
    "url": "https://drive.usercontent.google.com/download?id=16N0RV4fHI6joBuKbQAoG34V_cQk7vxSA&export=download&confirm=t",
    "bytes": 267_793_842,
    "md5": "425ae20f06a4da1d4dc0f46d40ba5fd6",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=project_root_from_script())
    parser.add_argument("--ids-file", type=Path, help="Text file: one five-digit ID per line")
    parser.add_argument("--from-manual-masks", action="store_true", help="Use IDs present in raw manual masks")
    parser.add_argument("--id-range", nargs=2, type=int, metavar=("START", "END"), help="Inclusive numeric range")
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--download-metadata", action="store_true")
    parser.add_argument("--download", action="store_true", help="Actually download after printing the estimate")
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_metadata(path: Path) -> None:
    if path.exists():
        if path.stat().st_size == METADATA["bytes"] and md5(path) == METADATA["md5"]:
            print(f"[skip] Verified metadata exists: {path}")
            return
        raise RuntimeError(f"Refusing to overwrite invalid metadata file: {path}")
    part = path.with_suffix(path.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    print(f"[download] NVIDIA FFHQ metadata ({METADATA['bytes'] / 1e6:.1f} MB)")
    with urlopen(Request(METADATA["url"], headers=headers), timeout=120) as response:
        append = offset and response.status == 206
        with part.open("ab" if append else "wb") as handle:
            while True:
                chunk = response.read(8 * 1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    if part.stat().st_size != METADATA["bytes"] or md5(part) != METADATA["md5"]:
        raise RuntimeError("FFHQ metadata size/MD5 verification failed")
    part.replace(path)


def requested_ids(args: argparse.Namespace, project_root: Path) -> list[str]:
    chosen: set[str] = set()
    if args.ids_file:
        for line_number, line in enumerate(args.ids_file.read_text(encoding="utf-8").splitlines(), 1):
            value = line.strip()
            if value and not value.startswith("#"):
                if not ID_RE.fullmatch(value):
                    raise ValueError(f"Invalid ID at {args.ids_file}:{line_number}: {value!r}")
                chosen.add(value)
    if args.from_manual_masks:
        manual_dir = project_root / "data" / "raw" / "manual_wrinkle_masks"
        chosen.update(filter(None, (extract_id(path) for path in all_files(manual_dir))))
    if args.id_range:
        start, end = args.id_range
        if start < 0 or end > 69_999 or start > end:
            raise ValueError("ID range must satisfy 0 <= START <= END <= 69999")
        chosen.update(f"{value:05d}" for value in range(start, end + 1))
    if not chosen:
        raise ValueError("Choose IDs with --ids-file, --from-manual-masks, or --id-range")
    return sorted(chosen)


def download_one(spec: dict, output_root: Path) -> str:
    relative = Path(spec["file_path"])
    # Strip official images1024x1024 prefix; keep original 1000-ID block and filename.
    parts = relative.parts[1:] if relative.parts and relative.parts[0] == "images1024x1024" else relative.parts
    destination = output_root.joinpath(*parts)
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected_size = int(spec["file_size"])
    expected_md5 = spec["file_md5"]
    if destination.exists():
        if destination.stat().st_size == expected_size and md5(destination) == expected_md5:
            return f"[skip] {destination}"
        raise RuntimeError(f"Refusing to overwrite existing invalid file: {destination}")
    part = destination.with_suffix(destination.suffix + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with urlopen(Request(spec["file_url"], headers=headers), timeout=120) as response:
        append = offset and response.status == 206
        with part.open("ab" if append else "wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
    if part.stat().st_size != expected_size or md5(part) != expected_md5:
        raise RuntimeError(f"Size/MD5 verification failed: {destination}")
    part.replace(destination)
    return f"[downloaded] {destination}"


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    ids = requested_ids(args, project_root)
    metadata_path = (args.metadata or project_root / "data" / ".downloads" / "ffhq-dataset-v2.json").resolve()
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    if args.download_metadata:
        download_metadata(metadata_path)
    if not metadata_path.exists():
        print(f"Metadata not found: {metadata_path}")
        print("Re-run with --download-metadata (267.8 MB) after reviewing the size.")
        return 3
    print("[load] Parsing verified official NVIDIA metadata; this can use substantial RAM")
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    specs = []
    missing_metadata = []
    for item_id in ids:
        entry = data.get(str(int(item_id)))
        if not entry or "image" not in entry:
            missing_metadata.append(item_id)
        else:
            specs.append(entry["image"])
    expected_bytes = sum(int(spec["file_size"]) for spec in specs)
    print(f"Requested IDs: {len(ids)}; metadata matches: {len(specs)}; missing: {len(missing_metadata)}")
    print(f"Exact expected payload: {expected_bytes / 1e9:.3f} GB ({expected_bytes} bytes)")
    if missing_metadata:
        print(f"Missing metadata IDs: {', '.join(missing_metadata)}")
    if not args.download:
        print("Dry run only. Add --download to start verified downloads.")
        return 0
    output_root = project_root / "data" / "raw" / "ffhq_images"
    failures = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(download_one, spec, output_root): spec for spec in specs}
        for future in as_completed(futures):
            try:
                print(future.result())
            except Exception as exc:
                failures.append(str(exc))
                print(f"ERROR: {exc}", file=sys.stderr)
    if failures:
        raise RuntimeError(f"{len(failures)} FFHQ downloads failed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
