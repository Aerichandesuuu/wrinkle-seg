"""Audit separately supplied frozen split CSVs without writing or reshuffling."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FIELDS = {"id", "original_path", "masked_face_path", "manual_mask_path", "face_parsed_path"}

def audit(split_dir: Path, root: Path = ROOT) -> dict:
    sets = {}; hashes = {}
    for name, count in (("train", 800), ("val", 100), ("test", 100)):
        path = split_dir / (name + ".csv")
        if not path.is_file():
            raise ValueError("Frozen split files are withheld; supply authorized exact CSVs first.")
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not FIELDS.issubset(reader.fieldnames or []): raise ValueError("Missing split columns")
            rows = list(reader)
        ids = [row["id"] for row in rows]
        if len(rows) != count or len(set(ids)) != count: raise ValueError("Split count or duplicate-ID failure")
        for row in rows:
            for field in FIELDS - {"id"}:
                path_value = Path(row[field])
                if not row[field] or not (path_value if path_value.is_absolute() else root / path_value).is_file():
                    raise ValueError("A referenced dataset path is missing")
        sets[name] = set(ids)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if any(sets[a] & sets[b] for a,b in (("train","val"),("train","test"),("val","test"))):
        raise ValueError("Split overlap detected")
    if len(set.union(*sets.values())) != 1000: raise ValueError("Split union failure")
    expected = json.loads((ROOT / "results/provenance/split_identity.json").read_text())["sha256"]
    return {"counts": {k:len(v) for k,v in sets.items()}, "union": 1000, "overlap": 0,
            "exact_frozen_bytes": hashes == expected, "subject_disjoint": "UNVERIFIED"}

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=Path("data/splits"))
    args = parser.parse_args()
    path = args.split_dir if args.split_dir.is_absolute() else ROOT / args.split_dir
    try: result = audit(path)
    except (ValueError, OSError) as error:
        print(str(error)); return 2
    print(json.dumps(result, indent=2))
    return 0 if result["exact_frozen_bytes"] else 2

if __name__ == "__main__": raise SystemExit(main())
