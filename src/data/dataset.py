"""CSV-backed dataset for supervised facial wrinkle segmentation."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.transforms import PairedTransform, build_evaluation_transform


REQUIRED_COLUMNS = {"id", "masked_face_path", "manual_mask_path"}


class WrinkleDataset(Dataset):
    """Load fixed-split masked RGB faces and manual binary masks.

    Input rows come directly from a split CSV. Each item returns an image
    tensor `[3,H,W]`, an integer mask `[H,W]`, and the sample ID. Strict media
    checks prevent a corrupt or differently preprocessed file entering a run.
    """

    def __init__(
        self,
        csv_path: Path,
        project_root: Path,
        image_size: int = 1024,
        transform: PairedTransform | None = None,
    ) -> None:
        self.csv_path = csv_path.resolve()
        self.project_root = project_root.resolve()
        self.expected_size = (image_size, image_size)
        self.transform = transform or build_evaluation_transform()
        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = REQUIRED_COLUMNS.difference(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{self.csv_path} missing columns: {sorted(missing)}")
            self.rows = list(reader)
        if not self.rows:
            raise ValueError(f"dataset CSV is empty: {self.csv_path}")
        self._validate_rows()

    def _resolve(self, path_text: str) -> Path:
        path = Path(path_text)
        return path.resolve() if path.is_absolute() else (self.project_root / path).resolve()

    def _validate_rows(self) -> None:
        ids = [row["id"].strip() for row in self.rows]
        duplicates = sorted(sample_id for sample_id, count in Counter(ids).items() if count > 1)
        if duplicates:
            raise ValueError(f"duplicate IDs in {self.csv_path}: {duplicates}")

        errors: list[str] = []
        for row_number, row in enumerate(self.rows, start=2):
            sample_id = row["id"].strip()
            if len(sample_id) != 5 or not sample_id.isdigit():
                errors.append(f"row {row_number}: invalid ID {sample_id!r}")
                continue
            for field in ("masked_face_path", "manual_mask_path"):
                path_text = row[field].strip()
                if not path_text:
                    errors.append(f"{sample_id}: empty {field}")
                    continue
                path = self._resolve(path_text)
                if path.stem != sample_id:
                    errors.append(f"{sample_id}: {field} filename does not match ID: {path.name}")
                if not path.is_file():
                    errors.append(f"{sample_id}: missing {field}: {path}")
                elif path.stat().st_size == 0:
                    errors.append(f"{sample_id}: empty file for {field}: {path}")
        if errors:
            preview = "\n".join(f"  - {item}" for item in errors[:50])
            raise ValueError(f"dataset validation failed ({len(errors)} issues):\n{preview}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.rows[index]
        sample_id = row["id"].strip()
        image_path = self._resolve(row["masked_face_path"].strip())
        mask_path = self._resolve(row["manual_mask_path"].strip())

        with Image.open(image_path) as image:
            if image.format != "PNG" or image.mode != "RGB" or image.size != self.expected_size:
                raise ValueError(
                    f"{sample_id}: expected PNG RGB {self.expected_size}, "
                    f"got {image.format} {image.mode} {image.size}"
                )
            image_array = np.asarray(image, dtype=np.uint8).copy()

        with Image.open(mask_path) as mask:
            if mask.format != "PNG" or mask.mode != "L" or mask.size != self.expected_size:
                raise ValueError(
                    f"{sample_id}: expected PNG L {self.expected_size}, "
                    f"got {mask.format} {mask.mode} {mask.size}"
                )
            mask_array = np.asarray(mask, dtype=np.uint8).copy()

        valid_mask_values = np.logical_or(mask_array == 0, mask_array == 255)
        if not bool(valid_mask_values.all()):
            values = np.unique(mask_array).tolist()
            raise ValueError(f"{sample_id}: manual mask must contain only 0/255, got {values}")

        image_tensor, mask_tensor = self.transform(image_array, mask_array)
        return {"image": image_tensor, "mask": mask_tensor, "id": sample_id}
