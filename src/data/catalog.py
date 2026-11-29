"""Read-only conventions shared by raw dataset indexing utilities."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ID_RE = re.compile(r"^[0-9]{5}$")


@dataclass(frozen=True)
class GroupSpec:
    """Describe one immutable raw-data group and its accepted file extensions."""

    key: str
    directory: str
    extensions: frozenset[str]


GROUPS = (
    GroupSpec("original", "ffhq_images", frozenset({".png"})),
    GroupSpec("manual", "manual_wrinkle_masks", frozenset({".png"})),
    GroupSpec("weak", "weak_wrinkle_masks", frozenset({".png"})),
    GroupSpec("parsed", "face_parsed_labels", frozenset({".npy"})),
)


def project_root_from_script() -> Path:
    """Return the repository root independently of the caller's working directory."""
    return Path(__file__).resolve().parents[2]


def extract_id(path: Path) -> str | None:
    """Return a valid five-digit sample ID from a filename stem."""
    return path.stem if ID_RE.fullmatch(path.stem) else None


def all_files(directory: Path) -> Iterable[Path]:
    """Iterate real data files while ignoring directory placeholders."""
    if not directory.exists():
        return ()
    return (path for path in directory.rglob("*") if path.is_file() and path.name != ".gitkeep")


def relative_text(path: Path | None, root: Path) -> str:
    """Represent paths portably in manifests when they are inside the project."""
    if path is None:
        return ""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())
