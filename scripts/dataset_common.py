"""Compatibility imports for legacy data-acquisition scripts.

New code should import `src.data.catalog` directly. This wrapper keeps the
existing Phase 1 commands working while the shared implementation lives under
the data layer.
"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.catalog import (  # noqa: E402,F401
    GROUPS,
    ID_RE,
    GroupSpec,
    all_files,
    extract_id,
    project_root_from_script,
    relative_text,
)


__all__ = [
    "GROUPS",
    "ID_RE",
    "GroupSpec",
    "all_files",
    "extract_id",
    "project_root_from_script",
    "relative_text",
]
