"""Fail-closed file validation without importing Torch or deserializing weights."""
import hashlib
from pathlib import Path
from .paths import (PROJECT_ROOT, SEGMENTATION_CONFIG, SEGMENTATION_CHECKPOINT,
    SEGMENTATION_CHECKPOINT_SHA256, PARSER_SOURCE, PARSER_CHECKPOINT,
    PARSER_CHECKPOINT_SHA256, PARSER_COMMIT, WBAL_REFERENCE)

PARSER_SOURCE_SHA256 = {'model.py': '9322ed99ae5539bc8f2f404be744dbedc976198d1d04fda93573a43c713a10e0', 'resnet.py': '3f4c136303b332733f1226902e066acc3cdcd0af6bb963a7a064bc76f90c1ca7', 'LICENSE': '69cbe123bddc6c22ef171e83226f2bfd1dbc158853074ff0aa398bfce4332aa4', 'README.md': 'a2f05b484bf9abe8d6462f21bc50c30cffe3ad876dd008a779f61086e1f566fb'}
CONFIG_SHA256 = "3f7e54b0dd08d546c3fef08ca77854a8d6a2e3ce757464cb27b8e3cbbf8157a4"
WBAL_REFERENCE_SHA256 = {"e5551de0b0ebac81a10fc325d5a70ab8eb0f3829d6f791389450f4884a65333f", "ae4f2a6ae3f11f5ec36bd936e92b2be0126d285d6b3483a1b0ea289dd4c30270"}

class AssetValidationError(RuntimeError):
    """An authorized external asset is absent or differs from its frozen identity."""

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def require_sha256(path: Path, expected: str, label: str) -> None:
    """Reject mismatched bytes before any model loader can consume them."""
    if not Path(path).is_file():
        raise AssetValidationError(f"Missing {label}. Supply a separately authorized file; see docs/assets.md.")
    if file_sha256(path) != expected.lower():
        raise AssetValidationError(f"Frozen {label} SHA256 mismatch; refusing to load it.")

def verify_parser_source(source_dir: Path = PARSER_SOURCE) -> dict:
    """Verify every packaged upstream file against the pinned revision, without Git."""
    source_dir = Path(source_dir).resolve()
    for name, expected in PARSER_SOURCE_SHA256.items():
        require_sha256(source_dir / name, expected, "parser source " + name)
    return {"status": "PINNED_SOURCE_FILES_VERIFIED", "commit": PARSER_COMMIT,
            "source_file_sha256": dict(PARSER_SOURCE_SHA256), "nested_git_required": False}

def verify_wbal_reference(path: Path = WBAL_REFERENCE) -> str:
    """Accept only the original table or its exact ordered two-column projection."""
    if not Path(path).is_file():
        raise AssetValidationError("Missing frozen WBAL reference. Set WRINKLE_WBAL_REFERENCE to an authorized file; it is not distributed here.")
    actual = file_sha256(path)
    if actual not in WBAL_REFERENCE_SHA256:
        raise AssetValidationError("Frozen WBAL reference SHA256 mismatch. Arbitrary tables would recalibrate WBAL and are not accepted.")
    return actual

def verify_runtime_assets(input_mode: str = "external") -> dict:
    """Check file presence and identities only; never construct or execute a model."""
    if input_mode not in {"external", "standardized"}:
        raise ValueError("input_mode must be external or standardized")
    required = [(SEGMENTATION_CHECKPOINT, "segmentation checkpoint", "WRINKLE_CHECKPOINT"),
                (WBAL_REFERENCE, "frozen WBAL reference", "WRINKLE_WBAL_REFERENCE")]
    if input_mode == "external":
        required.append((PARSER_CHECKPOINT, "face-parser checkpoint", "WRINKLE_PARSER_CHECKPOINT"))
    missing = [f"{label} ({env})" for path, label, env in required if not path.is_file()]
    if missing:
        raise AssetValidationError("Required external assets missing: " + ", ".join(missing) + ". See docs/assets.md. No automatic download is performed.")
    require_sha256(SEGMENTATION_CONFIG, CONFIG_SHA256, "canonical application config")
    require_sha256(SEGMENTATION_CHECKPOINT, SEGMENTATION_CHECKPOINT_SHA256, "segmentation checkpoint")
    verify_wbal_reference(WBAL_REFERENCE)
    parser = {"status": "BYPASSED_STANDARDIZED_INPUT"}
    if input_mode == "external":
        parser = verify_parser_source()
        require_sha256(PARSER_CHECKPOINT, PARSER_CHECKPOINT_SHA256, "face-parser checkpoint")
    return {"wrinkle_checkpoint_sha256": SEGMENTATION_CHECKPOINT_SHA256, "parser": parser}
