"""Portable paths for the frozen application; relative overrides use this root."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def configured_path(name: str, default: Path) -> Path:
    """Resolve a user-supplied asset/output path without depending on cwd."""
    raw = os.environ.get(name)
    path = Path(raw).expanduser() if raw else default
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()

ASSET_ROOT = configured_path("WRINKLE_ASSET_ROOT", PROJECT_ROOT / "assets")
SEGMENTATION_CONFIG = PROJECT_ROOT / "configs/phase05_full_weighted_ce_dice.yaml"
SEGMENTATION_CHECKPOINT = configured_path("WRINKLE_CHECKPOINT", ASSET_ROOT / "segmentation/best_model.pth")
SEGMENTATION_CHECKPOINT_SHA256 = "B4C4E066C48547F05BF3069CF56EEBC62355E5A05B3AE91B8FCA6E7507B38DCE"
PARSER_SOURCE = configured_path("WRINKLE_PARSER_SOURCE", PROJECT_ROOT / "third_party/face_parsing_pytorch")
PARSER_CHECKPOINT = configured_path("WRINKLE_PARSER_CHECKPOINT", ASSET_ROOT / "parser/79999_iter.pth")
PARSER_CHECKPOINT_SHA256 = "468E13CA13A9B43CC0881A9F99083A430E9C0A38ABD935431D1C28EE94B26567"
PARSER_COMMIT = "d2e684cf1588b46145635e8fe7bcc29544e5537e"
WBAL_REFERENCE = configured_path("WRINKLE_WBAL_REFERENCE", ASSET_ROOT / "wbal_reference.csv")
RUNTIME_ROOT = configured_path("WRINKLE_RUNTIME_ROOT", PROJECT_ROOT / "runtime")
DEFAULT_DEMO_OUTPUT_ROOT = RUNTIME_ROOT / "demo"
