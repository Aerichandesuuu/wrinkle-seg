"""Check external asset files and hashes without importing ML or loading models."""
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config.assets import AssetValidationError, verify_runtime_assets

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-mode", choices=("external", "standardized"), default="external")
    args = parser.parse_args()
    try:
        verify_runtime_assets(args.input_mode)
    except (AssetValidationError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print("Asset file identities verified. No model was loaded or executed.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
