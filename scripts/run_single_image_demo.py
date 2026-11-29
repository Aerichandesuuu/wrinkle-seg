#!/usr/bin/env python
"""Thin CLI entry point for the general new-image-to-WBAL pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.single_image import analyze_single_image  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run P2, frozen U-Net, morphometry, ROI analysis, and WBAL on one image."
    )
    parser.add_argument("--input_image", type=Path, required=True)
    parser.add_argument(
        "--input_mode",
        choices=("external", "standardized"),
        default="external",
        help="external runs the pinned parser bridge; standardized requires masked RGB 1024x1024.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--report_path",
        type=Path,
        default=None,
        help="Optional Markdown path under the configured runtime root. Default: <output_dir>/report.md.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = analyze_single_image(
            input_image=args.input_image,
            output_dir=args.output_dir,
            input_mode=args.input_mode,
            report_path=args.report_path,
        )
    except Exception as error:
        print(f"Phase status: FAIL", file=sys.stderr)
        print(f"Error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    print("\nPhase status:", result["phase_status"])
    print("Input image processed:", result["input"]["path"])
    print("Input mode:", result["input"]["mode"])
    print("Parser status:", result["preprocessing"]["parser_status"])
    print("Checkpoint used:", result["segmentation"]["checkpoint"])
    print("Whole-face area:", result["whole_face"]["area"])
    print("Whole-face density:", f"{float(result['whole_face']['density']):.8f}")
    print(
        "Whole-face skeleton length:",
        f"{float(result['whole_face']['skeleton_length']):.2f}",
    )
    print("WBAL burden percentile:", f"{float(result['wbal']['burden_percentile']):.2f}")
    print("WBAL grade:", result["wbal"]["grade"])
    # Keep terminal output ASCII-safe on legacy Windows code pages. The full
    # Vietnamese label remains in result.json and aging_assessment.json.
    print("WBAL label:", result["wbal"]["label_en"])
    print("Output directory:", result["artifacts"]["output_directory"])
    print("Report path:", result["artifacts"]["report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
