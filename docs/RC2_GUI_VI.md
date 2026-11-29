# RC2_GUI_VI — presentation release notes

This candidate follows the frozen RC1 baseline. Vietnamese-first single-page GUI with three steps, unchanged default external input mode, optional standardized mode, compact segmentation/morphometry/WBAL results and existing downloads. Extra images,ROI metrics,percentiles and original measurements remain available in expanders. Expected errors use safe Vietnamese guidance; raw technical exceptions are logged rather than displayed. Launch command is unchanged.

Scientific src/,canonical config,model/data/normalization/parser/mask/ROI/morphometry/WBAL formulas,thresholds,weights/reference identities and frozen result bytes are unchanged. Display rounding stays presentation-only. No new experiment,training,benchmark,recalibration or model asset is part of this release.

Candidate identity is RC2_GUI_VI, not RC1. RC1's exact source rollback and manifest remain in the private audit archive. Publication is not authorized; ownership/licensing/asset-distribution gates remain unresolved. This is a local review candidate, not a production-readiness claim.

Validation outcomes and limits are recorded outside the candidate in the dedicated GUI audit. Prior runtime evidence remains bounded to the recorded Windows/CUDA configuration; initial AppTest is not full browser visual QA. No private input/output,weights or reference rows are bundled. Streamlit-native upload controls may retain library-provided English text.

## Checks on 2026-11-27

PASS:51 Python files in-memory compile,15 unit tests,and AppTest initial/default mode,disabled button,preview/mode-change/removal,expected errors and genuine result presentation. Exactly one authorized historical replay matched13/13 original checks with one U-Net/parser forward and strict load each. Three download bytes and unrounded payload are preserved. No training,benchmark,new research metric or reference recalibration.

BROWSER_VISUAL_QA_NOT_PERFORMED:automation initialization failed twice; no screenshot or desktop/narrow-viewport claim. AppTest upload scenarios inject bytes at the uploader boundary and do not prove native browser upload interaction. A download-test harness was corrected to observe column buttons at DeltaGenerator rather than the module shortcut; only UI tests were rerun,not model inference. Public ownership/license/asset gates remain open.

The earlier publication handoff targets RC1/108 files and is historical. Use the new RC2_GUI_VI manifest for current staging; do not run the old108-file publication procedure against this candidate. No publication operation is authorized.
