# Facial wrinkle segmentation

Semantic segmentation of facial wrinkles with exploratory morphometry and relative **Wrinkle-Based Aging Level (WBAL)** interpretation.

**RC3_GUI_PRESENTATION is a local review candidate, not an authorized publication.** The application passed bounded runtime validation on the recorded Windows/CUDA configuration. Weights, face images, split IDs, parser executable source and WBAL reference rows are separate assets. An unconfigured clone cannot analyze images.

## Overview
The application standardizes one image, applies a frozen RGB U-Net, measures predicted wrinkles over the face and heuristic ROI bands, and reports a reference-relative WBAL Grade 0–3. WBAL is project-specific and nonclinical; it does not estimate chronological or biological age.

## Features
- Streamlit upload, masked wrinkle prediction, overlays and local result export.
- Whole-face/ROI area, density and skeleton measurements, with exploratory secondary descriptors.
- Fixed empirical-reference WBAL and explicit missing-asset/integrity errors.
- Dataset preparation utilities, method configurations, metric definitions and compact frozen results for study.

The architecture and ablation experiments are historical research evidence, not additional GUI modes. Full retraining queues are not provided as portable execution workflows.

## Research summary
A U-Net baseline led to validation-based selection of Weighted CE + Dice. A separate practical comparison covered U-Net, Attention U-Net, DeepLabV3+, SegFormer-B2 and Swin-Unet. It used different documented initialization/normalization/LR policies and is not pure architecture isolation.

Boundary remained **MIXED_RESULT / PARTIAL_BOUNDARY_LOSS_ABLATION**. The tested Haar early-fusion branch remained **MIXED_RESULT / DO_NOT_PROMOTE_WAVELET**. Landmark normalization showed **NO_IMPROVEMENT** under its frozen protocol. Morphometry is exploratory; WBAL uses frozen prediction-reference percentiles. YOLOv8x-Seg remained preflight-only because pseudo-instance annotation fidelity failed; full training was not performed.

## Main results
These frozen records have different scopes; application1024 and benchmark512 values are not a direct scale-controlled comparison.

**Application-scale protocol:** RGB1024, seed42, global foreground test Dice on the fixed100-image split; best checkpoint selected by validation.

| Record | Loss | Test Dice |
|---|---|---:|
| Phase3 U-Net baseline | CE + Dice | 0.5990985118580896 |
| Phase5 canonical U-Net, best epoch16 | Weighted CE + Dice | 0.6187390998982 |

**Separate architecture protocol:** practical RGB512 benchmark; primary model selection by StageA validation Dice. U-Net won under that rule. Its seed42 test Dice was0.6037780946107818; the three-seed test Dice mean/sample SD was0.6067291333498366 / 0.002600256442739703 (seeds42,7,21). SegFormer-B2 had favorable specified recall/HD95 comparisons; Swin had the highest seed42 BF1@2 in the retained table. No architecture is claimed universally best.

[Results index](results/README.md) separates protocols, aggregation rules and negative/mixed outcomes. All numeric table files retain original bytes; no result was recomputed for this release. This is a compact subset of the separate research archive.

## Repository structure
```text
app.py                 Streamlit presentation
ui/                    upload validation and isolated local run management
src/inference/         application composition
src/models/            U-Net and loss definitions
src/data/              Dataset, DataLoader and CSV helpers
src/preprocessing/     deterministic masking and parser bridge
src/morphometry/       whole-face, ROI and skeleton measurements
src/aging/             relative WBAL definition
src/config/, src/utils/    paths, integrity checks and supporting policies
src/evaluation/        metric definitions, not a portable benchmark runner
scripts/               implemented asset/data-preparation interfaces
configs/               canonical app config and historical method configs
tests/                 asset-free synthetic checks
docs/, results/        methods, runtime scope and frozen evidence
data/, checkpoints/    setup documents; no data or checkpoint payloads
third_party/           retained license notice; parser code is external
```
Start with [CORE_PIPELINE](docs/CORE_PIPELINE.md): CSV → Dataset → DataLoader is the study/preparation path; the single-image GUI composes parser → U-Net → morphometry → WBAL. It does not train a model.

## Requirements
The previous bounded runtime check used Windows, Python3.10.20, PyTorch2.5.1, torchvision0.20.1, CUDA12.1/cuDNN90100 and an NVIDIA RTX4050 Laptop GPU. That GPU model is an observed test device, not a proven mandatory model. Linux, macOS, CPU inference, a clean installation and universal GPU compatibility are **not validated**. See [environment evidence](docs/environment.md) and [runtime scope](docs/runtime_validation.md).

## Installation
After an owner-approved repository is actually published, replace the placeholder URL below. No remote repository or release download currently exists as part of this candidate.
```text
git clone <PUBLISHED_REPOSITORY_URL>
cd wrinkle-seg
```
Start with a selected Python3.10.20 interpreter. In a separate environment, not the research environment:
```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```
The CUDA wheel pairing follows the [official PyTorch2.5.1 instructions](https://pytorch.org/get-started/previous-versions/#v251); the commands here target the Windows setup described above. Installation was reviewed, not repeated in the release review. If shell policy prevents activation, use `.venv/Scripts/python.exe` explicitly.

`requirements.txt` is the minimal GUI/core profile; `requirements-gui.txt` is a compatibility alias. Optional `requirements-benchmark.txt` and `requirements-yolo.txt` are for historical research study and are not needed for normal GUI use. MONAI, Transformers, Ultralytics, MediaPipe and Swin extras are not application dependencies.

## External assets
Obtain assets only through separately authorized channels; no download is promised from this project. See [complete asset setup](docs/assets.md) for formats, hashes and all six implemented variables.

| Required for | Asset | Configuration |
|---|---|---|
| All analysis | Phase5 U-Net checkpoint, not benchmark512 weights | WRINKLE_CHECKPOINT |
| External-photo mode | Pinned parser source directory and separate weights | WRINKLE_PARSER_SOURCE, WRINKLE_PARSER_CHECKPOINT |
| WBAL-dependent analysis | Exact100-row frozen reference, no substitute distribution | WRINKLE_WBAL_REFERENCE |

Example PowerShell configuration: replace generic paths with authorized local files/directories outside this RC folder.
```powershell
$env:WRINKLE_CHECKPOINT = '<AUTHORIZED_ASSETS>/best_model.pth'
$env:WRINKLE_PARSER_SOURCE = '<AUTHORIZED_PARSER_SOURCE>'
$env:WRINKLE_PARSER_CHECKPOINT = '<AUTHORIZED_ASSETS>/79999_iter.pth'
$env:WRINKLE_WBAL_REFERENCE = '<AUTHORIZED_ASSETS>/wbal_reference.csv'
$env:WRINKLE_RUNTIME_ROOT = '<LOCAL_PRIVATE_RUNTIME_DIRECTORY>'
python scripts/check_assets.py --input-mode external
```
Export variables before starting Python; `.env.example` is not auto-loaded. Relative paths resolve against the repository root, not the terminal's cwd. `WRINKLE_ASSET_ROOT` can supply defaults for weight/reference locations; parser source and runtime root have separate overrides. Missing assets cause a clear error/exit2, not a download, fake WBAL score or replacement model.

The canonical checkpoint is a Phase5 U-Net dictionary with `model_state_dict` and epoch16 metadata (a documented older state-dict interface exists, but the app requires its pinned canonical identity). Its SHA256 is `b4c4e066c48547f05bf3069cf56eebc62355e5a05b3ae91b8fca6e7507b38dce`, recorded size207283160 bytes. Do not put it into ordinary Git or edit the expected checksum to accept other weights.

Parser source is external in RC3_GUI_PRESENTATION. The preserved MIT notice and [source provenance](results/provenance/face_parser_source.json) identify the pinned revision/files; no nested Git is needed. WBAL requires the authorized frozen values, not synthetic production percentiles. Removing reference IDs does not clear face-derived disclosure rights.

## Run the application
Once the asset check passes in the compatible environment:
```text
python -m streamlit run app.py
```
The interface is Vietnamese-first: Chọn ảnh → Phân tích → Xem kết quả. [GUI guide](docs/GUI_V1.md); [RC3 presentation](docs/RC3_GUI_PRESENTATION.md); [historical RC2 notes](docs/RC2_GUI_VI.md).
The initial page renders without model execution. The Phân tích ảnh action requires the assets and CUDA policy. Uploads and outputs persist under the ignored runtime root; do not share personal input/results accidentally.

The implemented CLI is:
```text
python scripts/run_single_image_demo.py --input_image <PHOTO_PATH> --input_mode external --output_dir <NEW_DIRECTORY_INSIDE_RUNTIME_ROOT>
```
Use a new output directory. `--report_path` is optional and must stay under the runtime root. `standardized` mode requires an already masked RGB1024 image and bypasses parsing with documented ROI/support fallbacks. It is not a claim of validated behavior for arbitrary photos.

## Dataset preparation
[data/README.md](data/README.md) documents official acquisition prerequisites, actual preparation scripts, validation and the frozen800/100/100 policy. No images, labels, download archives or split identifiers are bundled. Subject-disjointness is UNVERIFIED; do not regenerate a new split and call it exact reproduction. Dataset commands were not executed by the final review.

## Research reproducibility
**RESEARCH_EXECUTION_NOT_YET_PORTABLE.** Method configs, U-Net/loss/metric definitions and frozen evidence support inspection and study. Historical workers, recovery queues, private exporters, Windows locks and machine-specific protocol checks are not offered as portable retraining commands. Full retraining of all five architectures is outside this release. [Reproducibility scope](docs/reproducibility.md).

## Limitations and publication gates
- The fixed test set was reused across phases. Three-seed summaries are descriptive; no significance or population-superiority claim is made.
- Empty-mask policy materially affects HD95 and the mixed boundary/wavelet interpretations. External illumination, pose, compression and domain shift can affect predictions.
- ROI bands and pixel morphometry are exploratory. WBAL is an unweighted mean of two frozen-reference midrank percentiles with quartile grades, not chronological/biological age, diagnosis or a validated clinical severity scale. Expert clinical ground truth is unavailable; clinical MAE/QWK are not reported.
- **APP_RUNTIME_VALIDATED = YES_FOR_PREVIOUS_RECORDED_CONFIGURATION.** The preceding RC1 final review ran no new inference. RC2_GUI_VI's separately authorized single historical replay is recorded in the [RC2 notes](docs/RC2_GUI_VI.md). The earlier local server/AppTest and one historical software regression do not validate all images/platforms or manual browser appearance.
- **PUBLICATION_READY = NO.** Source ownership/project license, third-party/dependency notices, dataset/model distribution and WBAL disclosure still require review. No root LICENSE is invented. See [approval checklist](PUBLICATION_APPROVAL.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

## Citation and attribution
Cite the eventual owner-approved repository/version only after its URL and author metadata are confirmed. Do not infer institutional endorsement from this student research project. Method references are in [models.md](docs/models.md).

Dataset references: Moon, Chung and Jang, *Facial Wrinkle Segmentation for Cosmetic Dermatology: Pretraining with Texture Map-Based Weak Supervision*, ICPR2024 ([official source](https://github.com/labhai/ffhq-wrinkle-dataset)); Karras, Laine and Aila, *A Style-Based Generator Architecture for Generative Adversarial Networks* ([FFHQ](https://github.com/NVlabs/ffhq-dataset)). Face parser: [zllrunning/face-parsing.PyTorch](https://github.com/zllrunning/face-parsing.PyTorch), pinned revision in the provenance file. Source-code licenses do not automatically authorize data/model redistribution.

## Troubleshooting
- Missing files: export the documented paths, restart Python and rerun the asset check. Parser source needs all four original pinned files, including its README and LICENSE, in the external directory.
- Checksum/source mismatch: stop and restore the authorized pinned files. Do not weaken the guard or recalibrate a replacement reference.
- Python/config error: use Python3.10.20 and the unchanged canonical config. No particular environment name is required.
- CUDA/OOM: review resources/setup; CPU inference is unvalidated. Do not silently shrink the input or swap the model.
- Output exists/path error: choose a new path inside WRINKLE_RUNTIME_ROOT. An absolute external runtime root is supported.
