# External application assets

RC3_GUI_PRESENTATION contains no checkpoint, face image or reference row. Parser executable source and its upstream demo README are also external; the MIT notice is retained. Configure authorized assets before process startup. No automatic downloader or alternate reference distribution exists.

| Variable | Purpose/type | Required? | Default and path handling |
|---|---|---|---|
| WRINKLE_CHECKPOINT | Canonical U-Net .pth file | All analysis | assets/segmentation/best_model.pth, or explicit override |
| WRINKLE_PARSER_SOURCE | Directory containing original model.py,resnet.py,LICENSE,README.md | External-photo mode | Default third_party/face_parsing_pytorch contains only the retained notice in RC3_GUI_PRESENTATION; supply an external pinned directory |
| WRINKLE_PARSER_CHECKPOINT | Parser .pth weights, independent of source | External-photo mode | assets/parser/79999_iter.pth, or explicit override |
| WRINKLE_WBAL_REFERENCE | Frozen100-row CSV | All WBAL analysis | assets/wbal_reference.csv, or explicit override |
| WRINKLE_ASSET_ROOT | Parent directory for default weight/reference paths | Optional | assets; individual overrides take precedence |
| WRINKLE_RUNTIME_ROOT | Writable private output directory | Optional override; writable root required | runtime; uploads/results are kept here and ignored |

Relative values use the repository root and absolute local paths are supported; neither depends on cwd. Restart the process after changing variables. `.env.example` is not auto-loaded. For an immutable RC review, keep actual assets/runtime files outside the candidate. A later source checkout can use ignored local defaults, but no such payload belongs in a published commit.

## U-Net checkpoint
Phase5 U-Net RGB1024, three input/two output channels, base64/bilinear architecture, Weighted CE + Dice training lineage, seed42/best epoch16. Canonical file size207283160 bytes; SHA256 `b4c4e066c48547f05bf3069cf56eebc62355e5a05b3ae91b8fca6e7507b38dce`. It is not distributed or advertised as an available GitHub Release download. The old dictionary interface includes model_state_dict and epoch metadata; strict state loading and app epoch/architecture/config checks remain intact. No format conversion is provided.

## Face parser
[Upstream source](https://github.com/zllrunning/face-parsing.PyTorch), revision `d2e684cf1588b46145635e8fe7bcc29544e5537e`. Obtain an authorized local pinned copy of model.py,resnet.py,LICENSE,README.md. All four file checksums in results/provenance/face_parser_source.json are still mandatory: executable-source integrity has not been weakened. The upstream README contains demo imagery/non-staged commands, so that document and its companion executable source are not published by this RC. They remain external runtime inputs, not project installation instructions. The original external-source configuration is the one exercised by the previous local runtime validation.

Set WRINKLE_PARSER_SOURCE to that full external directory. Do not copy extra training/example images into the candidate. The separate parser weight SHA256 is `468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567`; source MIT permission does not by itself clear weight/data distribution. No nested Git or Git subprocess is required. Missing files or changed bytes fail before import; conflicting model/resnet modules are rejected. The existing no-download initialization patch, labels1|10, parser normalization and strict state load are unchanged.

## Frozen WBAL reference
Exactly100 frozen prediction rows with pred_density and pred_skeleton_length are required. The original CSV hash is `e5551de0b0ebac81a10fc325d5a70ab8eb0f3829d6f791389450f4884a65333f`. The exact ordered two-column representation has hash `ae4f2a6ae3f11f5ec36bd936e92b2be0126d285d6b3483a1b0ea289dd4c30270`. Neither set of values is included. ID removal does not resolve face-derived disclosure rights. The loader requires accepted byte identity,100 finite rows and required features; arbitrary CSVs are refused. It does not fit, normalize or recalibrate a new distribution.

WBAL uses empirical midrank percentiles of density and skeleton length, their unweighted mean and fixed25/50/75 quartile boundaries. It is reference-relative, project-specific and nonclinical. A missing approved reference blocks analysis rather than returning a fabricated grade.

## Check and diagnose
`python scripts/check_assets.py --input-mode external` checks file presence/hashes without importing Torch or deserializing models. Missing assets exit2 with the relevant variable; mismatches are refused. Standardized mode skips parser source/weights only and still needs canonical U-Net/reference files. Full runtime still requires Python3.10.20 and the unchanged CUDA/AMP policy; the specific GPU model is not hard-coded and CPU inference is unvalidated. No checkpoint location CLI flag is invented: use the implemented environment variables.
