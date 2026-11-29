# Third-party notices and external dependencies

The owner has not selected/authorized a repository-wide project license. This notice does not grant rights to all project code, data, checkpoints or derivative results.

**Face parser:** zllrunning/face-parsing.PyTorch, revisiond2e684cf1588b46145635e8fe7bcc29544e5537e. MIT Copyright2019 zll is retained verbatim at third_party/face_parsing_pytorch/LICENSE. Executable model.py/resnet.py and the upstream demo README are external in RC2_GUI_VI. Obtain an authorized pinned source directory and configure WRINKLE_PARSER_SOURCE; all four original hashes remain required. The upstream README's imagery/non-staged training commands are not release documentation. Source MIT does not itself clear parser weight/data distribution. [Original repository](https://github.com/zllrunning/face-parsing.PyTorch).

**Swin-Unet:** revision46ed94d9ec114feb0fb207a7a6ca327c88742369 is referenced, not vendored. Its unresolved complete-license evidence remains REVIEW_REQUIRED. Frozen comparison results do not imply source/weight clearance.

**Boundary reference:** retained MIT notice at results/provenance/boundary_loss_ablation/references/LICENSE. Method citation: Kervadec et al., MIDL2019; original reference revision171c32d88a4ce59af8be46fb88b96d3637b9515b. The reference loss/utils code is not bundled.

**Packages:** Torch/torchvision, NumPy, Pillow, OpenCV, pandas, SciPy, PyYAML, tqdm and Streamlit are external dependencies, not vendored. Review their version-specific notices before publication. Optional Ultralytics8.3.40 has [AGPL-3.0 upstream terms](https://github.com/ultralytics/ultralytics/blob/v8.3.40/LICENSE), is not required by the GUI and is not bundled. Optional research requirements do not promise a runnable training pipeline.

**Data/models:** official FFHQ/FFHQ-Wrinkle sources and image attribution are described in data/README.md. All model weights, datasets, split identifiers and WBAL reference values remain separately gated. No asset distribution is authorized here. There is no institutional endorsement claim.
