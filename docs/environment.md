# Environment profiles and evidence

**Previously validated local runtime:** Windows, Python3.10.20, torch2.5.1, torchvision0.20.1, CUDA12.1/cuDNN90100, RTX4050 Laptop GPU (6438780928 bytes reported VRAM). This GPU model is observed hardware, not a verified mandatory model. No Linux/macOS/CPU inference or universal device compatibility is claimed.

**Minimal GUI:** requirements.txt declares the ten direct runtime distributions. requirements-gui.txt is an alias. The existing environment passed bounded imports/runtime previously; installing these requirements on a fresh machine was not tested. Follow the official pinned Torch wheel guidance linked by README. Final review installed/activated/changed no environment and ran no inference.

**Optional study:** requirements-benchmark.txt and requirements-yolo.txt describe selected historical extras, not a complete locked/reproducible training environment. MONAI/Transformers/Ultralytics/MediaPipe/Swin extras are not needed by the GUI. MediaPipe0.10.32 applied only to historical landmark work; no runnable landmark CLI is bundled. Optional YOLO has its own license gate and no full-training claim.

**External assets:** weights, the full pinned parser source directory and the original frozen WBAL reference are configured before import. Source hash verification and missing-asset gates do not depend on a nested Git checkout. Assets are not installed/downloaded automatically. See assets.md and runtime_validation.md for setup and scope.
