"""Pinned zllrunning BiSeNet inference for the Phase 15 domain bridge.

The upstream source stays isolated under ``third_party``.  This wrapper only
adapts imports and safe checkpoint loading for the current PyTorch runtime;
architecture, learned parameters, preprocessing, and label semantics are
unchanged.
"""

from __future__ import annotations

import sys

from src.config.assets import verify_parser_source, require_sha256
from src.config.paths import PARSER_CHECKPOINT_SHA256
from pathlib import Path

import numpy as np
import torch
from PIL import Image


PARSER_SIZE = 512
PARSER_CLASSES = 19
PARSER_MEAN = (0.485, 0.456, 0.406)
PARSER_STD = (0.229, 0.224, 0.225)
SUPPORT_LABELS = (1, 10)
LABELS = (
    "background", "skin", "left_brow", "right_brow", "left_eye",
    "right_eye", "eye_glasses", "left_ear", "right_ear", "ear_ring",
    "nose", "mouth", "upper_lip", "lower_lip", "neck", "necklace",
    "cloth", "hair", "hat",
)


class FaceParserBridge:
    """Run the exact 19-class upstream BiSeNet under the project environment."""

    def __init__(self, source_dir: Path, checkpoint: Path, device: torch.device) -> None:
        source_dir = source_dir.resolve()
        verify_parser_source(source_dir)
        if not (source_dir / "model.py").is_file():
            raise FileNotFoundError(f"missing pinned parser source: {source_dir}")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing parser checkpoint: {checkpoint}")
        require_sha256(checkpoint, PARSER_CHECKPOINT_SHA256, "face-parser checkpoint")
        source_text = str(source_dir)
        if source_text in sys.path:
            sys.path.remove(source_text)
        sys.path.insert(0, source_text)
        # Upstream uses top-level imports (``from resnet import ...``), so the
        # pinned directory must be on sys.path.  No source file is modified.
        for module_name in ("model", "resnet"):
            existing = sys.modules.get(module_name)
            if existing is not None and Path(getattr(existing, "__file__", "")).resolve() != (source_dir / (module_name + ".py")).resolve():
                raise RuntimeError("Conflicting parser module already loaded: " + module_name)
        from model import BiSeNet  # type: ignore
        import torch.utils.model_zoo as model_zoo

        self.device = device
        # The 2019 constructor downloads ImageNet ResNet-18 initialization even
        # when a complete parser state_dict is immediately loaded.  Avoid that
        # obsolete network side effect; strict loading below replaces every
        # parameter and buffer with the official parser checkpoint.
        original_load_url = model_zoo.load_url
        try:
            model_zoo.load_url = lambda *args, **kwargs: {}
            self.model = BiSeNet(n_classes=PARSER_CLASSES).to(device)
        finally:
            model_zoo.load_url = original_load_url
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.mean = torch.tensor(PARSER_MEAN, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(PARSER_STD, dtype=torch.float32).view(3, 1, 1)

    @staticmethod
    def upstream_resize(image_rgb: np.ndarray) -> np.ndarray:
        """Match upstream PIL bilinear resize to the fixed 512x512 canvas."""
        if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"expected uint8 RGB HxWx3, got {image_rgb.shape} {image_rgb.dtype}")
        return np.asarray(
            Image.fromarray(image_rgb, mode="RGB").resize(
                (PARSER_SIZE, PARSER_SIZE), Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        ).copy()

    def predict(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return the upstream 512x512 integer argmax parsing map."""
        resized = self.upstream_resize(image_rgb)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div_(255.0)
        tensor = ((tensor - self.mean) / self.std).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)[0]
        parsing = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        if parsing.shape != (PARSER_SIZE, PARSER_SIZE):
            raise RuntimeError(f"unexpected parser output shape: {parsing.shape}")
        if int(parsing.max()) >= PARSER_CLASSES:
            raise RuntimeError(f"unexpected parser label range: {np.unique(parsing)}")
        return parsing


def support_from_parsing(parsing: np.ndarray) -> np.ndarray:
    """Apply the repository's immutable face/skin + nose mapping (1 or 10)."""
    parsing = np.asarray(parsing)
    if parsing.ndim != 2:
        raise ValueError(f"parsing map must be 2D: {parsing.shape}")
    return np.isin(parsing, SUPPORT_LABELS)
