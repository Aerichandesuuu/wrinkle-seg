"""Paired image/mask transforms for supervised wrinkle segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as vision_functional


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert uint8 RGB `[H,W,3]` to float32 `[3,H,W]` in `[0,1]`.

    Keeping this transformation explicit documents the only photometric
    normalization used by Phase 3; no augmentation is performed here.
    """
    return torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)


def mask_to_class_tensor(mask: np.ndarray) -> torch.Tensor:
    """Map a binary uint8 mask from `{0,255}` to int64 class labels `{0,1}`."""
    return torch.from_numpy((mask == 255).astype(np.int64, copy=False))


class PairedTransform(Protocol):
    """Convert one RGB image and its mask into aligned training tensors."""

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        ...


class EvaluationTransform:
    """Apply only the fixed Phase 3 tensor conversion for validation/test."""

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return image_to_tensor(image), mask_to_class_tensor(mask)


@dataclass(frozen=True)
class LightAugmentationParameters:
    """Sampled values shared by the paired geometric transform."""

    horizontal_flip: bool
    rotation_degrees: float
    brightness_factor: float
    contrast_factor: float


class LightTrainTransform:
    """Apply mild train-only augmentation while preserving image/mask geometry.

    Flip and rotation are shared. RGB rotation is bilinear, while the class
    mask always uses nearest-neighbor interpolation. Brightness and contrast
    affect only RGB pixels. Black masked-face background is restored after
    contrast adjustment so augmentation does not invent non-face context.
    """

    def __init__(
        self,
        horizontal_flip_probability: float = 0.5,
        rotation_degrees: float = 5.0,
        brightness_range: tuple[float, float] = (0.9, 1.1),
        contrast_range: tuple[float, float] = (0.9, 1.1),
    ) -> None:
        if not 0.0 <= horizontal_flip_probability <= 1.0:
            raise ValueError("horizontal flip probability must be in [0,1]")
        if rotation_degrees < 0.0:
            raise ValueError("rotation_degrees must be non-negative")
        for name, bounds in (("brightness", brightness_range), ("contrast", contrast_range)):
            if len(bounds) != 2 or bounds[0] <= 0.0 or bounds[0] > bounds[1]:
                raise ValueError(f"invalid {name} range: {bounds}")
        self.horizontal_flip_probability = float(horizontal_flip_probability)
        self.rotation_degrees = float(rotation_degrees)
        self.brightness_range = tuple(float(value) for value in brightness_range)
        self.contrast_range = tuple(float(value) for value in contrast_range)

    @staticmethod
    def _uniform(
        lower: float,
        upper: float,
        generator: torch.Generator | None,
    ) -> float:
        draw = float(torch.rand((), generator=generator).item())
        return lower + (upper - lower) * draw

    def sample_parameters(
        self, generator: torch.Generator | None = None
    ) -> LightAugmentationParameters:
        """Sample one reproducible transform specification from PyTorch RNG."""
        flip = float(torch.rand((), generator=generator).item()) < self.horizontal_flip_probability
        angle = self._uniform(-self.rotation_degrees, self.rotation_degrees, generator)
        brightness = self._uniform(*self.brightness_range, generator)
        contrast = self._uniform(*self.contrast_range, generator)
        return LightAugmentationParameters(flip, angle, brightness, contrast)

    def apply_with_parameters(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        parameters: LightAugmentationParameters,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply explicit parameters; used by both training and visual audit."""
        image_tensor = image_to_tensor(image)
        mask_tensor = mask_to_class_tensor(mask)
        if parameters.horizontal_flip:
            image_tensor = vision_functional.hflip(image_tensor)
            mask_tensor = vision_functional.hflip(mask_tensor)

        image_tensor = vision_functional.rotate(
            image_tensor,
            parameters.rotation_degrees,
            interpolation=InterpolationMode.BILINEAR,
            expand=False,
            fill=0.0,
        )
        mask_tensor = vision_functional.rotate(
            mask_tensor.unsqueeze(0),
            parameters.rotation_degrees,
            interpolation=InterpolationMode.NEAREST,
            expand=False,
            fill=0,
        ).squeeze(0).to(torch.int64)

        # Contrast can lift a black background toward the image mean. Preserve
        # the deterministic masked-face support after geometric augmentation.
        face_support = torch.any(image_tensor > 0.0, dim=0, keepdim=True)
        image_tensor = vision_functional.adjust_brightness(
            image_tensor, parameters.brightness_factor
        )
        image_tensor = vision_functional.adjust_contrast(
            image_tensor, parameters.contrast_factor
        )
        image_tensor = image_tensor.clamp_(0.0, 1.0)
        image_tensor = image_tensor.masked_fill(~face_support, 0.0)

        values = set(torch.unique(mask_tensor).tolist())
        if not values.issubset({0, 1}):
            raise ValueError(f"augmented mask is not binary: {sorted(values)}")
        return image_tensor.contiguous(), mask_tensor.contiguous()

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return self.apply_with_parameters(image, mask, self.sample_parameters())


def build_evaluation_transform() -> EvaluationTransform:
    """Return the strictly deterministic validation/test transform."""
    return EvaluationTransform()


def build_train_transform(config: dict[str, Any]) -> PairedTransform:
    """Build the configured train transform without affecting old configs."""
    augmentation = config.get("augmentation")
    if not augmentation or not bool(augmentation.get("enabled", False)):
        return build_evaluation_transform()
    if str(augmentation.get("mask_interpolation", "nearest")).lower() != "nearest":
        raise ValueError("training mask interpolation must be nearest")
    return LightTrainTransform(
        horizontal_flip_probability=float(augmentation["horizontal_flip_probability"]),
        rotation_degrees=float(augmentation["rotation_degrees"]),
        brightness_range=tuple(augmentation["brightness_range"]),
        contrast_range=tuple(augmentation["contrast_range"]),
    )
