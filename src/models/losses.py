"""Losses for the two-class Phase 03 wrinkle segmentation baseline."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft multiclass Dice loss with equal background/wrinkle contribution.

    Both classes are included explicitly. Smoothing makes the overlap stable
    when a batch contains very few or no wrinkle pixels.
    """

    def __init__(self, num_classes: int = 2, smooth: float = 1.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4 or target.ndim != 3:
            raise ValueError(f"expected logits [B,C,H,W] and target [B,H,W], got {logits.shape}, {target.shape}")
        probabilities = torch.softmax(logits.float(), dim=1)
        target_one_hot = F.one_hot(target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        dimensions = (0, 2, 3)
        intersection = torch.sum(probabilities * target_one_hot, dim=dimensions)
        denominator = torch.sum(probabilities, dim=dimensions) + torch.sum(target_one_hot, dim=dimensions)
        dice_per_class = (2.0 * intersection + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice_per_class.mean()


class CrossEntropyDiceLoss(nn.Module):
    """Combine pixel classification (CE) with overlap-sensitive Dice loss."""

    def __init__(
        self,
        num_classes: int = 2,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        dice_smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.dice = DiceLoss(num_classes=num_classes, smooth=dice_smooth)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cross_entropy = F.cross_entropy(logits, target)
        dice = self.dice(logits, target)
        return self.ce_weight * cross_entropy + self.dice_weight * dice


class WeightedCrossEntropyDiceLoss(nn.Module):
    """Combine train-statistics-weighted CE with the unchanged Dice term."""

    def __init__(
        self,
        class_pixel_counts: list[int],
        num_classes: int = 2,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        dice_smooth: float = 1.0,
    ) -> None:
        super().__init__()
        counts = torch.as_tensor(class_pixel_counts, dtype=torch.float64)
        if counts.shape != (num_classes,) or bool(torch.any(counts <= 0)):
            raise ValueError("class_pixel_counts must contain one positive count per class")
        frequencies = counts / counts.sum()
        inverse_sqrt = torch.rsqrt(frequencies)
        normalized = (inverse_sqrt / inverse_sqrt.mean()).float()
        self.register_buffer("class_weights", normalized)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.dice = DiceLoss(num_classes=num_classes, smooth=dice_smooth)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cross_entropy = F.cross_entropy(logits, target, weight=self.class_weights)
        return self.ce_weight * cross_entropy + self.dice_weight * self.dice(logits, target)


class SoftClDiceLoss(nn.Module):
    """Differentiable foreground centerline-overlap loss.

    Soft erosion/opening use min/max pooling, so the skeleton remains in the
    autograd graph. clDice combines (a) predicted-centerline containment in
    the target and (b) target-centerline coverage by the prediction. This is
    why it can reward thin-structure continuity without hard morphology.
    """

    def __init__(self, iterations: int = 5, smooth: float = 1e-6) -> None:
        super().__init__()
        if iterations < 1:
            raise ValueError("soft skeleton iterations must be positive")
        self.iterations = iterations
        self.smooth = smooth

    @staticmethod
    def _soft_erode(image: torch.Tensor) -> torch.Tensor:
        horizontal = -F.max_pool2d(-image, kernel_size=(1, 3), stride=1, padding=(0, 1))
        vertical = -F.max_pool2d(-image, kernel_size=(3, 1), stride=1, padding=(1, 0))
        return torch.minimum(horizontal, vertical)

    @staticmethod
    def _soft_dilate(image: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(image, kernel_size=3, stride=1, padding=1)

    def _soft_open(self, image: torch.Tensor) -> torch.Tensor:
        return self._soft_dilate(self._soft_erode(image))

    def soft_skeleton(self, image: torch.Tensor) -> torch.Tensor:
        """Approximate a centerline through iterative differentiable thinning."""
        opened = self._soft_open(image)
        skeleton = F.relu(image - opened)
        current = image
        for _ in range(self.iterations):
            current = self._soft_erode(current)
            opened = self._soft_open(current)
            delta = F.relu(current - opened)
            skeleton = skeleton + F.relu(delta - skeleton * delta)
        return skeleton

    def forward(self, foreground_probability: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if foreground_probability.ndim != 4 or foreground_probability.shape[1] != 1:
            raise ValueError("clDice expects foreground probability [B,1,H,W]")
        target_float = (target == 1).unsqueeze(1).float()
        prediction_skeleton = self.soft_skeleton(foreground_probability.float())
        target_skeleton = self.soft_skeleton(target_float)
        dimensions = (1, 2, 3)
        topology_precision = (
            (prediction_skeleton * target_float).sum(dim=dimensions) + self.smooth
        ) / (prediction_skeleton.sum(dim=dimensions) + self.smooth)
        topology_sensitivity = (
            (target_skeleton * foreground_probability.float()).sum(dim=dimensions) + self.smooth
        ) / (target_skeleton.sum(dim=dimensions) + self.smooth)
        cldice = (2.0 * topology_precision * topology_sensitivity) / (
            topology_precision + topology_sensitivity + self.smooth
        )
        return 1.0 - cldice.mean()


class WeightedCrossEntropyDiceClDiceLoss(nn.Module):
    """Phase 7 candidate: unchanged weighted CE+Dice plus soft-clDice."""

    def __init__(
        self,
        class_pixel_counts: list[int],
        num_classes: int = 2,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        dice_smooth: float = 1.0,
        lambda_struct: float = 0.25,
        skeleton_iterations: int = 5,
        cldice_smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        weighted = WeightedCrossEntropyDiceLoss(
            class_pixel_counts=class_pixel_counts,
            num_classes=num_classes,
            ce_weight=ce_weight,
            dice_weight=dice_weight,
            dice_smooth=dice_smooth,
        )
        self.register_buffer("class_weights", weighted.class_weights.detach().clone())
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.lambda_struct = lambda_struct
        self.dice = DiceLoss(num_classes=num_classes, smooth=dice_smooth)
        self.cldice = SoftClDiceLoss(iterations=skeleton_iterations, smooth=cldice_smooth)

    def components(self, logits: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """Expose components for the mandatory Phase 7 smoke audit."""
        weighted_ce = F.cross_entropy(logits, target, weight=self.class_weights)
        dice = self.dice(logits, target)
        foreground_probability = torch.softmax(logits.float(), dim=1)[:, 1:2]
        structural = self.cldice(foreground_probability, target)
        total = self.ce_weight * weighted_ce + self.dice_weight * dice + self.lambda_struct * structural
        return {
            "weighted_ce": weighted_ce,
            "dice_loss": dice,
            "structural_loss": structural,
            "total_loss": total,
        }

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.components(logits, target)["total_loss"]


class FocalDiceLoss(nn.Module):
    """Combine unweighted multiclass focal loss with the unchanged Dice term."""

    def __init__(
        self,
        gamma: float = 2.0,
        num_classes: int = 2,
        focal_weight: float = 1.0,
        dice_weight: float = 1.0,
        dice_smooth: float = 1.0,
    ) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError("focal gamma must be non-negative")
        self.gamma = gamma
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.dice = DiceLoss(num_classes=num_classes, smooth=dice_smooth)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cross_entropy = F.cross_entropy(logits, target, reduction="none")
        probability_true_class = torch.exp(-cross_entropy)
        focal = ((1.0 - probability_true_class) ** self.gamma * cross_entropy).mean()
        return self.focal_weight * focal + self.dice_weight * self.dice(logits, target)


class TverskyLoss(nn.Module):
    """Foreground Tversky loss with explicit FP/FN penalties."""

    def __init__(
        self,
        alpha_fp: float = 0.6,
        beta_fn: float = 0.4,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        if alpha_fp < 0 or beta_fn < 0 or not math.isclose(alpha_fp + beta_fn, 1.0):
            raise ValueError("Tversky alpha_fp and beta_fn must be non-negative and sum to 1")
        self.alpha_fp = alpha_fp
        self.beta_fn = beta_fn
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4 or logits.shape[1] != 2 or target.ndim != 3:
            raise ValueError("Tversky expects logits [B,2,H,W] and target [B,H,W]")
        foreground_probability = torch.softmax(logits.float(), dim=1)[:, 1]
        foreground_target = (target == 1).float()
        true_positive = torch.sum(foreground_probability * foreground_target)
        false_positive = torch.sum(foreground_probability * (1.0 - foreground_target))
        false_negative = torch.sum((1.0 - foreground_probability) * foreground_target)
        index = (true_positive + self.smooth) / (
            true_positive
            + self.alpha_fp * false_positive
            + self.beta_fn * false_negative
            + self.smooth
        )
        return 1.0 - index


def build_loss(config: dict[str, Any]) -> nn.Module:
    """Build the configured loss while preserving Phase 3 CE+Dice behavior."""
    loss_name = str(config.get("loss_name", "cross_entropy_dice"))
    common = {
        "num_classes": config["num_classes"],
        "dice_weight": config["dice_weight"],
        "dice_smooth": config["dice_smooth"],
    }
    if loss_name == "cross_entropy_dice":
        return CrossEntropyDiceLoss(ce_weight=config["ce_weight"], **common)
    if loss_name == "weighted_cross_entropy_dice":
        if config.get("class_weight_transform") != "sqrt_inverse_frequency_mean_one":
            raise ValueError("Phase 5 weighted CE requires sqrt_inverse_frequency_mean_one")
        return WeightedCrossEntropyDiceLoss(
            class_pixel_counts=list(config["class_pixel_counts"]),
            ce_weight=config["ce_weight"],
            **common,
        )
    if loss_name == "weighted_cross_entropy_dice_cldice":
        if config.get("class_weight_transform") != "sqrt_inverse_frequency_mean_one":
            raise ValueError("Phase 7 weighted CE requires sqrt_inverse_frequency_mean_one")
        return WeightedCrossEntropyDiceClDiceLoss(
            class_pixel_counts=list(config["class_pixel_counts"]),
            ce_weight=config["ce_weight"],
            lambda_struct=float(config["lambda_struct"]),
            skeleton_iterations=int(config["skeleton_iterations"]),
            cldice_smooth=float(config.get("cldice_smooth", 1e-6)),
            **common,
        )
    if loss_name == "focal_dice":
        return FocalDiceLoss(
            gamma=float(config["focal_gamma"]),
            focal_weight=float(config.get("focal_weight", 1.0)),
            **common,
        )
    if loss_name == "tversky":
        return TverskyLoss(
            alpha_fp=float(config["tversky_alpha_fp"]),
            beta_fn=float(config["tversky_beta_fn"]),
            smooth=float(config["dice_smooth"]),
        )
    raise ValueError(f"unknown loss_name: {loss_name}")
