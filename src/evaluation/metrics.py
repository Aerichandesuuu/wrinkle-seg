"""Foreground metrics for deterministic binary wrinkle segmentation."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _safe_ratio(numerator: int, denominator: int, empty_value: float) -> float:
    return numerator / denominator if denominator else empty_value


@dataclass
class SegmentationMetricAccumulator:
    """Accumulate global foreground TP/FP/FN and derive overlap metrics.

    Inputs are integer class maps. If prediction and target are both empty
    across the evaluated data, Dice/IoU/precision/recall are defined as 1.0.
    The global aggregation matches the completed Phase 3 metric behavior.
    """

    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    predicted_foreground: int = 0
    target_foreground: int = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        if prediction.shape != target.shape:
            raise ValueError(f"prediction/target shape mismatch: {prediction.shape} vs {target.shape}")
        prediction_fg = prediction == 1
        target_fg = target == 1
        self.true_positive += int(torch.count_nonzero(prediction_fg & target_fg).item())
        self.false_positive += int(torch.count_nonzero(prediction_fg & ~target_fg).item())
        self.false_negative += int(torch.count_nonzero(~prediction_fg & target_fg).item())
        self.predicted_foreground += int(torch.count_nonzero(prediction_fg).item())
        self.target_foreground += int(torch.count_nonzero(target_fg).item())

    def update_from_logits(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        """Convert two-class logits with argmax, then update foreground counts."""
        self.update(torch.argmax(logits, dim=1), target)

    def compute(self) -> dict[str, float | int]:
        """Return Dice, IoU, precision, recall and their underlying counts."""
        dice_denominator = 2 * self.true_positive + self.false_positive + self.false_negative
        iou_denominator = self.true_positive + self.false_positive + self.false_negative
        precision_denominator = self.true_positive + self.false_positive
        recall_denominator = self.true_positive + self.false_negative
        return {
            "dice": _safe_ratio(2 * self.true_positive, dice_denominator, 1.0),
            "iou": _safe_ratio(self.true_positive, iou_denominator, 1.0),
            "precision": _safe_ratio(self.true_positive, precision_denominator, 1.0),
            "recall": _safe_ratio(self.true_positive, recall_denominator, 1.0),
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
            "predicted_foreground_pixels": self.predicted_foreground,
            "target_foreground_pixels": self.target_foreground,
        }
