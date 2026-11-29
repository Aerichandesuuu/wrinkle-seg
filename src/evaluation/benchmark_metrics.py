"""Versioned binary benchmark metrics; historical metrics remain unchanged.

Inputs are full-frame {0,1} masks on one fixed benchmark grid. Overlap metrics
aggregate confusion counts globally; surface metrics average per image.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F

POLICY_VERSION = "binary_wrinkle_benchmark_v1"
BOUNDARY_TOLERANCES = (1, 2, 4)


def adapt_two_class_logits(logits: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Return binary [B,H,W] after float32 bilinear resizing, then argmax.

Model wrappers must extract their two-class tensor before calling this adapter.
Resize logits, never an already-thresholded mask; ties select background.
"""
    if logits.ndim != 4 or logits.shape[1] != 2 or not torch.isfinite(logits).all():
        raise ValueError("Expected finite logits [B,2,h,w]")
    if len(size) != 2 or min(size) < 1:
        raise ValueError("Invalid benchmark dimensions")
    logits = logits.float()
    if logits.shape[-2:] != size:
        logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
    return logits.argmax(dim=1).to(torch.uint8)


def _binary(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2 or min(array.shape) < 1 or not np.isin(array, (0, 1)).all():
        raise ValueError("Expected a nonempty 2D array with values 0/1")
    return array.astype(bool, copy=False)


def _overlap(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    def ratio(n, d, empty=1.0):
        return float(n / d) if d else float(empty)
    foreground_iou = ratio(tp, tp + fp + fn)
    background_iou = ratio(tn, tn + fp + fn)
    both_empty = tp + fp + fn == 0
    return {"wrinkle_dice": ratio(2*tp, 2*tp+fp+fn), "wrinkle_iou": foreground_iou,
            "background_iou": background_iou, "miou": (foreground_iou+background_iou)/2,
            "precision": ratio(tp,tp+fp,float(both_empty)),
            "recall": ratio(tp,tp+fn,float(both_empty))}


def evaluate_binary_mask(prediction: np.ndarray, target: np.ndarray) -> dict:
    """Measure one pair, including finite HD95 and boundary F1 empty policies.

Surface = foreground minus 4-neighbour erosion, with outside-image background.
HD95 = max of directional 95th percentiles of Euclidean surface distances.
"""
    prediction, target = _binary(prediction), _binary(target)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must share the benchmark grid")
    tp = int(np.count_nonzero(prediction & target))
    fp = int(np.count_nonzero(prediction & ~target))
    fn = int(np.count_nonzero(~prediction & target))
    tn = prediction.size-tp-fp-fn
    result = {**_overlap(tp,fp,fn,tn),"tp":tp,"fp":fp,"fn":fn,"tn":tn,
              "prediction_empty":not bool(prediction.any()),"target_empty":not bool(target.any())}
    if result['prediction_empty'] or result['target_empty']:
        both_empty = result['prediction_empty'] and result['target_empty']
        result['hd95'] = 0.0 if both_empty else math.hypot(prediction.shape[0]-1,prediction.shape[1]-1)
        result.update({f'boundary_f1_{t}px':float(both_empty) for t in BOUNDARY_TOLERANCES})
        return result
    structure = ndimage.generate_binary_structure(2,1)
    pb = prediction & ~ndimage.binary_erosion(prediction,structure=structure,border_value=0)
    gb = target & ~ndimage.binary_erosion(target,structure=structure,border_value=0)
    pred_to_gt = ndimage.distance_transform_edt(~gb)[pb]
    gt_to_pred = ndimage.distance_transform_edt(~pb)[gb]
    result['hd95'] = float(max(np.percentile(pred_to_gt,95,method='linear'),
                              np.percentile(gt_to_pred,95,method='linear')))
    for tolerance in BOUNDARY_TOLERANCES:
        precision = float(np.mean(pred_to_gt <= tolerance))
        recall = float(np.mean(gt_to_pred <= tolerance))
        result[f'boundary_f1_{tolerance}px'] = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    return result


def evaluate_binary_pairs(pairs: Iterable[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Evaluate one fixed-resolution dataset with micro overlap and macro surfaces."""
    rows = []
    shape = None
    for prediction, target in pairs:
        current = np.asarray(target).shape
        if shape is not None and current != shape:
            raise ValueError("Mixed benchmark resolutions are forbidden")
        shape = current
        rows.append(evaluate_binary_mask(prediction,target))
    if not rows:
        raise ValueError("No samples to evaluate")
    counts = {k:sum(r[k] for r in rows) for k in ('tp','fp','fn','tn')}
    metrics = _overlap(**counts)
    metrics.update({k:float(np.mean([r[k] for r in rows]))
                    for k in ('hd95',*(f'boundary_f1_{t}px' for t in BOUNDARY_TOLERANCES))})
    metrics['empty_prediction_rate'] = float(np.mean([r['prediction_empty'] for r in rows]))
    one_empty = sum(r['prediction_empty'] != r['target_empty'] for r in rows)
    empty_cases = {'one_empty_count':one_empty,'one_empty_rate':one_empty/len(rows),
                   'both_empty_count':sum(r['prediction_empty'] and r['target_empty'] for r in rows),
                   'target_empty_count':sum(r['target_empty'] for r in rows)}
    return {'policy_version':POLICY_VERSION,'resolution':list(shape),'sample_count':len(rows),
            'test':metrics,'confusion_counts':counts,'empty_cases':empty_cases,'per_sample':rows}
