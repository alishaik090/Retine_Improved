"""Original field-of-view-aware binary segmentation metrics."""
from __future__ import annotations

import numpy as np


def binary_metrics(target: np.ndarray, prediction: np.ndarray, valid_mask: np.ndarray | None = None) -> dict[str, float]:
    target_image = target.astype(bool)
    prediction_image = prediction.astype(bool)
    target = target_image.ravel()
    prediction = prediction_image.ravel()
    cldice_target = target_image
    cldice_prediction = prediction_image
    if valid_mask is not None:
        valid = valid_mask.astype(bool).ravel()
        target, prediction = target[valid], prediction[valid]
        valid_image = valid_mask.astype(bool)
        cldice_target = target_image & valid_image
        cldice_prediction = prediction_image & valid_image
    tp = int(np.logical_and(target, prediction).sum())
    fp = int(np.logical_and(~target, prediction).sum())
    fn = int(np.logical_and(target, ~prediction).sum())
    tn = int(np.logical_and(~target, ~prediction).sum())
    eps = 1e-8
    return {
        "dice": float((2 * tp + eps) / (2 * tp + fp + fn + eps)),
        "iou": float((tp + eps) / (tp + fp + fn + eps)),
        "precision": float((tp + eps) / (tp + fp + eps)),
        "recall": float((tp + eps) / (tp + fn + eps)),
        "specificity": float((tn + eps) / (tn + fp + eps)),
        "pixel_accuracy": float((tp + tn + eps) / (tp + tn + fp + fn + eps)),
        "cldice": cldice(cldice_target, cldice_prediction),
    }


def mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def roc_auc(target: np.ndarray, score: np.ndarray, valid_mask: np.ndarray | None = None) -> float:
    """Compute ROC-AUC from ranks without adding a scikit-learn runtime dependency."""
    truth = target.astype(bool).ravel()
    values = score.astype(float).ravel()
    if valid_mask is not None:
        valid = valid_mask.astype(bool).ravel()
        truth, values = truth[valid], values[valid]
    positives = int(truth.sum())
    negatives = int((~truth).sum())
    if not positives or not negatives:
        raise ValueError("ROC-AUC requires at least one positive and one negative pixel.")
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    positive_rank_sum = float(ranks[truth].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def cldice(target: np.ndarray, prediction: np.ndarray) -> float:
    """Topology-sensitive clDice using morphological skeletons for binary vessel masks."""
    target_skeleton = _morphological_skeleton(target.astype(bool))
    prediction_skeleton = _morphological_skeleton(prediction.astype(bool))
    eps = 1e-8
    topology_precision = float(np.logical_and(prediction_skeleton, target).sum() / (prediction_skeleton.sum() + eps))
    topology_sensitivity = float(np.logical_and(target_skeleton, prediction).sum() / (target_skeleton.sum() + eps))
    return float((2 * topology_precision * topology_sensitivity + eps) / (topology_precision + topology_sensitivity + eps))


def _morphological_skeleton(mask: np.ndarray) -> np.ndarray:
    """Small NumPy implementation of iterative 8-neighbour morphological skeletonization."""
    working = mask.copy()
    skeleton = np.zeros_like(working)
    while working.any():
        eroded = _erode_8(working)
        opened = _dilate_8(eroded)
        skeleton |= working & ~opened
        working = eroded
    return skeleton


def _erode_8(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, constant_values=False)
    return np.logical_and.reduce([padded[row : row + mask.shape[0], col : col + mask.shape[1]] for row in range(3) for col in range(3)])


def _dilate_8(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, constant_values=False)
    return np.logical_or.reduce([padded[row : row + mask.shape[0], col : col + mask.shape[1]] for row in range(3) for col in range(3)])
