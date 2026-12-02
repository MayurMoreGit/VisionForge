"""Offline detection evaluation against explicitly labeled ground truth."""

from .geometry import iou
from .schema import Detection


def evaluate(predictions: list[Detection], truth: list[Detection], threshold: float = 0.5) -> dict:
    """Micro precision, recall and F1; match each truth once, within its class."""
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0,1]")
    matched: set[int] = set()
    tp = 0
    for prediction in sorted(predictions, key=lambda d: d.confidence, reverse=True):
        candidates = [(iou(prediction.box, target.box), index) for index, target in enumerate(truth)
                      if index not in matched and prediction.label == target.label]
        if candidates:
            overlap, index = max(candidates)
            if overlap >= threshold:
                matched.add(index)
                tp += 1
    fp, fn = len(predictions) - tp, len(truth) - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "iou_threshold": threshold}

