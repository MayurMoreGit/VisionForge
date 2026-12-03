"""Read a small, image-keyed evaluation dataset with strict matching IDs."""

import json
from pathlib import Path

from .evaluation import evaluate
from .schema import Detection


def load_dataset(path: Path) -> dict[str, list[Detection]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError("dataset JSON must be a nonempty object keyed by image filename")
    result = {}
    for image_name, rows in data.items():
        if not isinstance(image_name, str) or not image_name or not isinstance(rows, list):
            raise ValueError("each dataset entry must have an image filename and a detection list")
        result[image_name] = [Detection.from_dict(row) for row in rows]
    return result


def evaluate_dataset(predictions: dict[str, list[Detection]], truth: dict[str, list[Detection]], threshold: float = .5) -> dict:
    if set(predictions) != set(truth):
        raise ValueError(f"image IDs differ: predictions-only={sorted(set(predictions)-set(truth))}, truth-only={sorted(set(truth)-set(predictions))}")
    per_image = {name: evaluate(predictions[name], truth[name], threshold) for name in sorted(truth)}
    classes = sorted({d.label for images in (predictions, truth) for detections in images.values() for d in detections})
    per_class = {}
    for label in classes:
        scores = [evaluate([d for d in predictions[name] if d.label == label],
                           [d for d in truth[name] if d.label == label], threshold) for name in sorted(truth)]
        per_class[label] = _combine(scores, threshold)
    return {"images": len(truth), "micro": _combine(list(per_image.values()), threshold),
            "per_class": per_class, "per_image": per_image}


def _combine(scores: list[dict], threshold: float) -> dict:
    tp, fp, fn = (sum(item[key] for item in scores) for key in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "iou_threshold": threshold}

