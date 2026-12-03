"""Validate labeled bounding boxes against image dimensions."""

from pathlib import Path

from PIL import Image

from .schema import load_detections


def validate_annotations(image_path: Path, detections_path: Path) -> dict:
    with Image.open(image_path) as image:
        width, height = image.size
    detections = load_detections(str(detections_path))
    errors = []
    for index, detection in enumerate(detections):
        x, y, w, h = detection.box
        if x < 0 or y < 0 or x + w > width or y + h > height:
            errors.append(f"detection {index}: box {list(detection.box)} lies outside {width}x{height} image")
    return {"image": str(image_path), "detections": len(detections), "valid": not errors, "errors": errors}

