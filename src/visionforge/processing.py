"""Shared single-image pipeline for CLI and batch processing."""

import json
from pathlib import Path
from typing import Protocol

from PIL import Image

from .render import annotate
from .schema import Detection, load_detections


class Detector(Protocol):
    def detect(self, image: Image.Image, confidence: float = 0.5, nms: float = 0.4, size: int = 416) -> list[Detection]: ...


def process_image(image_path: Path, output: Path, *, detections_path: Path | None = None,
                  detector: Detector | None = None, confidence: float = 0.5,
                  nms: float = 0.4, size: int = 416) -> list[Detection]:
    if output.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("output must end in .png, .jpg, or .jpeg")
    if detections_path is None and detector is None:
        raise ValueError("provide detections_path or detector")
    if detections_path is not None and detector is not None:
        raise ValueError("choose detections_path or detector")
    if image_path.resolve() == output.resolve():
        raise ValueError("output must differ from input image")
    with Image.open(image_path) as opened:
        opened.load()
        image = opened.convert("RGB")
    predictions = (load_detections(str(detections_path)) if detections_path is not None
                   else detector.detect(image, confidence, nms, size))
    rendered = annotate(image, predictions)
    output.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(output)
    output.with_suffix(".json").write_text(json.dumps([item.to_dict() for item in predictions], indent=2) + "\n", encoding="utf-8")
    return predictions

