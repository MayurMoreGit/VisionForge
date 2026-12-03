"""Shared detection format: image pixel coordinates in xywh order."""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # left, top, width, height

    def __post_init__(self) -> None:
        if not self.label or not self.label.strip():
            raise ValueError("label must be nonempty")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if len(self.box) != 4 or self.box[2] <= 0 or self.box[3] <= 0:
            raise ValueError("box must be [x, y, positive width, positive height]")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Detection":
        box = raw["box"]
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError("box must have four coordinates")
        return cls(str(raw["label"]), float(raw["confidence"]), tuple(int(v) for v in box))

    def to_dict(self) -> dict[str, Any]:
        record = asdict(self)
        record["box"] = list(self.box)
        return record


def load_detections(path: str) -> list[Detection]:
    import json
    from pathlib import Path

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("detections JSON must be a list")
    return [Detection.from_dict(row) for row in data]

