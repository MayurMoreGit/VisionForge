"""Bounding box operations independent of image and model libraries."""

from .schema import Detection


def clip_box(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int, int, int] | None:
    x, y, w, h = box
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + w), min(height, y + h)
    if right <= left or bottom <= top:
        return None
    return left, top, right - left, bottom - top


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    overlap_w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    overlap_h = max(0, min(ay + ah, by + bh) - max(ay, by))
    overlap = overlap_w * overlap_h
    union = aw * ah + bw * bh - overlap
    return overlap / union if union > 0 else 0.0


def suppress_overlaps(detections: list[Detection], threshold: float) -> list[Detection]:
    """Greedy, class-aware nonmaximum suppression, highest confidence first."""
    if not 0 <= threshold <= 1:
        raise ValueError("NMS threshold must be between 0 and 1")
    chosen: list[Detection] = []
    for candidate in sorted(detections, key=lambda d: d.confidence, reverse=True):
        if all(candidate.label != other.label or iou(candidate.box, other.box) <= threshold for other in chosen):
            chosen.append(candidate)
    return chosen

