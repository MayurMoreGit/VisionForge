"""Render boxes with Pillow; no model required."""

from PIL import Image, ImageDraw, ImageFont

from .geometry import clip_box
from .schema import Detection


def annotate(image: Image.Image, detections: list[Detection]) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default()
    for detection in detections:
        box = clip_box(detection.box, *output.size)
        if box is None:
            continue
        x, y, w, h = box
        draw.rectangle((x, y, x + w - 1, y + h - 1), outline="#20ee70", width=2)
        caption = f"{detection.label} {detection.confidence:.2f}"
        left, top, right, bottom = draw.textbbox((0, 0), caption, font=font)
        text_h, text_w = bottom - top, right - left
        text_y = y - text_h - 6 if y - text_h - 6 >= 0 else y + 2
        draw.rectangle((x, text_y, min(output.width - 1, x + text_w + 5), text_y + text_h + 4), fill="#072118")
        draw.text((x + 2, text_y + 2), caption, fill="white", font=font)
    return output

