"""CLI: annotate a photo, score labeled predictions, or download optional weights."""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .evaluation import evaluate
from .model_files import download_model
from .render import annotate
from .schema import load_detections


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="visionforge", description="Annotate images and evaluate object detections")
    sub = root.add_subparsers(dest="command", required=True)
    a = sub.add_parser("annotate", help="Annotate one image; provide detections or a YOLOv3 model")
    a.add_argument("image", type=Path)
    a.add_argument("--output", type=Path, required=True, help="Annotated PNG/JPEG output path")
    a.add_argument("--detections", type=Path, help="JSON predictions; runs offline without YOLO")
    a.add_argument("--model-dir", type=Path, default=Path("models"))
    a.add_argument("--confidence", type=float, default=0.5)
    a.add_argument("--nms", type=float, default=0.4)
    a.add_argument("--size", type=int, default=416)
    e = sub.add_parser("eval", help="Compare detection JSON with labeled truth JSON")
    e.add_argument("--predictions", type=Path, required=True)
    e.add_argument("--truth", type=Path, required=True)
    e.add_argument("--iou", type=float, default=0.5)
    d = sub.add_parser("download-model", help="Download YOLOv3 files (large weights; online step)")
    d.add_argument("--model-dir", type=Path, default=Path("models"))
    return root


def run(args: argparse.Namespace) -> None:
    if args.command == "download-model":
        download_model(args.model_dir)
        return
    if args.command == "eval":
        print(json.dumps(evaluate(load_detections(str(args.predictions)), load_detections(str(args.truth)), args.iou), indent=2))
        return
    if args.output.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("--output must end in .png, .jpg, or .jpeg")
    with Image.open(args.image) as image:
        image.load()
        if args.detections is not None:
            detections = load_detections(str(args.detections))
        else:
            from .detector import YoloDetector

            root = args.model_dir
            detector = YoloDetector(str(root / "yolov3.cfg"), str(root / "yolov3.weights"), str(root / "coco.names"))
            detections = detector.detect(image, args.confidence, args.nms, args.size)
        result = annotate(image, detections)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.save(args.output)
    sidecar = args.output.with_suffix(".json")
    sidecar.write_text(json.dumps([d.to_dict() for d in detections], indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output} and {sidecar} ({len(detections)} detections)")


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, UnidentifiedImageError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0

