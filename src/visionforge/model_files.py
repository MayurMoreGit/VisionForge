"""Explicit downloader for the original YOLOv3 reference files."""

from pathlib import Path
from urllib.request import Request, urlopen


MODEL_FILES = {
    "yolov3.cfg": ("https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",),
    "yolov3.weights": (
        # URL from the YOLOv3 author's own documentation; the old /media/ URL can return 403.
        "https://data.pjreddie.com/files/yolov3.weights",
        "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov3.weights",
    ),
    "coco.names": ("https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names",),
}

EXPECTED_WEIGHTS_BYTES = 248_007_048


def _download_with_fallback(target: Path, urls: tuple[str, ...], expected_size: int | None = None) -> str:
    partial = target.with_name(target.name + ".part")
    failures = []
    for url in urls:
        print(f"Downloading {target.name} from {url}", flush=True)
        try:
            request = Request(url, headers={"User-Agent": "Mozilla/5.0 (VisionForge model downloader)"})
            with urlopen(request, timeout=30) as response, partial.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            size = partial.stat().st_size
            if not size or (expected_size is not None and size != expected_size):
                raise ValueError(f"unexpected file size {size} bytes (expected {expected_size})")
            partial.replace(target)
            return url
        except Exception as exc:
            failures.append(f"{url}: {exc}")
            partial.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {target.name}. Sources tried: " + " | ".join(failures))


def download_model(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for filename, urls in MODEL_FILES.items():
        target = destination / filename
        if target.is_file() and target.stat().st_size:
            print(f"Already present: {target}")
            continue
        _download_with_fallback(target, urls, EXPECTED_WEIGHTS_BYTES if filename == "yolov3.weights" else None)

