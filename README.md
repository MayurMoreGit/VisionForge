# VisionForge

A small, CPU-friendly Python project for labeling objects in an image. It grew from a single-file OpenCV + YOLOv3 image annotation script. Image rendering, detection, geometry, the CLI, and evaluation now have separate responsibilities.

**What it does:** Draws detection boxes and labels; saves a matching JSON file. It can run with supplied detections offline, or detect objects with YOLOv3 and OpenCV. It includes a small evaluation harness for manually labeled data. It does **not** claim to classify scenes: the original ResNet18 code printed `Scene_<ImageNet class id>`, which is not a scene category.

## Quick start (Windows PowerShell)

Python 3.10 or newer is required. Open PowerShell in the extracted `visionforge` directory:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\visionforge.exe annotate examples/sample.png --detections examples/predictions.json --output output/demo.png
.\.venv\Scripts\visionforge.exe eval --predictions examples/predictions.json --truth examples/truth.json
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

These commands call the virtual environment directly, so PowerShell activation is unnecessary. On macOS/Linux, activate with `source .venv/bin/activate` and use `python` / `visionforge` without the `.venv\Scripts\` prefix.

`output/demo.png` and `output/demo.json` will be created. The sample is a **synthetic drawing**, and the JSON boxes were entered manually. This checks the annotation and scoring pipeline; it is not proof of model accuracy.

## Detect objects in your own image

YOLO inference is optional and needs OpenCV and approximately 237 MB of model weights. The model downloads only if you run the explicit download command; it requires internet access and the upstream host to be available.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[detector]"
.\.venv\Scripts\visionforge.exe download-model
.\.venv\Scripts\visionforge.exe annotate "C:\path\to\photo.jpg" --output output/photo.png
```

The defaults are confidence `0.5`, NMS IoU `0.4`, model input size `416` (a multiple of 32), and model directory `models/`. Use `--confidence`, `--nms`, `--size`, and `--model-dir` to change them. Larger input sizes cost more CPU time. You may supply your own matching `yolov3.cfg`, `yolov3.weights`, and `coco.names` in `--model-dir`; do not commit weights to Git. Upstream sources are listed in `src/visionforge/model_files.py`. The downloader uses the author's documented `data.pjreddie.com` URL, then a Darknet GitHub release as a fallback if the first host fails, and checks the expected weight file size. If both hosts are blocked on your network, download the file in a browser and save it as `models/yolov3.weights`.

## Publish this project on GitHub

Publish the **contents of the inner `visionforge` directory**, where this README and `pyproject.toml` live. Do not upload the ZIP as a single repository file. On GitHub, create a new empty repository named `visionforge`; do not initialize it with a README, license, or `.gitignore`, since these already exist here. Then open PowerShell in this directory and run:

```powershell
git init
git branch -M main
git add .
git status --short
```

Check that `.venv/`, `models/`, `output/`, and `*.weights` do not appear among the staged files. The existing `.gitignore` excludes local environments, downloaded models, and generated outputs. Once the staged list looks right, replace `YOUR_USERNAME` below with your GitHub username:

```powershell
git commit -m "Initial VisionForge release"
git remote add origin https://github.com/YOUR_USERNAME/visionforge.git
git push -u origin main
```

If Git reports that your name or email is unknown, set them using `git config --global user.name "Your Name"` and `git config --global user.email "you@example.com"`, then retry the commit. GitHub may prompt you to sign in during the push.

**Dependencies do not belong in the repository.** Commit `pyproject.toml`, which declares Pillow and NumPy plus optional OpenCV, rather than installed packages in `.venv/`. Commit source files (`src/`), tests, examples, documentation, license, and `.github/workflows/tests.yml`. Each contributor can clone the repository, create their own `.venv`, and run the Quick start commands above. For actual YOLO inference they install `.[detector]` and run `download-model` on their own machine. The roughly 237 MB `models/yolov3.weights` file stays out of GitHub.

## Input and evaluation format

Both prediction and truth JSON are arrays of records like:

```json
[{"label":"person","confidence":0.9,"box":[12,20,80,120]}]
```

`box` means `[left, top, width, height]` in **pixels**, not normalized coordinates. Each dimension must be positive. A truth record can use confidence `1.0`. The offline evaluator greedily matches each truth box at most once within the same label, at an IoU threshold of `0.5` by default. It reports TP, FP, FN, micro precision, recall and F1. It does not report mAP, does not span multiple images, and is not a standardized benchmark. For a useful assessment, label real images yourself and keep evaluation examples separate from tuning examples.

## Layout

| Path | Purpose |
| --- | --- |
| `src/visionforge/cli.py` | CLI and output files |
| `src/visionforge/detector.py` | Optional OpenCV YOLOv3 inference |
| `src/visionforge/render.py` | Pillow annotation |
| `src/visionforge/geometry.py` | Box clipping, IoU and NMS |
| `src/visionforge/evaluation.py` | Offline scoring harness |
| `src/visionforge/schema.py` | Validated detection format |
| `tests/` | Geometry, scoring and CLI tests |
| `examples/` | Synthetic offline smoke test |

## Limitations

- CPU inference with full YOLOv3 may be slow on a laptop; the offline mode runs without OpenCV or weights.
- The downloader checks the expected weights size, but does not provide a pinned cryptographic checksum. For security-sensitive use, verify a trusted model checksum independently.
- For a large collection, write a small loop that invokes the single-image CLI. Batch processing is a genuine future contribution opportunity.

See [CONTRIBUTING.md](CONTRIBUTING.md) for real improvement areas and the pull request workflow.

