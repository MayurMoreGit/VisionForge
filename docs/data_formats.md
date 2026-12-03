# Data formats

All labels are UTF-8 JSON. Prediction and truth boxes use image pixels (`x`, `y`, `width`, `height`), counted from the upper left. Width and height are strictly positive; labels must be nonempty. Confidence is a number from 0 to 1. Truth can use `1.0`.

## One image

```json
[{"label":"person","confidence":0.9,"box":[12,20,80,120]}]
```

Use `visionforge validate photo.png --detections truth.json` to check whether boxes are inside the image. `annotate` writes this format to an output sidecar with the same stem as the annotated PNG/JPEG.

## Batch offline detections

For `examples/sample.png`, put predictions at `examples/batch_detections/sample.json`; for `sample2.png`, use `sample2.json`. The batch processor scans only files directly inside the input directory and fails early if two image files have the same stem (for example, `photo.png` and `photo.jpg`). Its manifest records both successful and failed images.

## Multi-image evaluation

```json
{"photo_a.png":[{"label":"person","confidence":1,"box":[12,20,80,120]}],"photo_b.png":[]}
```

Prediction and truth files must contain exactly the same image keys. Different keys are rejected to prevent accidentally scoring the wrong image. `eval-dataset` outputs micro, per-class, and per-image values; optional JSON and CSV exports can be loaded into other tools.

