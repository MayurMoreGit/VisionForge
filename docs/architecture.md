# Code architecture

The CLI in `cli.py` parses arguments, prints reports and selects a processing mode. `processing.py` runs one image and writes the annotated picture plus a JSON sidecar. `batch.py` finds images, reuses one loaded detector, and records image-level errors. Both paths call the same image processing function.

`detector.py` imports OpenCV only when inference is requested; tests and offline use need only Pillow and NumPy. `model_files.py` downloads the YOLO config, weights, and class names explicitly. These binary weights stay on the user's computer.

`schema.py` validates detection records. `geometry.py` implements IoU and class-aware nonmaximum suppression. `evaluation.py` scores one labeled image. `dataset.py` aggregates independent image scores; `reports.py` writes JSON/CSV; `validation.py` checks coordinates against an image.

To add a model backend, implement `detect(image, confidence, nms, size) -> list[Detection]` and inject it into `process_image` / `process_batch`. Preserve the xywh pixel coordinate contract and add a focused test with a fake detector before integrating a large model download.

