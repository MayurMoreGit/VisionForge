# What the pass/fail result means

`check-image` can work in two modes:

1. `--expect-label person --expect-label dog`: `passed: true` if detections include both label names. This checks label **presence only**; a false positive could still pass. No annotation boxes are needed.
2. `--truth labels.json`: compare predictions against manually labeled boxes. The default required F1 is `0.8`, and default matching IoU is `0.5`. A detected box matches at most one truth box of the same class. `passed: true` when F1 meets the threshold. When both lists are empty, this pass/fail check treats it as a pass (no objects expected or found).

For either mode, `--detections predictions.json` uses saved predictions without loading YOLO. Omit it to run the model. `passed: false` yields exit code 1, so scripts and CI can fail on regression. The annotation PNG and prediction JSON still get written for inspection.

For many images, `eval-dataset` reports TP, FP, FN, precision, recall, and F1 for each class, each image and the micro total. These scores depend on the quality of human-provided ground truth. The bundled examples are synthetic and only validate the pipeline. Use real labeled images that were not used to tune thresholds for an honest assessment. These scores are **not** mAP and must not be reported as COCO benchmark results.

