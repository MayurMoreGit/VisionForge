# Contributing

Thanks for helping with VisionForge. Please open an issue describing the user problem, a reproducible example, and a proposed approach before large changes. Small fixes can go straight to a pull request.

## Local checks

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m visionforge annotate examples/sample.png --detections examples/predictions.json --output output/demo.png
python -m visionforge eval --predictions examples/predictions.json --truth examples/truth.json
```

For YOLO changes also install `pip install -e '.[detector]'` and test with your own model files. Automated CI runs only the offline checks because GitHub Actions should not download large weights.

## Useful, honest issue ideas

- Add batch processing with per-image error reporting and tests for corrupt files.
- Add class-wise precision and recall and multi-image evaluation without calling the result mAP.
- Add a smaller optional model backend for practical CPU inference, with a documented license and measured performance.
- Improve detection boxes and label placement at the edges of small images.
- Add pinned, verified checksums for each upstream model artifact after confirming their provenance.

Please file issues only for real problems or useful improvements you can explain. Mark a task solved only after the implementation and its tests exist. Contributions should be authored by the actual contributor; a pull request should describe what changed, how it was tested, and any limitations. No fabricated bug reports or artificial contribution history.

