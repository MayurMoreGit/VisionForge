# Windows quick reference

Run these in PowerShell opened inside the project folder containing `pyproject.toml`:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[detector]"
.\.venv\Scripts\visionforge.exe download-model
.\.venv\Scripts\visionforge.exe annotate input.png --output output\test.png
```

PowerShell activation is optional because every command calls `.venv` directly. The command is **visionforge** (not `visionforce`). If `coco.names` or other model files are missing, run `download-model` from the project folder. If weights already exist, it skips them and fetches the remaining files.

For a fast test without weights:

```powershell
.\.venv\Scripts\visionforge.exe check-image examples\sample.png --detections examples\predictions.json --truth examples\truth.json
```

The output shows `passed: true` for the provided matching example. See [evaluation.md](evaluation.md) for what that result proves.

