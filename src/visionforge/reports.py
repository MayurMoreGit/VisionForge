"""Export a dataset evaluation report for spreadsheets or scripts."""

import csv
import json
from pathlib import Path


def write_json(report: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def write_csv(report: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["scope", "name", "tp", "fp", "fn", "precision", "recall", "f1", "iou_threshold"])
        writer.writeheader()
        for scope, items in (("micro", {"all": report["micro"]}), ("class", report["per_class"]), ("image", report["per_image"])):
            for name, score in items.items():
                writer.writerow({"scope": scope, "name": name, **score})

