import csv
import tempfile
import unittest
from pathlib import Path

from visionforge.dataset import evaluate_dataset
from visionforge.reports import write_csv, write_json
from visionforge.schema import Detection


class ReportTest(unittest.TestCase):
    def test_csv_has_micro_class_and_image_rows(self):
        item = Detection("cat", 1.0, (0, 0, 5, 5))
        report = evaluate_dataset({"one.png": [item]}, {"one.png": [item]})
        with tempfile.TemporaryDirectory() as folder:
            csv_path, json_path = Path(folder) / "report.csv", Path(folder) / "report.json"
            write_csv(report, csv_path)
            write_json(report, json_path)
            with csv_path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["scope"] for row in rows], ["micro", "class", "image"])
            self.assertEqual(rows[0]["tp"], "1")
            self.assertIn('"one.png"', json_path.read_text())

