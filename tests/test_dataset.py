import json
import tempfile
import unittest
from pathlib import Path

from visionforge.dataset import evaluate_dataset, load_dataset
from visionforge.schema import Detection


class DatasetTest(unittest.TestCase):
    def test_matches_per_image_and_aggregates_classes(self):
        cat = Detection("cat", .9, (0, 0, 10, 10))
        dog = Detection("dog", .8, (10, 10, 10, 10))
        report = evaluate_dataset({"one.png": [cat], "two.png": [cat]},
                                  {"one.png": [cat], "two.png": [dog]})
        self.assertEqual(report["micro"]["tp"], 1)
        self.assertEqual(report["micro"]["fp"], 1)
        self.assertEqual(report["micro"]["fn"], 1)
        self.assertEqual(report["per_class"]["dog"]["fn"], 1)

    def test_image_ids_must_match(self):
        with self.assertRaisesRegex(ValueError, "image IDs differ"):
            evaluate_dataset({"a.png": []}, {"b.png": []})

    def test_load_rejects_wrong_shape(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.json"
            path.write_text(json.dumps([{"label": "cat"}]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nonempty object"):
                load_dataset(path)

