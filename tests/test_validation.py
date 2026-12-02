import tempfile
import unittest
from pathlib import Path

from PIL import Image

from visionforge.validation import validate_annotations


class ValidationTest(unittest.TestCase):
    def test_flags_out_of_bounds_box(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (20, 20)).save(root / "photo.png")
            (root / "truth.json").write_text('[{"label":"cat","confidence":1,"box":[15,15,10,10]}]', encoding="utf-8")
            report = validate_annotations(root / "photo.png", root / "truth.json")
            self.assertFalse(report["valid"])
            self.assertIn("outside", report["errors"][0])

