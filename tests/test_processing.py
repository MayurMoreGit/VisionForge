import tempfile
import unittest
from pathlib import Path

from PIL import Image

from visionforge.processing import process_image
from visionforge.schema import Detection


class FakeDetector:
    def detect(self, image, confidence=.5, nms=.4, size=416):
        return [Detection("person", .9, (2, 3, 9, 9))]


class ProcessingTest(unittest.TestCase):
    def test_detector_used_and_sidecar_created(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            Image.new("RGB", (20, 20)).save(path / "input.png")
            detections = process_image(path / "input.png", path / "result.png", detector=FakeDetector())
            self.assertEqual(detections[0].label, "person")
            self.assertIn('"person"', (path / "result.json").read_text())

    def test_rejects_overwriting_input(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.png"
            Image.new("RGB", (20, 20)).save(path)
            with self.assertRaisesRegex(ValueError, "differ"):
                process_image(path, path, detector=FakeDetector())

