import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from visionforge.batch import discover_images, process_batch


class BatchTest(unittest.TestCase):
    def test_continues_after_corrupt_image_and_records_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, detections, output = root / "input", root / "detections", root / "output"
            source.mkdir()
            detections.mkdir()
            Image.new("RGB", (20, 20)).save(source / "good.png")
            (source / "bad.png").write_bytes(b"not an image")
            (detections / "good.json").write_text('[]', encoding="utf-8")
            (detections / "bad.json").write_text('[]', encoding="utf-8")
            report = process_batch(source, output, detections_dir=detections)
            self.assertEqual((report["processed"], report["succeeded"], report["failed"]), (2, 1, 1))
            self.assertTrue((output / "good.png").exists())
            self.assertEqual(json.loads((output / "manifest.json").read_text())["failed"], 1)

    def test_duplicate_output_stems_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (10, 10)).save(root / "same.png")
            Image.new("RGB", (10, 10)).save(root / "same.jpg")
            with self.assertRaisesRegex(ValueError, "duplicate stems"):
                discover_images(root)

