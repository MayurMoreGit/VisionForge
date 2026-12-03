import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from visionforge.cli import main


class CheckImageTest(unittest.TestCase):
    def test_expected_label_pass_and_fail_exit_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (30, 30)).save(root / "photo.png")
            (root / "pred.json").write_text(json.dumps([{"label": "dog", "confidence": .9, "box": [2, 2, 10, 10]}]), encoding="utf-8")
            base = ["check-image", str(root / "photo.png"), "--detections", str(root / "pred.json"), "--output", str(root / "out.png")]
            self.assertEqual(main(base + ["--expect-label", "dog"]), 0)
            self.assertEqual(main(base + ["--expect-label", "cat"]), 1)

    def test_truth_box_score_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (30, 30)).save(root / "photo.png")
            row = json.dumps([{"label": "dog", "confidence": .9, "box": [2, 2, 10, 10]}])
            (root / "pred.json").write_text(row, encoding="utf-8")
            (root / "truth.json").write_text(row, encoding="utf-8")
            args = ["check-image", str(root / "photo.png"), "--detections", str(root / "pred.json"),
                    "--truth", str(root / "truth.json"), "--output", str(root / "out.png")]
            self.assertEqual(main(args), 0)
            (root / "truth.json").write_text('[]', encoding="utf-8")
            self.assertEqual(main(args), 1)

