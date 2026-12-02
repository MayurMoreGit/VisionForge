import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from visionforge.cli import main


class CliTest(unittest.TestCase):
    def test_offline_annotation_writes_image_and_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photo = root / "input.png"
            predictions = root / "predictions.json"
            output = root / "out.png"
            Image.new("RGB", (40, 40), "navy").save(photo)
            predictions.write_text('[{"label":"shape","confidence":0.9,"box":[5,5,20,20]}]', encoding="utf-8")
            self.assertEqual(main(["annotate", str(photo), "--detections", str(predictions), "--output", str(output)]), 0)
            with Image.open(output) as result:
                self.assertEqual(result.size, (40, 40))
            self.assertEqual(json.loads(output.with_suffix(".json").read_text())[0]["label"], "shape")


if __name__ == "__main__":
    unittest.main()

