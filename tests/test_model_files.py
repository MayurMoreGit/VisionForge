import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from visionforge.model_files import _download_with_fallback


class DownloadTest(unittest.TestCase):
    def test_403_falls_back_to_next_source(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "weights"
            def fake_urlopen(request, timeout):
                if request.full_url.endswith("primary"):
                    raise HTTPError(request.full_url, 403, "Forbidden", None, None)
                return io.BytesIO(b"model")
            with patch("visionforge.model_files.urlopen", side_effect=fake_urlopen):
                used = _download_with_fallback(target, ("https://example.org/primary", "https://example.org/backup"), expected_size=5)
            self.assertTrue(used.endswith("backup"))
            self.assertEqual(target.read_bytes(), b"model")
            self.assertFalse(target.with_name("weights.part").exists())

    def test_rejects_wrong_size_and_cleans_partial(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "weights"
            with patch("visionforge.model_files.urlopen", return_value=io.BytesIO(b"error page")):
                with self.assertRaisesRegex(RuntimeError, "unexpected file size"):
                    _download_with_fallback(target, ("https://example.org/primary",), expected_size=5)
            self.assertFalse(target.exists())
            self.assertFalse(target.with_name("weights.part").exists())


if __name__ == "__main__":
    unittest.main()
