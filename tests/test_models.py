"""Offline checks for explicit downloads, model discovery and file safety."""

import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from castlestube_cleanup import cli, models


class ModelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.directory = self.root / "models"
        self.data = b"test weights"
        self.digest = hashlib.sha256(self.data).hexdigest()
        fake_models = {
            key: replace(model, sha256=self.digest, size=len(self.data))
            for key, model in models.MODELS.items()
        }
        catalog = patch.dict(models.MODELS, fake_models)
        catalog.start()
        self.addCleanup(catalog.stop)
        network = patch.object(models, "urlopen")
        self.request = network.start()
        self.addCleanup(network.stop)

    def invoke(self, backend="yolo"):
        self.output = io.StringIO()
        with redirect_stdout(self.output), redirect_stderr(self.output):
            return cli.main(["download-model", backend], model_directory=self.root)

    def test_download_and_offline_reuse_without_video_tools(self):
        for backend, model in models.MODELS.items():
            with (
                self.subTest(backend=backend),
                patch("shutil.which", return_value=None),
            ):
                self.request.reset_mock()
                self.request.return_value = io.BytesIO(self.data)
                self.assertEqual(self.invoke(backend), 0)
                path = self.directory / model.filename
                self.assertEqual(path.read_bytes(), self.data)
                self.assertIn(self.digest, self.output.getvalue())
                self.assertEqual(self.invoke(backend), 0)
                self.request.assert_called_once_with(model.url, timeout=60)
                with patch.object(Path, "cwd", return_value=self.root):
                    args = cli.arguments(
                        ["clip.mov", "--mode", "hands", "--hand-detector", backend]
                    )
                self.assertEqual(args.hand_model, path)

    def test_bad_existing_model_is_preserved_and_never_automatically_loaded(self):
        self.directory.mkdir()
        path = self.directory / "YOLOv10x_hands.pt"
        path.write_bytes(b"custom")
        self.assertEqual(self.invoke(), 1)
        self.assertIn("SHA-256 mismatch", self.output.getvalue())
        self.assertEqual(path.read_bytes(), b"custom")
        flags = ["clip.mov", "--mode", "hands", "--hand-detector", "yolo"]
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.arguments(flags, model_directory=self.root)
        explicit = self.root / "other.pt"
        args = cli.arguments(
            [*flags, "--hand-model", str(explicit)], model_directory=self.root
        )
        self.assertEqual(args.hand_model, explicit)
        self.request.assert_not_called()

    def test_corrupt_truncated_and_oversized_downloads_leave_no_files(self):
        for data in (b"x" * len(self.data), self.data[:-1], self.data + b"x"):
            with self.subTest(data=data):
                self.request.return_value = io.BytesIO(data)
                self.assertEqual(self.invoke(), 1)
                self.assertEqual(list(self.directory.iterdir()), [])

    def test_network_errors_and_interrupts_clean_up(self):
        self.request.side_effect = URLError("offline")
        self.assertEqual(self.invoke(), 1)
        self.assertIn("offline", self.output.getvalue())
        self.request.side_effect = None
        for error, status in [(IncompleteRead(b""), 1), (KeyboardInterrupt(), 130)]:
            with self.subTest(error=error):
                response = self.request.return_value.__enter__.return_value
                response.read.side_effect = [self.data[:2], error]
                self.assertEqual(self.invoke(), status)
                self.assertEqual(list(self.directory.iterdir()), [])

    def test_concurrent_file_is_not_replaced(self):
        path = self.directory / "YOLOv10x_hands.pt"

        def create_local_copy(*args, **kwargs):
            path.write_bytes(b"other")
            return io.BytesIO(self.data)

        self.request.side_effect = create_local_copy
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(path.read_bytes(), b"other")
        self.assertEqual(list(self.directory.iterdir()), [path])

    def test_unknown_backend_rejected_before_io(self):
        with self.assertRaises(SystemExit) as error:
            self.invoke("../untrusted")
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.directory.exists())
        self.request.assert_not_called()

    def test_processing_with_missing_model_only_suggests_download(self):
        clip = self.root / "clip.mov"
        clip.touch()
        with (
            patch("shutil.which", return_value="ffmpeg"),
            redirect_stdout(io.StringIO()) as output,
        ):
            result = cli.main([str(clip), "--mode", "hands"], model_directory=self.root)
        self.assertEqual(result, 1)
        self.assertIn("download-model mediapipe", output.getvalue())
        self.request.assert_not_called()
