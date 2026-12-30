"""Extraction filters episodes by display orientation, independently of names."""

import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path

from castlestube_cleanup import extract
from tests.test_rotation import make_source, sample


def remux_rotated(source, destination, angle):
    """Set a display matrix without rotating the encoded pixels."""
    command = ["ffmpeg", "-v", "error", "-y"]
    copy = ["-i", str(source), "-c", "copy"]
    result = subprocess.run(
        [*command, "-display_rotation", str(angle), *copy, str(destination)],
        capture_output=True,
    )
    if result.returncode:
        # Older FFmpeg versions write display matrices via stream metadata.
        subprocess.run(
            [
                *command,
                *copy,
                "-metadata:s:v:0",
                f"rotate={angle}",
                str(destination),
            ],
            check=True,
        )


class ExtractOrientationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def analyze(self, source, *args):
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            result = extract.main([str(source), "--analyze-only", *args])
        self.assertEqual(result, 0, stdout.getvalue())
        return stdout.getvalue()

    def assert_skipped(self, source):
        output = extract.output_video(source)
        for suffix in (".mov", ".xml", ".json", ".analysis.json"):
            self.assertFalse(output.with_suffix(suffix).exists(), source.name)

    def test_single_portrait_requires_opt_in(self):
        source = self.root / "Türme & Wälder – Folge 3.mp4"
        make_source(source, sample(64, 32))
        text = self.analyze(source)
        self.assertRegex(text, r"(?i)\[SKIP\].*portrait")
        self.assert_skipped(source)
        self.analyze(source, "--include-portrait")
        self.assertTrue(extract.output_video(source).with_suffix(".json").is_file())

    def test_batch_uses_display_dimensions_for_rotated_clips(self):
        wide = self.root / "My short – Frühling.mov"
        tall = self.root / "The full build.mov"
        square = self.root / "Burg 1x1.mp4"
        make_source(wide, sample(32, 64))
        make_source(tall, sample(64, 32))
        make_source(square, sample(48, 48))
        nested = self.root / "Über der Brücke"
        nested.mkdir()
        clockwise = nested / "A.mov"
        counterclockwise = nested / "B.mov"
        rotated_wide = nested / "C.mov"
        remux_rotated(wide, clockwise, -90)
        remux_rotated(wide, counterclockwise, 90)
        remux_rotated(tall, rotated_wide, 90)

        self.analyze(self.root, "--recursive", "--workers", "2")
        for source in (tall, clockwise, counterclockwise):
            with self.subTest(skipped=source.name):
                self.assert_skipped(source)
        for source in (wide, square, rotated_wide):
            with self.subTest(included=source.name):
                report = extract.output_video(source).with_suffix(".json")
                self.assertTrue(report.is_file())
