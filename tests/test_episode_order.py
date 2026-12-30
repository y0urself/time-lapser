"""Chronological episode lists are opt-in and keep editable paths."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from castlestube_cleanup import extract


class EpisodeOrderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def listing(self, filename, *options):
        plan = self.root / filename
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            result = extract.main([str(self.root), "--write-list", str(plan), *options])
        self.assertEqual(result, 0, stdout.getvalue())
        return plan.read_text(encoding="utf-8").splitlines()

    def test_creation_time_beats_filename_and_mtime_and_skips_portrait(self):
        media = Path(__file__).parent / "data"
        late = self.root / "A.mp4"
        early = self.root / "Z final.mov"
        shutil.copyfile(media / "empty-lego-detail.mp4", self.root / "short.mp4")
        shutil.copyfile(media / "lego-building.mp4", late)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(late),
                "-c",
                "copy",
                "-metadata",
                "creation_time=2023-12-01T12:00:00Z",
                str(early),
            ],
            check=True,
        )
        os.utime(late, (1704067200, 1704067200))  # 2024-01-01 UTC
        os.utime(early, (1735689600, 1735689600))  # 2025-01-01 UTC
        self.assertEqual(self.listing("names.txt"), [late.name, early.name])
        self.assertEqual(
            self.listing("dates.txt", "--sort", "timestamp"), [early.name, late.name]
        )

    def test_timestamp_priority_offsets_and_ties(self):
        # Seconds after 2024-01-01 00:00 UTC for each file's modification time.
        entries = {
            "a.mov": ("invalid", "2024-01-01T00:00:15Z", 50),
            "b.mov": ("1970-01-01T00:00:00Z", None, 20),
            "c.mov": ("1904-01-01T00:00:00Z", None, 20),
            "d.mov": (None, None, 10),
            "e.mov": ("2024-01-01T01:00:05+01:00", "2024-01-02T00:00:00Z", 40),
        }
        for name, (_, _, seconds) in entries.items():
            source = self.root / name
            source.touch()
            stamp = 1704067200 + seconds
            os.utime(source, (stamp, stamp))

        def probe(command, **kwargs):
            container, video, _ = entries[Path(command[-1]).name]
            stream = {"width": 1920, "height": 1080}
            if video:
                stream["tags"] = {"creation_time": video}
            data = {"streams": [stream]}
            if container:
                data["format"] = {"tags": {"creation_time": container}}
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(data))

        with patch("castlestube_cleanup.video.subprocess.run", side_effect=probe):
            self.assertEqual(
                self.listing("dates.txt", "--sort", "timestamp"),
                ["e.mov", "d.mov", "a.mov", "b.mov", "c.mov"],
            )

    def test_sort_requires_write_list(self):
        for args in ([], ["--episode-list", "saved.txt"]):
            with (
                self.subTest(args=args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                extract.arguments(["episodes", "--sort", "timestamp", *args])
