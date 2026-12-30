"""Integration checks with short, local episodes and no hand detector."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from castlestube_cleanup import episodes, extract
from castlestube_cleanup.overlays import OverlayMatcher, overlay_spans


def make_episode(path):
    """Two build angles, a smooth shot, static intro, audio and a recurring graphic."""
    rng = np.random.default_rng(42)
    badge = rng.integers(30, 240, (30, 55), dtype=np.uint8)
    frames = []
    for i in range(120):
        background = 20 if i < 20 else 65 if i < 60 else 110 if i < 80 else 155
        frame = np.full((90, 160), background, dtype=np.uint8)
        if i >= 20:
            x = i - 60 if 60 <= i < 80 else (3, 60, 120, 25)[i % 4]
            frame[52:75, x : x + 20] = 235
        if 30 <= i < 40:
            frame[5:35, 100:155] = badge
        frames.append(frame)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-s",
            "160x90",
            "-r",
            "20",
            "-i",
            "pipe:0",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=mono",
            "-shortest",
            "-c:a",
            "aac",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        input=np.array(frames).tobytes(),
        check=True,
    )
    return cv2.imencode(".png", badge)[1].tobytes()


def inspect(path):
    return json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
        )
    )["streams"]


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / "EP01 & castle.mp4"
        self.video = extract.output_video(self.source)
        self.report = self.video.with_suffix(".json")
        self.cache = self.video.with_suffix(".analysis.json")

    def invoke(self, *args, status=0):
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            result = extract.main(list(map(str, args)))
        self.assertEqual(result, status, stdout.getvalue())
        return stdout.getvalue()

    def test_video_xml_and_overlay_reselection(self):
        template = self.root / "badge.png"
        template.write_bytes(make_episode(self.source))
        args = [self.source, "--overlay-template", template, "--overlay-padding", "0"]
        self.invoke(*args, "--analyze-only")
        self.assertFalse(self.video.exists())
        analysis = json.loads(self.report.read_bytes())
        self.assertEqual(analysis["spans"], [[20, 60], [80, 120]])
        self.assertEqual(analysis["overlays"], [[30, 40]])
        with patch("castlestube_cleanup.episodes._measure", side_effect=AssertionError):
            self.invoke(*args, "--export", "both", "--exclude-overlays")
        report = json.loads(self.report.read_bytes())
        self.assertTrue(report["cache_hit"])
        self.assertEqual(report["spans"], [[20, 30], [40, 60], [80, 120]])
        streams = inspect(self.video)
        self.assertEqual([s["codec_type"] for s in streams], ["video"])
        self.assertEqual(int(streams[0]["nb_frames"]), 70)
        self.assertEqual(streams[0]["avg_frame_rate"], "20/1")
        self.assertEqual(len(inspect(self.source)), 2)
        xml = ET.parse(self.video.with_suffix(".xml"))
        self.assertEqual(xml.findtext("sequence/duration"), "70")
        self.assertEqual(
            [int(el.text) for el in xml.findall(".//clipitem/in")], [20, 40, 80]
        )
        self.assertEqual(xml.findtext(".//pathurl"), self.source.as_uri())

    def test_batch_and_targeted_rerun(self):
        media = Path(__file__).parent / "data" / "lego-building.mp4"
        other = self.root / "season" / self.source.name
        other.parent.mkdir()
        for path in (self.source, other):
            shutil.copyfile(media, path)
        text = self.invoke(self.root, "--recursive", "--workers", "2", "--overview")
        self.assertIn("Files 2/2", text)
        older = extract.output_video(other).stat().st_mtime_ns
        self.assertIn("[SKIP]", self.invoke(other))
        self.invoke(other, "--export", "both")
        self.assertTrue(extract.output_video(other).with_suffix(".xml").exists())
        self.assertIn(
            "[CACHE]", self.invoke(self.source, "--overwrite", "--threshold", "0.35")
        )
        self.assertEqual(older, extract.output_video(other).stat().st_mtime_ns)
        self.assertIn("2 skipped", self.invoke(self.root, "--recursive", "--overview"))
        self.assertEqual(len(list(self.root.rglob("*.mov"))), 2)
        self.assertIn(
            "[SCAN]", self.invoke(self.source, "--reanalyze", "--analyze-only")
        )
        self.cache.write_text("{", encoding="utf-8")
        self.assertIn("[SCAN]", self.invoke(self.source, "--analyze-only"))
        self.assertNotEqual(
            extract.output_video(self.source.with_suffix(".mov")), self.video
        )

    def test_subfolders_are_ignored_by_default_even_with_a_saved_list(self):
        nested = self.root / "archive" / "old.mp4"
        nested.parent.mkdir()
        for path in (self.source, nested):
            shutil.copyfile(Path(__file__).parent / "data" / "lego-building.mp4", path)

        plan = self.root / "episodes.txt"
        self.invoke(self.root, "--write-list", plan, "--sort", "timestamp")
        self.assertEqual(
            plan.read_text(encoding="utf-8").splitlines(), [self.source.name]
        )
        self.invoke(self.root, "--analyze-only")
        self.assertTrue(self.report.is_file())
        self.assertFalse((nested.parent / "output").exists())

        saved = self.root / "recursive.txt"
        self.invoke(self.root, "--recursive", "--write-list", saved)
        self.assertEqual(
            saved.read_text(encoding="utf-8").splitlines(),
            [str(nested.relative_to(self.root)), self.source.name],
        )
        self.invoke(self.root, "--episode-list", saved, "--analyze-only")
        second = self.video.parent / "ordered" / f"002_{self.report.name}"
        self.assertTrue(second.is_file())
        self.assertFalse((nested.parent / "output").exists())

    def test_optional_list_orders_irregular_names_and_preserves_numbers(self):
        media = Path(__file__).parent / "data"
        late = self.root / "ALLES_final 4.mp4"
        early = self.root / "Törhaus v2.mov"
        unrelated = self.root / "bonus.mp4"
        vertical = self.root / "EP01.mp4"
        plan = self.root / "folgen.txt"
        for path in (late, early, unrelated):
            shutil.copyfile(media / "lego-building.mp4", path)
        shutil.copyfile(media / "empty-lego-detail.mp4", vertical)
        self.invoke(self.root, "--write-list", plan)
        listing = plan.read_text(encoding="utf-8").splitlines()
        self.assertCountEqual(listing, [late.name, early.name, unrelated.name])
        self.assertFalse(self.video.parent.exists())
        plan.write_text(f"{early.name}\n\n{late.name}\n", encoding="utf-8-sig")
        self.invoke(
            self.root, "--episode-list", plan, "--workers", "2", "--analyze-only"
        )
        numbered = self.video.parent / "ordered"
        first = numbered / f"001_{early.name}_timelapse.json"
        second = numbered / f"002_{late.name}_timelapse.json"
        self.assertTrue(first.exists())
        self.assertTrue(second.exists())
        self.assertEqual(len(list(numbered.glob("*.analysis.json"))), 2)
        first_run = first.read_bytes()
        rerun = self.invoke(late, "--episode-list", plan, "--analyze-only")
        self.assertIn("[CACHE]", rerun)
        self.assertTrue(json.loads(second.read_bytes())["cache_hit"])
        self.assertEqual(first.read_bytes(), first_run)
        self.invoke(unrelated, "--episode-list", plan, status=1)

    def test_write_list_skips_existing_and_only_replaces_after_success(self):
        self.source.touch()
        plan = self.root / "episodes.txt"
        original = b"hand-edited.mov\r\n"
        plan.write_bytes(original)
        args = [self.root, "--write-list", plan, "--sort", "timestamp"]
        with patch.object(extract, "probe_video", side_effect=AssertionError):
            text = self.invoke(*args)
        self.assertIn("[SKIP]", text)
        self.assertIn("--overwrite", text)
        self.assertEqual(plan.read_bytes(), original)

        # A broken video and a locked destination must both leave the list intact.
        self.invoke(*args, "--overwrite", status=1)
        self.assertEqual(plan.read_bytes(), original)
        shutil.copyfile(
            Path(__file__).parent / "data" / "lego-building.mp4", self.source
        )
        with patch("os.replace", side_effect=PermissionError("locked")):
            self.invoke(*args, "--overwrite", status=1)
        self.assertEqual(plan.read_bytes(), original)
        self.assertEqual(set(self.root.iterdir()), {self.source, plan})

        self.invoke(*args, "--overwrite")
        self.assertEqual(
            plan.read_text(encoding="utf-8").splitlines(), [self.source.name]
        )

    def test_write_list_cannot_replace_a_video_or_directory(self):
        shutil.copyfile(
            Path(__file__).parent / "data" / "lego-building.mp4", self.source
        )
        original = self.source.read_bytes()
        for target in (self.source, self.root):
            with self.subTest(target=target):
                self.invoke(self.root, "--write-list", target, "--overwrite", status=1)
                self.assertEqual(self.source.read_bytes(), original)

    def test_invalid_lists_fail_before_processing(self):
        self.source.touch()
        plan = self.root / "list.txt"
        for content in ("", "missing.mov", f"{self.source.name}\n{self.source.name}"):
            plan.write_text(content, encoding="utf-8")
            self.invoke(self.root, "--episode-list", plan, status=1)
            self.assertFalse(self.video.parent.exists())

    def test_no_selection_or_encoder_failure_preserves_outputs(self):
        media = Path(__file__).parent / "data"
        shutil.copyfile(media / "lego-building.mp4", self.source)
        self.video.parent.mkdir()
        self.video.write_bytes(b"old")
        with patch(
            "castlestube_cleanup.episodes.RawEncoder",
            side_effect=RuntimeError("broken"),
        ):
            self.invoke(self.source, "--export", "both", "--overwrite", status=1)
        self.assertEqual(self.video.read_bytes(), b"old")
        self.assertFalse(self.video.with_suffix(".xml").exists())
        self.assertFalse(list(self.video.parent.glob(".castlestube-*")))
        shutil.copyfile(media / "empty-lego-detail.mp4", self.source)
        self.assertIn(
            "[EMPTY]", self.invoke(self.source, "--overwrite", "--include-portrait")
        )
        self.assertEqual(self.video.read_bytes(), b"old")
        report = json.loads(self.report.read_bytes())
        self.assertFalse(report["cache_hit"])
        self.assertEqual(report["exports"], [])

    def test_locked_file_rolls_back_earlier_replacements(self):
        old = self.root / "episode.mov"
        xml = self.root / "episode.xml"
        temp = self.root / "staging"
        temp.mkdir()
        for path in (old, xml):
            path.write_bytes(b"old")
            (temp / path.name).write_bytes(b"new")
        replace = os.replace

        def locked(src, dest):
            if src == xml:
                raise PermissionError("locked")
            replace(src, dest)

        with (
            patch("os.replace", side_effect=locked),
            self.assertRaises(PermissionError),
        ):
            episodes._publish(temp, [old, xml])
        self.assertEqual(old.read_bytes(), b"old")
        self.assertEqual(xml.read_bytes(), b"old")
        self.assertFalse(list(self.root.glob(".castlestube-*")))

    def test_overlay_padding_and_invalid_options(self):
        self.assertEqual(
            overlay_spans([1, 0, 0, 1, 0, 0, 0, 1], 10, 0.8, 0.1), [(0, 5), (6, 8)]
        )
        plain = cv2.imencode(".png", np.zeros((20, 25), dtype=np.uint8))[1].tobytes()
        with self.assertRaisesRegex(ValueError, "contrast"):
            OverlayMatcher(plain, 1)
        for args in (
            ["--exclude-overlays"],
            ["--threshold", "nan"],
            ["--workers", "0"],
            ["--bridge-seconds", "-1"],
        ):
            with (
                self.subTest(args=args),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                extract.arguments(["clip.mp4", *args])
