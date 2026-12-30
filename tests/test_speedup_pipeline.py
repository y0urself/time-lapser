"""Check the speedup plan against the actual encoded source frames."""

import contextlib
import io
import json
import tempfile
import threading
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import Mock, patch

from castlestube_cleanup import activity, cli, pipeline, video
from tests.test_rotation import decode, sample


class SpeedupPipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "build.mov"
        self.output = self.source.with_name("result.mov")
        self.flags = [
            str(self.source),
            "--codec",
            "h264",
            "--crf",
            "0",
            "--threads",
            "2",
        ]
        # Encode frame numbers above a static ROI so dedupe and order are testable.
        frame = sample(32, 64)
        encoder = video.RawEncoder(
            self.source, frame.shape, Fraction(24), cli.arguments(self.flags)
        )
        try:
            for index in range(24):
                for bit in range(5):
                    frame[:16, 8 * bit : 8 * (bit + 1)] = (
                        255 if index & (1 << bit) else 0
                    )
                encoder.write(frame)
            encoder.finish()
        finally:
            encoder.close()

    def process(self, *flags, expected="written"):
        args = cli.arguments(
            [*self.flags, "--report", "--roi", "0", "0.5", "1", "0.5", *flags]
        )
        with contextlib.redirect_stdout(io.StringIO()) as log:
            status = pipeline.process_file(
                self.source, self.output, args, threading.Event()
            )
        self.assertEqual(status, expected, log.getvalue())
        name = "result_analysis.json" if args.analyze_only else "result.json"
        return json.loads(self.output.with_name(name).read_text(encoding="utf-8"))

    def indices(self):
        return [
            sum(1 << bit for bit in range(5) if frame[8, 8 * bit + 4].mean() > 128)
            for frame in decode(self.output)
        ]

    def test_factor_applies_after_forward_dedupe_and_matches_analysis(self):
        flags = ["--max-frames", "16", "--speedup", "2", "--speedup-mode", "smart"]
        analysis = self.process(*flags, "--analyze-only", expected="analyzed")
        self.assertFalse(self.output.exists())
        exported = self.process(*flags)
        for report in (analysis, exported):
            self.assertEqual(report["speedup"]["cleanup_frames"], 16)
            self.assertEqual(report["speedup"]["target_frames"], 8)
            self.assertEqual(report["selected_frames"], 8)
            self.assertAlmostEqual(report["selected_seconds"], 8 / 24)
        self.assertEqual(
            Fraction(video.probe_video(self.output, "ffprobe")["avg_frame_rate"]), 24
        )
        indices = self.indices()
        self.assertEqual(len(indices), 8)
        self.assertEqual(indices, sorted(set(indices)))
        self.assertEqual((indices[0], indices[-1]), (0, 15))

    def test_target_duration_cannot_reintroduce_center_cuts(self):
        with patch.object(activity, "create_hand_detector") as create:
            create.return_value.present.side_effect = lambda frame, i, fps: 2 <= i < 22
            report = self.process(
                "--mode",
                "hands-dedupe",
                "--dedupe-order",
                "center",
                "--segment-frames",
                "12",
                "--pre-frames",
                "0",
                "--post-frames",
                "0",
                "--target-duration",
                "0.25",
            )
        self.assertEqual(create.return_value.present.call_count, 24)
        self.assertEqual(report["speedup"]["cleanup_frames"], 12)
        self.assertEqual(report["selected_frames"], 6)
        indices = self.indices()
        self.assertEqual(len(indices), 6)
        self.assertTrue(set(indices) <= set(range(2, 8)) | set(range(16, 22)))

    def test_incomplete_replay_leaves_the_previous_export_intact(self):
        self.output.write_bytes(b"previous")
        # Two complete opens (metadata and selection), then a short export pass.
        opens = 0

        def capture(path, threads):
            nonlocal opens
            opens += 1
            if opens == 3:
                return Mock(**{"grab.return_value": False})
            return video.open_capture(path, threads)

        with (
            patch.object(pipeline, "open_capture", side_effect=capture),
            self.assertRaisesRegex(RuntimeError, "ended early"),
        ):
            self.process("--speedup", "2", "--overwrite")
        self.assertEqual(self.output.read_bytes(), b"previous")
        self.assertFalse(list(self.output.parent.glob(".castlestube-*")))

    def test_empty_hands_and_protected_camera_only_selection(self):
        flags = ["--mode", "hands", "--speedup", "3"]
        with patch.object(activity, "create_hand_detector") as create:
            create.return_value.present.return_value = False
            empty = self.process(*flags, expected="no_selection")
            self.assertEqual(empty["selected_frames"], 0)
            self.assertFalse(self.output.exists())
            # Moving pairs span [9, 14), with two context frames on each side.
            with patch.object(
                activity.CameraMotionDetector,
                "moving",
                side_effect=[10 <= i < 14 for i in range(24)],
            ):
                report = self.process(*flags, "--keep-camera-motion")
        self.assertEqual(report["speedup"]["target_frames"], 3)
        self.assertEqual(report["selected_frames"], 9)
        self.assertEqual(self.indices(), list(range(7, 16)))
