"""Frame-domain selection independent of the export backend."""

import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from castlestube_cleanup.timelapse import TimelapseAnalyzer, select_timelapses


def measurements(frames):
    detector = TimelapseAnalyzer()
    for frame in frames:
        detector.add(frame)
    return json.loads(json.dumps(detector.finish()))


def moving_block(positions, background=0):
    for x in positions:
        frame = np.full((90, 160, 3), background, dtype=np.uint8)
        frame[10:30, x : x + 20] = 170
        yield frame


class TimelapseTests(unittest.TestCase):
    def test_isolated_changes_and_static_shots(self):
        static = np.zeros((90, 160, 3), dtype=np.uint8)
        self.assertEqual(select_timelapses([], 30), [])
        frames = [static] * 40 + [static + 90] * 40 + [static] * 40
        self.assertEqual(select_timelapses(measurements(frames), 30), [])
        # One brief overlay entering and leaving is not a building sequence.
        frames = moving_block([0] * 15 + [75] * 12 + [0] * 20)
        self.assertEqual(select_timelapses(measurements(frames), 30), [])

    def test_realtime_and_doubled_realtime(self):
        for copies in (1, 2):
            frames = [f for f in moving_block(range(80)) for _ in range(copies)]
            self.assertEqual(select_timelapses(measurements(frames), 30 * copies), [])

    def test_global_pan(self):
        texture = np.random.default_rng(42).integers(
            0, 256, size=(90, 160, 3), dtype=np.uint8
        )
        rows = measurements(np.roll(texture, i * 2, axis=1) for i in range(60))
        self.assertEqual(select_timelapses(rows, 30), [])

    def test_jittery_pan_over_real_lego_detail(self):
        path = Path(__file__).parent / "data" / "empty-lego-detail.mp4"
        cap = cv2.VideoCapture(str(path))
        try:
            ok, frame = cap.read()
            self.assertTrue(ok)
        finally:
            cap.release()
        frame = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        rows = measurements(
            np.roll(frame, 2 * i + 6 * (i % 2), axis=1) for i in range(60)
        )
        self.assertEqual(select_timelapses(rows, 30), [])

    def test_interleaved_building_angles(self):
        # Both angles are shorter than the minimum on their own.
        jump = [0, 112, 52, 5] * 5
        a = list(moving_block(jump))
        b = list(moving_block(jump, background=55))
        rows = measurements(a + b)
        self.assertEqual(len(rows), 40)
        self.assertEqual(rows[20][3], 1)
        self.assertEqual(select_timelapses(rows, 30), [(0, 40)])
        self.assertEqual(select_timelapses(rows, 30, min_seconds=2), [])

    def test_no_bridge_over_rejected_shot(self):
        jump = [0, 112, 52, 5] * 10
        a = list(moving_block(jump))
        between = list(moving_block([0] * 10, background=90))
        rows = measurements(a + between + a)
        self.assertEqual(select_timelapses(rows, 30), [(0, 40), (50, 90)])

    def test_repeated_build_steps_keep_original_frame_indices(self):
        sequence = [0] * 60 + [0, 100, 10, 75] * 15 + [75] * 60
        frames = [f for f in moving_block(sequence) for _ in range(2)]
        ((start, stop),) = select_timelapses(measurements(frames), 60)
        self.assertLessEqual(abs(start - 120), 6)
        self.assertLessEqual(abs(stop - 240), 6)

    def test_bricks_appearing_without_hands(self):
        # Abrupt persistent changes at separate locations, without a moving hand.
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        frames = []
        for i in range(60):
            frame = frame.copy()
            y, x = divmod((i * 17) % 60, 10)
            frame[14 * y : 14 * y + 9, 15 * x : 15 * x + 9] = 185
            frames.append(frame)
        rows = measurements(frames)
        self.assertEqual(select_timelapses(rows, 30), [(0, 60)])
        self.assertEqual(select_timelapses(rows, 30, min_seconds=2.1), [])

    def test_threshold_and_bridge_in_source_frames(self):
        # A local update separated by several held frames; no global camera cuts.
        jumps = [[1000, 1000, 2000, 0]] * 20
        still = [[0, 0, 0, 0]] * 18
        rows = jumps + still + jumps
        split = select_timelapses(rows, 10, bridge_seconds=0)
        self.assertEqual(len(split), 2)
        self.assertEqual(select_timelapses(rows, 10, bridge_seconds=2), [(0, 58)])
        self.assertEqual(select_timelapses(rows, 10, threshold=0.95), [])
