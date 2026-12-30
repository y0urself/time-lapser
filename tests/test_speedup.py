"""Frame budgets, pacing, stable build changes and CLI opt-in."""

import contextlib
import io
import unittest
from pathlib import Path

import numpy as np

from castlestube_cleanup import cli
from castlestube_cleanup.overview import Activity, planned_passes
from castlestube_cleanup.speedup import SpeedupPlanner, _sample


class SpeedupTests(unittest.TestCase):
    def test_exact_budget_with_unequal_weights_and_fixed_frames(self):
        rng = np.random.default_rng(42)
        for size in (0, 1, 2, 7, 48, 101):
            weights = rng.uniform(0.35, 1, size)
            weights[::9] = 8
            locked = rng.random(size) < 0.15
            for target in range(size + 1):
                keep = _sample(weights, locked, target)
                self.assertEqual(keep.sum(), max(target, locked.sum()))
                self.assertTrue(keep[locked].all())

    def build(self, mode="smart", *, change="brick", start=5, camera=()):
        args = cli.arguments(["clip.mov", "--speedup", "3", "--speedup-mode", mode])
        planner = SpeedupPlanner(args, [(start, 15)], camera)
        for i in range(24):
            frame = np.zeros((90, 160, 3), np.uint8)
            if start <= i < 15:
                # A moving hand covers a third of the picture.
                frame[:, 10 * (i - start) : 10 * (i - start) + 50] = 180
            if i >= 15:
                if change == "brick" or (change == "flash" and i == 15):
                    frame[32:38, 40:47] = 230
                elif change == "lighting":
                    frame[:] = 80
            planner.add(i, frame)
        return planner.finish(30)

    def test_placement_and_first_clear_view_outweigh_moving_hand(self):
        smart, report = self.build()
        uniform, _ = self.build("uniform")
        self.assertEqual(len(smart), len(uniform))
        self.assertEqual(report["confirmed_reveals"], 1)
        self.assertTrue({14, 15}.issubset(smart))
        self.assertNotIn(15, uniform)
        self.assertLess(
            sum(5 <= i < 14 for i in smart), sum(5 <= i < 14 for i in uniform)
        )

    def test_no_invented_placement_for_flash_lighting_or_missing_initial_view(self):
        for change in ("flash", "lighting", "none"):
            self.assertEqual(self.build(change=change)[1]["confirmed_reveals"], 0)
        self.assertEqual(self.build(start=0)[1]["confirmed_reveals"], 0)

    def test_long_pan_cannot_consume_the_entire_build_budget(self):
        selected, report = self.build(camera=[(16, 24)])
        self.assertEqual(report["target_frames"], 8)
        self.assertEqual(list(selected), [0, 14, 15, *range(16, 24)])

    def test_duration_uses_source_rate_and_never_stretches_or_duplicates(self):
        for duration, count in (("100", 30), ("0.5", 15), ("0.001", 2)):
            args = cli.arguments(["clip.mov", "--target-duration", duration])
            planner = SpeedupPlanner(args, [], [(21, 22)])
            for index in range(0, 60, 2):
                planner.add(index, np.zeros((12, 12, 3), np.uint8))
            selected, report = planner.finish(30000 / 1001)
            self.assertEqual(len(selected), count)
            self.assertEqual(report["protected_frames"], 2)
            self.assertTrue(np.all(np.diff(selected) > 0))
            self.assertTrue({0, 58}.issubset(selected))

    def test_cli_validation_and_distinct_output_paths(self):
        for flags in (
            ["--speedup", "0.9"],
            ["--speedup", "inf"],
            ["--speedup", "nan"],
            ["--target-duration", "0"],
            ["--target-duration", "nan"],
            ["--target-duration", "inf"],
            ["--speedup-mode", "smart"],
            ["--speedup", "2", "--target-duration", "2"],
        ):
            with (
                self.subTest(flags=flags),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                cli.arguments(["x.mov", *flags])

        def name(*flags):
            args = cli.arguments(["x.mov", *flags])
            root = Path.cwd()
            pairs = cli.output_names([args.input], root, root / "output", args)
            return pairs[0][1].name

        self.assertEqual(name(), "x_clean.mov")
        self.assertEqual(name("--speedup", "2"), "x_clean_smart_2x.mov")
        self.assertEqual(name("--target-duration", "180"), "x_clean_smart_180s.mov")
        self.assertEqual(
            name("--speedup", "1.5", "--speedup-mode", "uniform"),
            "x_clean_uniform_1p5x.mov",
        )

    def test_speedup_passes_and_overview(self):
        flags = ["x.mov", "--speedup", "2"]
        self.assertEqual(planned_passes(cli.arguments(flags)), 2)
        flags += ["--mode", "hands-dedupe", "--dedupe-order", "center"]
        self.assertEqual(planned_passes(cli.arguments(flags)), 4)
        self.assertEqual(Activity("speedup", 50, 100).fraction(4), 0.625)
        self.assertEqual(planned_passes(cli.arguments([*flags, "--analyze-only"])), 3)
