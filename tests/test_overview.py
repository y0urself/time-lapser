"""Batch progress accounting, terminal rendering and redirected output."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from rich.console import Console

from castlestube_cleanup import cli
from castlestube_cleanup.overview import Activity, Overview, planned_passes


class OverviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.small = self.root / "one" / "clip.mov"
        self.large = self.root / "two" / "clip.mov"
        for path, size in [(self.small, 100), (self.large, 900)]:
            path.parent.mkdir()
            path.write_bytes(bytes(size))

    def overview(self, *flags, width=100):
        console = Console(file=io.StringIO(), color_system=None, width=width)
        overview = Overview(
            [self.small, self.large],
            self.root,
            cli.arguments([str(self.root), *flags]),
            console=console,
        )
        overview.interactive = True
        return overview

    def render(self, overview):
        with overview.console.capture() as capture:
            overview.console.print(overview.render())
        return capture.get()

    def test_completed_files_and_partial_bytes_are_independent(self):
        overview = self.overview()
        overview.finish(self.small, "written")
        update = overview.track(self.large, 200)
        update("export", 100, 12)
        screen = self.render(overview)
        self.assertIn("1 / 2", screen)
        self.assertIn("55.0%", screen)
        self.assertIn("1 OK", screen)
        self.assertIn("100 / 200 frames", screen)
        update("export", 200, 30)
        self.assertIn("99.9%", self.render(overview))
        overview.finish(self.large, "unchanged")
        screen = self.render(overview)
        self.assertIn("2 / 2", screen)
        self.assertIn("100.0%", screen)
        self.assertIn("0 active", screen)

    def test_workers_with_duplicate_names_and_out_of_order_results(self):
        overview = self.overview("--workers", "2")
        overview.track(self.small, 10)("export", 5, 1)
        overview.track(self.large, 10)("export", 2, 1)
        screen = self.render(overview)
        self.assertIn("2 active", screen)
        self.assertIn("23.0%", screen)
        for directory in ("one", "two"):
            self.assertIn(str(Path(directory) / "clip.mov"), screen)
        overview.finish(self.large, "failed")
        self.assertIn("95.0%", self.render(overview))
        overview.finish(self.small, "skipped")
        screen = self.render(overview)
        self.assertIn("0 OK", screen)
        self.assertIn("1 skipped", screen)
        self.assertIn("1 failed", screen)

    def test_center_passes_never_count_input_twice(self):
        overview = self.overview("--mode", "hands-dedupe", "--dedupe-order", "center")
        update = overview.track(self.large, 30)
        for stage, percent in [
            ("hands+camera", "15.0%"),
            ("center-dedupe", "45.0%"),
            ("export", "75.0%"),
        ]:
            update(stage, 15, 4)
            self.assertIn(percent, self.render(overview))
        self.assertIn("3/3", self.render(overview))
        self.assertEqual(Activity("export", 40, 30).fraction(3), 1)

    def test_passes_follow_pipeline_shortcuts(self):
        scenarios = [
            ([], 1),
            (["--keep-camera-motion"], 2),
            (["--mode", "hands"], 2),
            (["--mode", "hands", "--analyze-only"], 1),
            (["--mode", "hands-dedupe", "--analyze-only"], 2),
            (
                [
                    "--mode",
                    "hands-dedupe",
                    "--dedupe-order",
                    "center",
                    "--analyze-only",
                ],
                2,
            ),
        ]
        for flags, count in scenarios:
            with self.subTest(flags=flags):
                self.assertEqual(
                    planned_passes(cli.arguments(["clip.mov", *flags])), count
                )

    def test_unknown_sizes_and_counts_are_safe_in_a_narrow_terminal(self):
        self.large.unlink()
        view = self.overview(width=46)
        view.track(self.small, 0)("export", 7, 2)
        screen = self.render(view)
        self.assertIn("n/a", screen)
        self.assertIn("7 frames", screen)
        view.cancel()
        screen = self.render(view)
        self.assertIn("Cancelled", screen)
        self.assertIn("2 unfinished", screen)
        self.assertNotIn("100.0%", screen)

    def test_redirected_batch_keeps_errors_and_has_no_control_sequences(self):
        def work(source, *args, **kwargs):
            if source == self.large:
                raise RuntimeError("bad input")
            return "skipped"

        with (
            patch("shutil.which", return_value="ffmpeg"),
            patch.object(cli, "process_file", side_effect=work),
            redirect_stdout(io.StringIO()) as output,
        ):
            status = cli.main([str(self.root), "--overview", "--workers", "2"])
        self.assertEqual(status, 1)
        text = output.getvalue()
        self.assertIn("[BATCH] Files 2/2", text)
        self.assertIn("1 skipped | 1 failed", text)
        self.assertIn("bad input", text)
        self.assertNotIn("\x1b", text)

    def test_plain_output_stays_the_default(self):
        with (
            patch("shutil.which", return_value="ffmpeg"),
            patch.object(cli, "process_file", return_value="analyzed"),
            redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(cli.main([str(self.root)]), 0)
        self.assertNotIn("[BATCH]", output.getvalue())
        self.assertIn("Finished: 2 file(s)", output.getvalue())
