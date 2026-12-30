"""Optional live overview for a batch of video files."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import NamedTuple

from rich.console import Console, Group
from rich.filesize import decimal
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

from .runtime import log


class Activity(NamedTuple):
    stage: str
    seen: int
    expected: int

    def pass_number(self, passes: int) -> int:
        # Optional center planning can stop early or be skipped altogether.
        if self.stage in ("export", "analyze"):
            return passes
        if self.stage == "speedup":
            return passes - 1
        if self.stage == "center-dedupe":
            return 2
        return 1

    def fraction(self, passes: int) -> float:
        part = min(1, self.seen / self.expected) if self.expected > 0 else 0
        return (self.pass_number(passes) - 1 + part) / passes


def planned_passes(args):
    activity = args.mode != "dedupe" or args.keep_camera_motion
    center = args.mode == "hands-dedupe" and args.dedupe_order == "center"
    if args.speedup_mode:
        return int(activity) + int(center) + 1 + int(not args.analyze_only)
    final = not (args.analyze_only and (args.mode == "hands" or center))
    return int(activity) + int(center) + int(final)


class Overview:
    def __init__(self, files, root, args, *, console=None):
        self.console = console or Console(highlight=False, markup=False)
        self.interactive = (
            self.console.is_terminal and not self.console.is_dumb_terminal
        )
        self.root = root
        self.passes = planned_passes(args)
        self.total = len(files)
        self.sizes = {}
        for source in files:
            try:
                self.sizes[source] = source.stat().st_size
            except OSError:
                # The worker will report the per-file error. Keep the queue usable.
                pass
        self.total_size = (
            sum(self.sizes.values()) if len(self.sizes) == self.total else 0
        )
        self.finished_size = 0
        self.finished = self.skipped = self.failed = 0
        self.cancelled = False
        self.active: dict[Path, Activity] = {}
        self.lock = threading.Lock()
        self.started = time.monotonic()

    @contextmanager
    def display(self):
        if self.interactive:
            with Live(
                console=self.console, get_renderable=self.render, refresh_per_second=3
            ):
                yield
        else:
            yield

    def cancel(self):
        with self.lock:
            self.active.clear()
            self.cancelled = True

    def track(self, source: Path, expected: int):
        """Return the normal pipeline callback, throttled before taking the lock."""
        last_update = 0.0
        last_stage = ""
        with self.lock:
            self.active[source] = Activity("starting", 0, expected)

        def update(stage, seen, selected):
            nonlocal last_update, last_stage
            now = time.monotonic()
            if stage != last_stage or now - last_update >= 0.2 or seen == expected:
                last_update, last_stage = now, stage
                with self.lock:
                    self.active[source] = Activity(stage, seen, expected)

        return update

    def finish(self, source: Path, status: str):
        with self.lock:
            self.active.pop(source, None)
            self.finished += 1
            self.skipped += status == "skipped"
            self.failed += status == "failed"
            self.finished_size += self.sizes.get(source, 0)
        if not self.interactive:
            log(
                f"[BATCH] Files {self.finished}/{self.total} | Input {self.size_label(self.finished_size)}"
                f" | {self.skipped} skipped | {self.failed} failed"
            )

    def size_label(self, size):
        if not self.total_size:
            return "n/a"
        # Reserve 100% for workers that have returned, including encoder flush.
        percent = (
            min(99.9, 100 * size / self.total_size)
            if self.finished < self.total
            else 100
        )
        return f"{decimal(int(size))} / {decimal(self.total_size)}  {percent:.1f}%"

    def render(self):
        with self.lock:
            active = self.active.copy()
            cancelled = self.cancelled
            finished, skipped, failed = self.finished, self.skipped, self.failed
            size = self.finished_size
            if self.total_size:
                size += sum(
                    self.sizes[path] * state.fraction(self.passes)
                    for path, state in active.items()
                )
            size_label = self.size_label(size)

        width = self.console.width
        compact = width < 60
        bars = Table.grid(expand=True, padding=(0, 1))
        bars.add_column(style="bold")
        if not compact:
            bars.add_column(ratio=1)
        bars.add_column(justify="right")

        def bar(label, value, total, detail, color):
            row = [Text(label, style=color)]
            if not compact:
                row.append(
                    ProgressBar(
                        total=total or 1,
                        completed=value,
                        complete_style=color,
                        finished_style=color,
                    )
                )
            bars.add_row(*row, Text(detail))

        bar(
            "Files",
            finished,
            self.total,
            f"{finished} / {self.total}  {finished / self.total:6.1%}",
            "bright_cyan",
        )
        bar(
            "Input ~",
            size if self.total_size else 0,
            self.total_size,
            size_label,
            "bright_magenta",
        )

        counts = Text.assemble(
            (f"{finished - skipped - failed} OK", "bold green"),
            (f"   {skipped} skipped", "yellow"),
            (f"   {failed} failed", "bold red" if failed else "dim"),
            (f"   {self.total - finished} unfinished", "yellow")
            if cancelled
            else f"   {len(active)} active   {self.total - finished - len(active)} queued",
        )
        rows = [bars, counts]
        if active:
            workers = Table.grid(expand=True, padding=(0, 1))
            workers.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
            workers.add_column(style="cyan")
            workers.add_column(justify="right")
            for path, state in active.items():
                frames = f"{state.seen:,} frames"
                if state.expected > 0:
                    percent = f"{min(1, state.seen / state.expected):.0%}"
                    frames = (
                        percent
                        if width < 56
                        else f"{state.seen:,} / {state.expected:,} frames  {percent:>4}"
                    )
                stage = state.stage
                if width >= 76 and self.passes > 1:
                    stage = f"{state.pass_number(self.passes)}/{self.passes}  {stage}"
                name = str(path.relative_to(self.root)) if width >= 76 else path.name
                workers.add_row(
                    Text(name),
                    stage,
                    frames,
                )
            rows.extend([Text(""), workers])
        elapsed = timedelta(seconds=int(time.monotonic() - self.started))
        return Panel(
            Group(*rows),
            title="CastleStube  /  Cancelled"
            if cancelled
            else "CastleStube  /  Batch progress",
            subtitle=f"Elapsed {elapsed}",
            border_style="yellow" if cancelled else "blue",
        )
