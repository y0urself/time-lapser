"""CLI for isolating the time-lapses inside finished episodes."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2

from .cli import discover_files, run_batch
from .episodes import extract_episode
from .runtime import log
from .version import __version__
from .video import display_size, probe_video

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".m4v"}


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract time-lapses from finished episodes. Each input has its own output/ files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "input", type=Path, help="One episode or a folder of episodes (top level only)"
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Include episodes in subfolders when creating a list or processing a folder",
    )
    listing = parser.add_mutually_exclusive_group()
    listing.add_argument(
        "--write-list",
        type=Path,
        metavar="FILE",
        help="Create a UTF-8 episode list and exit. Skip existing lists unless --overwrite is set",
    )
    listing.add_argument(
        "--episode-list",
        type=Path,
        metavar="FILE",
        help="Process only listed files and prefix outputs with their position in this list",
    )
    parser.add_argument(
        "--sort",
        choices=["name", "timestamp"],
        default=argparse.SUPPRESS,
        help="Order --write-list by path (default) or by creation time (oldest first), falling back to file modification time",
    )
    parser.add_argument(
        "--include-portrait",
        action="store_true",
        help="Also process videos displayed taller than wide (portrait Shorts are skipped by default)",
    )
    parser.add_argument(
        "--export",
        choices=["video", "resolve-xml", "both"],
        default="video",
        help="Write silent MOV, editable FCP 7 XML or both per episode",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Higher values select time-lapses more conservatively",
    )
    parser.add_argument(
        "--min-seconds", type=float, default=1.0, help="Minimum detected segment length"
    )
    parser.add_argument(
        "--bridge-seconds",
        type=float,
        default=0.5,
        help="Bridge short pauses in building",
    )
    parser.add_argument(
        "--overlay-template",
        type=Path,
        help="Native-size image crop of a recurring overlay detail",
    )
    parser.add_argument(
        "--exclude-overlays",
        action="store_true",
        help="Cut the time ranges matching --overlay-template",
    )
    parser.add_argument(
        "--overlay-threshold",
        type=float,
        default=0.82,
        help="Minimum template correlation",
    )
    parser.add_argument(
        "--overlay-padding",
        type=float,
        default=0.15,
        help="Seconds to trim on each side of an overlay",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Write only analysis cache and selection report",
    )
    parser.add_argument(
        "--reanalyze",
        action="store_true",
        help="Ignore cached measurements (does not imply --overwrite)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing exports or the --write-list file after success",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Episodes to process in parallel"
    )
    parser.add_argument(
        "--threads", type=int, default=4, help="Decoder/encoder threads per worker"
    )
    parser.add_argument(
        "--overview", action="store_true", help="Show live batch progress"
    )
    parser.add_argument(
        "--codec",
        choices=["h264", "h264_nvenc", "prores"],
        default="h264",
        help="MOV encoder",
    )
    parser.add_argument(
        "--crf",
        type=int,
        choices=range(52),
        metavar="0..51",
        default=18,
        help="H.264 CRF or NVENC CQ",
    )
    parser.add_argument(
        "--prores-profile", type=int, choices=range(4), default=3, help="ProRes profile"
    )
    parser.set_defaults(ffmpeg="ffmpeg", ffprobe="ffprobe", rotate_portrait="off")
    args = parser.parse_args(argv)
    if hasattr(args, "sort") and not args.write_list:
        parser.error("--sort requires --write-list.")
    if args.workers < 1 or args.threads < 1:
        parser.error("--workers and --threads must be positive.")
    if not (0 < args.threshold <= 1 and 0 < args.overlay_threshold <= 1):
        parser.error("Thresholds must be in (0, 1].")
    for value in (args.min_seconds, args.bridge_seconds, args.overlay_padding):
        if not math.isfinite(value) or value < 0:
            parser.error("Durations must be finite and nonnegative.")
    if args.exclude_overlays and not args.overlay_template:
        parser.error(
            "--exclude-overlays requires --overlay-template with a recurring graphic crop."
        )
    args.input = args.input.expanduser().resolve()
    return args


def output_video(source):
    # Independent of the batch root and other episodes (including same-stem .mov/.mp4).
    return source.parent / "output" / f"{source.name}_timelapse.mov"


def _episode_timestamp(source, metadata):
    """Prefer the exported file's clock over a potentially inherited track date."""
    for key, label in (("container_tags", "container"), ("tags", "video stream")):
        raw = metadata.get(key, {}).get("creation_time")
        if not isinstance(raw, str):
            continue
        try:
            stamp = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            stamp = stamp.astimezone(timezone.utc)
        except (ValueError, OverflowError):
            continue
        # Ignore unset QuickTime (1904) and Unix (1970) timestamps.
        if stamp > datetime(1970, 1, 1, tzinfo=timezone.utc):
            return stamp, label
    return datetime.fromtimestamp(source.stat().st_mtime, timezone.utc), "file mtime"


def _write_list(files, args):
    path = args.write_list.expanduser().absolute()
    if path.suffix.lower() in VIDEO_EXTENSIONS:
        raise ValueError(f"Choose a text file for --write-list, not a video: {path}")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Not a regular episode list file: {path}")
    skip_message = f"[SKIP] {path} exists. Use --overwrite to regenerate the list."
    if not args.overwrite and path.is_file():
        log(skip_message)
        return
    chronological = getattr(args, "sort", "name") == "timestamp"
    lines = []
    timestamps = {}
    for source in files:
        metadata = probe_video(source, args.ffprobe)
        width, height = display_size(metadata)
        if height > width and not args.include_portrait:
            log(f"[SKIP] {source.name}: portrait ({width}x{height}).")
            continue
        try:
            name = os.path.relpath(source, path.parent)
        except ValueError:  # List and video on different Windows drives
            name = str(source)
        if "\n" in name or "\r" in name:
            raise ValueError(
                f"Line breaks in episode names are unsupported: {source!r}"
            )
        lines.append(name)
        if chronological:
            timestamps[name] = _episode_timestamp(source, metadata)
    if not lines:
        log("[EMPTY] No eligible episodes. No list written.")
        return
    if timestamps:
        lines.sort(key=lambda name: (timestamps[name][0], name.casefold(), name))
    content = "\n".join(lines) + "\n"
    if args.overwrite:
        with tempfile.TemporaryDirectory(
            prefix=".castlestube-", dir=path.parent
        ) as tmp:
            staged = Path(tmp) / path.name
            staged.write_text(content, encoding="utf-8")
            os.replace(staged, path)
    else:
        try:
            with path.open("x", encoding="utf-8") as handle:
                handle.write(content)
        except FileExistsError:  # Another run created the list during probing.
            if not path.is_file():
                raise
            log(skip_message)
            return
    if timestamps:
        counts = Counter(stamp for stamp, _ in timestamps.values())
        for index, name in enumerate(lines, 1):
            stamp, origin = timestamps[name]
            tie = ", tied" if counts[stamp] > 1 else ""
            log(f"[ORDER] {index:03d} {stamp.isoformat()} ({origin}{tie}) {name}")
    log(f"[LIST] {len(lines)} episode(s) in {path}")


def _episode_pairs(files, args):
    if not args.episode_list:
        return [(source, output_video(source)) for source in files]
    path = args.episode_list.expanduser().absolute()
    available = {source: source for source in files}
    pairs = []
    seen = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        source = (path.parent / line).resolve()
        if source in seen:
            raise ValueError(f"Duplicate episode in {path}: {line}")
        seen.add(source)
        if source not in available:
            if args.input.is_file():
                continue  # Retain this episode's number for targeted reruns
            if not args.recursive and args.input in source.parents[1:]:
                log(f"[SKIP] {line}: in a subfolder.")
                continue  # Keep the original numbering of a previously saved list
            raise ValueError(f"Missing episode or outside the input folder: {line}")
        source = available[source]
        dest = output_video(source)
        pairs.append((source, dest.parent / "ordered" / f"{len(seen):03d}_{dest.name}"))
    if not pairs:
        raise ValueError("No matching episodes in the episode list.")
    return pairs


def main(argv=None):
    args = arguments(argv)
    try:
        if not args.input.exists():
            raise ValueError(f"Input does not exist: {args.input}")
        if not shutil.which(args.ffprobe) or (
            not args.analyze_only
            and not args.write_list
            and args.export != "resolve-xml"
            and not shutil.which(args.ffmpeg)
        ):
            raise ValueError("Install FFmpeg and ffprobe and add them to PATH.")
        files, root = discover_files(
            args.input, VIDEO_EXTENSIONS, recursive=args.recursive
        )
        if not files:
            raise ValueError("No matching episodes found.")
        if args.write_list:
            _write_list(files, args)
            return 0
        pairs = _episode_pairs(files, args)
        files = [source for source, _ in pairs]
        args.template = (
            args.overlay_template.expanduser().read_bytes()
            if args.overlay_template
            else None
        )
        if args.template == b"":
            raise ValueError("Empty overlay template.")
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        log(f"[ERROR] {exc}")
        return 1
    cv2.setNumThreads(1)
    log(
        f"CastleStube extract {__version__}: {len(files)} episode(s), {args.workers} worker(s)."
    )
    if args.overview:
        from .overview import Overview

        passes = 1 if args.analyze_only or args.export == "resolve-xml" else 2
        overview = Overview(files, root, args, passes=passes)
        with overview.display():
            return run_batch(pairs, args, overview, worker=extract_episode)
    return run_batch(pairs, args, worker=extract_episode)


if __name__ == "__main__":
    raise SystemExit(main())
