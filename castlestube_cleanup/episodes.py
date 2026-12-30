"""Measure finished episodes once and reselect source ranges without rendering."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import cv2

from .overlays import OverlayMatcher, overlay_spans
from .runtime import Progress, log
from .selection import subtract_spans
from .timelapse import TimelapseAnalyzer, select_timelapses
from .timeline import timeline_xml
from .video import (
    RawEncoder,
    check_frame_count,
    display_size,
    expected_frames,
    frame_rate,
    open_capture,
    probe_video,
)

# Bump on measurement changes. Filter and encoder settings are deliberately
# absent: selection and encoding can be changed without repeating the analysis.
CACHE_VERSION = 2
ANALYSIS_SIZE = 320


def _identity(source, template):
    stat = source.stat()
    return {
        "version": CACHE_VERSION,
        "source": str(source),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "template_sha256": hashlib.sha256(template).hexdigest() if template else None,
    }


def _check_input(source, args, identity, stop):
    if stop.is_set():
        raise InterruptedError("Cancelled.")
    if _identity(source, args.template) != identity:
        raise RuntimeError("Episode changed during processing.")


def _cached(path, identity, expected):
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_bytes())
        if data["identity"] != identity:
            return None
        rows, scores = data["rows"], data["overlay_scores"]
        if (
            not rows
            or len(rows) != data["frames"]
            or (expected and len(rows) != expected)
        ):
            return None
        if not all(
            len(row) == 4
            and row[-1] in (0, 1, 2)
            and all(type(n) is int and 0 <= n <= 10000 for n in row)
            for row in rows
        ):
            return None
        if len(scores) != (len(rows) if identity["template_sha256"] else 0):
            return None
        if not all(-1 <= v <= 1 for v in scores):
            return None
        return rows, scores
    except (ValueError, KeyError, TypeError, IndexError):
        return None


def _measure(cap, template, stop, progress):
    detector = TimelapseAnalyzer()
    scores = []
    count = 0
    while True:
        if stop.is_set():
            raise InterruptedError("Cancelled.")
        ok, frame = cap.read()
        if not ok:
            break
        if count == 0:
            height, width = frame.shape[:2]
            scale = min(1.0, ANALYSIS_SIZE / max(height, width))
            size = max(1, round(width * scale)), max(1, round(height * scale))
            matcher = OverlayMatcher(template, scale) if template else None
        if frame.shape[:2] != (height, width):
            raise RuntimeError("Episode dimensions changed during analysis.")
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        detector.add(small)
        if matcher:
            scores.append(matcher.score(small))
        count += 1
        progress("scan", count, 0)
    if not count:
        raise RuntimeError("Cannot decode the first frame.")
    return detector.finish(), scores


def _render(source, output, rate, spans, frames, args, stop, progress):
    """Emit the selected frames in order, even when the entire episode is selected."""
    cap = open_capture(source, args.threads)
    encoder = None
    written = index = 0
    try:
        for i in range(frames):
            if stop.is_set():
                raise InterruptedError("Cancelled.")
            if not cap.grab():
                raise RuntimeError(f"Truncated export pass at frame {i}.")
            if index < len(spans) and i == spans[index][1]:
                index += 1
            if index < len(spans) and i >= spans[index][0]:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    raise RuntimeError(f"Cannot retrieve frame {i}.")
                if encoder is None:
                    encoder = RawEncoder(output, frame.shape, rate, args)
                encoder.write(frame)
                written += 1
            progress("export", i + 1, written)
        if cap.grab() or encoder is None:
            raise RuntimeError("Unexpected frame count during export.")
        encoder.finish()
    finally:
        if encoder:
            encoder.close()
        cap.release()
    result = probe_video(output, args.ffprobe)
    if expected_frames(result, None) != written:
        raise RuntimeError("Encoded frame count does not match the selection.")


def _publish(temp, paths):
    """Restore existing exports if a later path is locked (e.g. open in Resolve)."""
    backups = Path(tempfile.mkdtemp(prefix=".castlestube-backup-", dir=temp.parent))
    installed = []
    try:
        for path in paths:
            if path.exists():
                if not path.is_file():
                    raise FileExistsError(f"Not a file: {path}")
                os.replace(path, backups / path.name)
            os.replace(temp / path.name, path)
            installed.append(path)
    except BaseException:
        for path in reversed(paths):
            backup = backups / path.name
            if backup.exists():
                os.replace(backup, path)
            elif path in installed:
                path.unlink(missing_ok=True)
        backups.rmdir()
        raise
    else:
        for path in backups.iterdir():
            path.unlink()
        backups.rmdir()


def extract_episode(source, destination, args, stop_event, *, overview=None):
    xml = destination.with_suffix(".xml")
    video = not args.analyze_only and args.export in ("video", "both")
    timeline = not args.analyze_only and args.export in ("resolve-xml", "both")
    targets = [p for p, enabled in ((destination, video), (xml, timeline)) if enabled]
    if not args.overwrite:
        for path in targets:
            if path.exists():
                log(f"[SKIP] {path.name} exists. Use --overwrite to replace.")
        targets = [p for p in targets if not p.exists()]
        if not targets and not args.analyze_only:
            return "skipped"
        video, timeline = destination in targets, xml in targets
    identity = _identity(source, args.template)
    metadata = probe_video(source, args.ffprobe)
    width, height = display_size(metadata)
    if height > width and not args.include_portrait:
        log(
            f"[SKIP] {source.name}: portrait ({width}x{height}). Use --include-portrait to process."
        )
        return "skipped"
    if metadata.get("sample_aspect_ratio", "1:1") not in ("1:1", "N/A", "0:1"):
        raise ValueError("Only square-pixel episodes are supported.")
    if video and (
        metadata.get("color_transfer") in ("smpte2084", "arib-std-b67")
        or any(
            s in metadata.get("pix_fmt", "") for s in ("p10", "p12", "p16", "48", "64")
        )
    ):
        log(
            f"[WARN] {source.name}: MOV uses 8-bit SDR processing. Use --export resolve-xml to reference HDR originals."
        )
    expected = expected_frames(metadata, None)
    progress = (
        overview.track(source, expected)
        if overview and overview.interactive
        else Progress(source.name)
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".castlestube-", dir=destination.parent
    ) as tmp:
        temp = Path(tmp)
        cache = destination.with_suffix(".analysis.json")
        measured = None if args.reanalyze else _cached(cache, identity, expected)
        cap = open_capture(source, args.threads)
        try:
            rate = frame_rate(metadata, cap)
            if measured is None:
                log(f"[SCAN] {source.name}")
                rows, scores = _measure(cap, args.template, stop_event, progress)
                check_frame_count(len(rows), expected)
                analysis = dict(
                    identity=identity,
                    frames=len(rows),
                    rows=rows,
                    overlay_scores=scores,
                )
                (temp / cache.name).write_text(
                    json.dumps(analysis, separators=(",", ":")), encoding="utf-8"
                )
                _check_input(source, args, identity, stop_event)
                os.replace(temp / cache.name, cache)
            else:
                log(f"[CACHE] {source.name}")
                rows, scores = measured
        finally:
            cap.release()
        fps = float(rate)
        spans = select_timelapses(
            rows,
            fps,
            threshold=args.threshold,
            min_seconds=args.min_seconds,
            bridge_seconds=args.bridge_seconds,
        )
        overlays = overlay_spans(
            scores, fps, args.overlay_threshold, args.overlay_padding
        )
        if args.exclude_overlays:
            spans = subtract_spans(spans, overlays)
        selected = sum(b - a for a, b in spans)
        log(
            f"[SELECT] {source.name}: {len(spans)} span(s), {selected}/{len(rows)} frames, "
            f"{selected / fps:.2f} s, {len(overlays)} overlay(s)"
        )
        if not spans:
            log(f"[EMPTY] {source.name}: no matches. Existing exports left unchanged.")
            targets = []
        if timeline and spans:
            (temp / xml.name).write_bytes(
                timeline_xml(
                    source,
                    rate,
                    width,
                    height,
                    len(rows),
                    spans,
                    source_timecode=metadata.get("tags", {}).get("timecode"),
                )
            )
        if video and spans:
            _render(
                source,
                temp / destination.name,
                rate,
                spans,
                len(rows),
                args,
                stop_event,
                progress,
            )
        report = destination.with_suffix(".json")
        details = {
            "source": str(source),
            "fps": str(rate),
            "input_frames": len(rows),
            "selected_frames": selected,
            "selected_seconds": selected / fps,
            "cache_hit": measured is not None,
            "settings": {
                key: getattr(args, key)
                for key in (
                    "threshold",
                    "min_seconds",
                    "bridge_seconds",
                    "exclude_overlays",
                    "overlay_threshold",
                    "overlay_padding",
                )
            },
            "spans": spans,
            "overlays": overlays,
            "exports": [str(p) for p in targets],
        }
        (temp / report.name).write_text(
            json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        _check_input(source, args, identity, stop_event)
        if not args.overwrite and any(p.exists() for p in targets):
            raise FileExistsError("Output appeared while processing.")
        _publish(temp, [*targets, report])
        log(
            f"[DONE] {source.name}: {', '.join(p.name for p in targets) or report.name}"
        )
        return "written" if targets else ("analyzed" if spans else "skipped")
