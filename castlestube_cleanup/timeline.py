"""Write a silent, source-linked Final Cut Pro 7 XML timeline for Resolve."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path


def _timecode_frame(value: str, base: int, ntsc: bool) -> int:
    """Turn a source timecode label into the frame count since midnight."""
    if not re.fullmatch(r"\d{2}:\d{2}:\d{2}[:;]\d{2}", value, re.ASCII):
        raise ValueError(
            f"Expected HH:MM:SS:FF or HH:MM:SS;FF timecode, got {value!r}."
        )
    hh, mm, ss, ff = map(int, value.replace(";", ":").split(":"))
    if hh >= 24 or mm >= 60 or ss >= 60 or ff >= base:
        raise ValueError(f"Out-of-range timecode {value!r} for timebase {base}.")
    minutes = hh * 60 + mm
    frames = (minutes * 60 + ss) * base + ff
    if ";" in value:
        if not ntsc or base not in (30, 60):
            raise ValueError(
                "Drop-frame timecode requires 30000/1001 or 60000/1001 fps."
            )
        # Skip the first two (or four) labels every minute except each tenth.
        skipped = 2 if base == 30 else 4
        if minutes % 10 and ss == 0 and ff < skipped:
            raise ValueError(f"Skipped drop-frame timecode label {value!r}.")
        frames -= skipped * (minutes - minutes // 10)
    return frames


def timeline_xml(
    source: Path,
    fps: Fraction,
    width: int,
    height: int,
    frame_count: int,
    spans: list[tuple[int, int]],
    *,
    source_timecode: str | None = None,
) -> bytes:
    """Place half-open, file-relative ranges from a progressive CFR episode on V1."""
    if min(width, height, frame_count) <= 0 or not spans:
        raise ValueError(
            "Timeline needs positive media dimensions and selected frames."
        )

    # XMEML encodes 30000/1001 as timebase 30 + NTSC, not as a rounded 30 fps.
    ntsc = fps.denominator != 1
    base = fps * Fraction(1001, 1000) if ntsc else fps
    if base <= 0 or base.denominator != 1:
        raise ValueError(f"XML needs an integer or NTSC frame rate, got {fps}.")

    def rate(parent):
        node = ET.SubElement(parent, "rate")
        ET.SubElement(node, "timebase").text = str(base)
        ET.SubElement(node, "ntsc").text = "TRUE" if ntsc else "FALSE"

    def format_video(parent):
        sample = ET.SubElement(parent, "samplecharacteristics")
        rate(sample)
        ET.SubElement(sample, "width").text = str(width)
        ET.SubElement(sample, "height").text = str(height)
        ET.SubElement(sample, "pixelaspectratio").text = "square"
        ET.SubElement(sample, "fielddominance").text = "none"

    def timecode(parent, label=None):
        if label is None:
            label = "00:00:00:00"
        offset = _timecode_frame(label, int(base), ntsc)
        tc = ET.SubElement(parent, "timecode")
        rate(tc)
        ET.SubElement(tc, "string").text = label
        ET.SubElement(tc, "frame").text = str(offset)
        ET.SubElement(tc, "displayformat").text = "DF" if ";" in label else "NDF"

    root = ET.Element("xmeml", version="5")
    sequence = ET.SubElement(root, "sequence", id="sequence-1")
    ET.SubElement(sequence, "name").text = f"{source.stem} - Timelapse"
    duration = ET.SubElement(sequence, "duration")
    rate(sequence)
    timecode(sequence)
    video = ET.SubElement(ET.SubElement(sequence, "media"), "video")
    format_video(ET.SubElement(video, "format"))
    track = ET.SubElement(video, "track")

    cursor = previous_out = 0
    for index, (start, end) in enumerate(spans, 1):
        if not previous_out <= start < end <= frame_count:
            raise ValueError(
                f"Invalid or out-of-order XML source range [{start}, {end})"
            )
        clip = ET.SubElement(track, "clipitem", id=f"clipitem-{index}")
        ET.SubElement(clip, "name").text = source.name
        ET.SubElement(clip, "duration").text = str(frame_count)
        rate(clip)
        ET.SubElement(clip, "start").text = str(cursor)
        cursor += end - start
        ET.SubElement(clip, "end").text = str(cursor)
        ET.SubElement(clip, "in").text = str(start)
        ET.SubElement(clip, "out").text = str(end)
        previous_out = end

        # Define the full episode once. Later file elements are ID references.
        file = ET.SubElement(clip, "file", id="file-1")
        if index == 1:
            ET.SubElement(file, "name").text = source.name
            ET.SubElement(file, "pathurl").text = source.resolve().as_uri()
            rate(file)
            ET.SubElement(file, "duration").text = str(frame_count)
            timecode(file, source_timecode)
            original = ET.SubElement(ET.SubElement(file, "media"), "video")
            format_video(original)
        source_track = ET.SubElement(clip, "sourcetrack")
        ET.SubElement(source_track, "mediatype").text = "video"
        ET.SubElement(source_track, "trackindex").text = "1"

    duration.text = str(cursor)
    ET.indent(root)
    header = b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n'
    return header + ET.tostring(root, encoding="utf-8") + b"\n"
