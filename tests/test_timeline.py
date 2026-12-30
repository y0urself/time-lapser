"""Verify frame-accurate, source-linked XML without a Resolve installation."""

import unittest
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

from castlestube_cleanup.timeline import timeline_xml


class TimelineTests(unittest.TestCase):
    def test_silent_sequence_uses_source_frames_and_contiguous_timeline(self):
        source = Path("Ä & B #35.mov")
        fps = Fraction(30000, 1001)
        data = timeline_xml(source, fps, 3840, 2160, 320, [(8, 18), (319, 320)])
        root = ET.fromstring(data)
        self.assertEqual(root.tag, "xmeml")
        self.assertEqual(root.get("version"), "5")
        self.assertIsNone(root.find(".//audio"))
        sequence = root.find("sequence")
        self.assertEqual(sequence.findtext("duration"), "11")
        self.assertEqual(sequence.findtext("timecode/frame"), "0")
        for rate in root.iter("rate"):
            self.assertEqual(rate.findtext("timebase"), "30")
            self.assertEqual(rate.findtext("ntsc"), "TRUE")
        for sample in root.iter("samplecharacteristics"):
            self.assertEqual(sample.findtext("width"), "3840")
            self.assertEqual(sample.findtext("height"), "2160")
        first, second = sequence.findall("media/video/track/clipitem")
        self.assertEqual(first.findtext("file/pathurl"), source.resolve().as_uri())
        self.assertEqual(first.findtext("file/name"), source.name)
        self.assertEqual(first.findtext("file/duration"), "320")
        self.assertEqual(first.findtext("file/timecode/frame"), "0")
        self.assertEqual(second.find("file").get("id"), first.find("file").get("id"))
        self.assertIsNone(second.find("file/pathurl"))
        for clip, frames in [(first, (8, 18, 0, 10)), (second, (319, 320, 10, 11))]:
            self.assertEqual(clip.findtext("sourcetrack/mediatype"), "video")
            self.assertEqual(
                tuple(int(clip.findtext(key)) for key in ("in", "out", "start", "end")),
                frames,
            )

    def test_integer_rate(self):
        data = timeline_xml(Path("ep.mp4"), Fraction(25), 640, 360, 10, [(0, 10)])
        rate = ET.fromstring(data).find("sequence/rate")
        self.assertEqual(rate.findtext("timebase"), "25")
        self.assertEqual(rate.findtext("ntsc"), "FALSE")

    def test_source_timecode_does_not_shift_cuts_or_timeline(self):
        for fps, label, offset, display in [
            (Fraction(25), "01:00:00:05", 90005, "NDF"),
            (Fraction(30000, 1001), "01:00:00:00", 108000, "NDF"),
            (Fraction(30000, 1001), "01:00:00;00", 107892, "DF"),
            (Fraction(30000, 1001), "00:01:00;02", 1800, "DF"),
            (Fraction(60000, 1001), "00:10:00;00", 35964, "DF"),
            (Fraction(60000, 1001), "00:01:00;04", 3600, "DF"),
        ]:
            with self.subTest(fps=fps, label=label):
                data = timeline_xml(
                    Path("ep.mp4"), fps, 640, 360, 10, [(2, 8)], source_timecode=label
                )
                root = ET.fromstring(data)
                self.assertEqual(root.findtext("sequence/timecode/frame"), "0")
                clip = root.find(".//clipitem")
                self.assertEqual(clip.findtext("start"), "0")
                self.assertEqual(clip.findtext("end"), "6")
                self.assertEqual(clip.findtext("in"), "2")
                self.assertEqual(clip.findtext("out"), "8")
                tc = clip.find("file/timecode")
                self.assertEqual(tc.findtext("frame"), str(offset))
                self.assertEqual(tc.findtext("string"), label)
                self.assertEqual(tc.findtext("displayformat"), display)

    def test_invalid_source_timecode(self):
        for fps, label in [
            (Fraction(30), "01:00:00;00"),
            (Fraction(30000, 1001), "00:01:00;01"),
            (Fraction(60000, 1001), "00:11:00;03"),
            (Fraction(25), "00:01:00:25"),
            (Fraction(25), "24:00:00:00"),
            (Fraction(25), "1:30"),
        ]:
            with (
                self.subTest(label=label),
                self.assertRaisesRegex(ValueError, "timecode"),
            ):
                timeline_xml(
                    Path("ep.mp4"), fps, 640, 360, 10, [(2, 8)], source_timecode=label
                )

    def test_invalid_source_ranges_and_unsupported_rates(self):
        for spans in [[], [(-1, 2)], [(4, 4)], [(0, 11)], [(1, 6), (4, 8)]]:
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                timeline_xml(Path("ep.mp4"), Fraction(24), 640, 360, 10, spans)
        for fps in [Fraction(0), Fraction(73, 3)]:
            with self.subTest(fps=fps), self.assertRaises(ValueError):
                timeline_xml(Path("ep.mp4"), fps, 640, 360, 10, [(0, 1)])
