"""Estimate local jumps in edited footage, independently of audio or hand models."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .camera import CameraMotionDetector
from .selection import append_span, subtract_spans

# Ignore small codec fluctuations. Measurements are in parts per 10,000.
_MIN_CHANGE = 15
_CAMERA_STEP = 5
_CUT = 1
_CAMERA = 2


def _change(frame, other):
    similar = cv2.inRange(cv2.absdiff(frame, other), (0, 0, 0), (22, 22, 22))
    mask = cv2.bitwise_not(similar)
    return mask, round(10000 * cv2.countNonZero(mask) / mask.size)


class TimelapseAnalyzer:
    """Collect [one-step change, two-step change, novelty, boundary] rows.

    Novelty is the fraction of changed pixels outside the previous movement's
    neighborhood. The fourth field flags a cut (1) or camera movement (2). The
    image buffers have a fixed size, independent of the episode length.
    """

    def __init__(self):
        self._rows = []
        self._previous = None
        self._older = None
        self._region = None
        self._camera = CameraMotionDetector(width=180, threshold=0.003)

    def add(self, frame: np.ndarray) -> None:
        # Sample the more expensive camera tracker. Broad changes between
        # samples (including hard edits) are detected separately on every pair.
        moving = len(self._rows) % _CAMERA_STEP == 0 and self._camera.moving(frame)
        prev = self._previous
        self._previous = frame.copy()
        if prev is None or prev.shape != frame.shape:
            self._rows.append([0, 0, 0, int(prev is not None)])
            self._older = self._region = None
            return

        mask, changed = _change(frame, prev)
        tiles = cv2.resize(mask, (8, 8), interpolation=cv2.INTER_AREA)
        # Close-ups of a moving hand may cover most of a build. A true
        # cut typically replaces detail even around the picture edges.
        if moving or np.count_nonzero(tiles > 70) >= 57:
            # Never score a comparison across a shot boundary as a jump.
            self._rows.append([changed, 0, 0, _CAMERA if moving else _CUT])
            self._older = self._region = None
            return

        # Duplicated frames (e.g. 30 fps clips on a 60 fps timeline)
        # occupy time but aren't a new step for the movement comparison.
        if not changed:
            self._rows.append([0, 0, 0, 0])
            return
        lag = _change(frame, self._older)[1] if self._older is not None else changed
        novelty = 0
        if changed >= _MIN_CHANGE and self._region is not None:
            outside = cv2.bitwise_and(mask, cv2.bitwise_not(self._region))
            novelty = round(10000 * cv2.countNonZero(outside) / cv2.countNonZero(mask))
        radius = max(2, round(max(mask.shape) / 45))
        self._region = cv2.dilate(mask, None, iterations=radius)
        self._older = prev
        self._rows.append([changed, lag, novelty, 0])

    def finish(self) -> list[list[int]]:
        return self._rows


def _score(window):
    """Score repeated jumps. Smooth translations usually cover twice as much
    area over two frames, and their changes stay near the preceding movement.
    """
    active = window[:, 0] >= _MIN_CHANGE
    if np.count_nonzero(active) < 3:
        return 0.0
    # Compare each two-frame difference to both corresponding single steps.
    short = window[:-1, 0].sum() + window[1:, 0].sum()
    reversal = max(0.0, 1.0 - window[1:, 1].sum() / short)
    novelty = window[active, 2].mean() / 10000
    # In a tight close-up, most changes overlap the previous hand
    # position. Emphasize reversals when the change itself is substantial.
    weight = 1.15 if window[:, 0].mean() > 900 else 0.9
    return min(1.0, weight * reversal + 1.1 * novelty)


def _camera_spans(metrics):
    """Pairs of consecutive positive samples indicate sustained camera motion.

    A single positive may be an edit between two building angles. Preserve that
    edit, but don't join adjacent short detections across a sustained pan.
    """
    samples = np.flatnonzero(metrics[:, 3] == _CAMERA).tolist()
    spans = []
    for first, last in zip(samples, samples[1:]):
        if last - first == _CAMERA_STEP:
            stop = len(metrics) if last + _CAMERA_STEP >= len(metrics) else last + 1
            append_span(spans, max(0, first - _CAMERA_STEP), stop)
    return spans


def select_timelapses(
    rows,
    fps: float,
    *,
    threshold: float = 0.5,
    min_seconds: float = 1.0,
    bridge_seconds: float = 0.5,
) -> list[tuple[int, int]]:
    """Select half-open frame intervals from cached, per-frame measurements."""
    if not rows:
        return []
    metrics = np.asarray(rows, dtype=np.int32)
    width = max(5, round(fps))
    stride = max(1, width // 4)
    gap = round(bridge_seconds * fps)
    minimum = math.ceil(min_seconds * fps)
    cuts = np.flatnonzero(metrics[:, 3]).tolist()
    metrics[cuts, :3] = 0
    spans = []
    start = 0
    for end in [*cuts, len(rows)]:
        if end - start >= 4:
            shot = []
            last = max(start, end - width)
            for pos in [*range(start, last, stride), last]:
                stop = min(end, pos + width)
                score = _score(metrics[pos:stop])
                if score > 0 and score >= threshold:
                    # Avoid absorbing a long static lead-in or tail when
                    # only one end of the window contains activity.
                    events = np.flatnonzero(metrics[pos:stop, 0] >= _MIN_CHANGE)
                    pad = round(fps * 0.1)
                    first = max(pos, pos + int(events[0]) - 1 - pad)
                    last_frame = min(stop, pos + int(events[-1]) + 1 + pad)
                    append_span(shot, first, last_frame, gap)
            for first, stop in shot:
                append_span(spans, first, stop)
        start = end
    spans = subtract_spans(spans, _camera_spans(metrics))
    return [(a, b) for a, b in spans if b - a >= minimum]
