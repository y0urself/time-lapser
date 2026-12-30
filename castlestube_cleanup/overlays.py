"""Find a recurring graphic by a distinctive crop at the episode's native scale."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .selection import append_span


class OverlayMatcher:
    def __init__(self, image: bytes, scale: float):
        gray = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("Cannot decode the overlay template.")
        h, w = gray.shape
        size = round(w * scale), round(h * scale)
        if min(size) < 5:
            raise ValueError("Overlay crop too small after scaling. Use a larger crop.")
        self.template = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        if self.template.std() < 5:
            raise ValueError(
                "Use a detailed overlay crop with contrast, not a solid block."
            )

    def score(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if any(a > b for a, b in zip(self.template.shape, gray.shape)):
            raise ValueError("Overlay template exceeds the episode dimensions.")
        matches = cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED)
        return round(cv2.minMaxLoc(matches)[1], 5)


def overlay_spans(scores, fps, threshold, padding):
    """Expand matches for fades. Subtract these spans *after* bridging motion gaps."""
    pad = math.ceil(fps * padding)
    spans = []
    for i, score in enumerate(scores):
        if score >= threshold:
            append_span(spans, max(0, i - pad), min(len(scores), i + 1 + pad))
    return spans
