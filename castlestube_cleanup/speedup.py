"""Plan an optional second selection on the cleaned timeline, without buffering video."""

from __future__ import annotations

from array import array

import cv2
import numpy as np

from .video import crop_for_analysis


def _sample(weights, protected, target):
    """Allocate exactly the remaining slots in time order, without replacement."""
    keep = protected.copy()
    slots = target - int(keep.sum())
    if slots <= 0:
        return keep
    if target >= len(weights):
        return np.ones(len(weights), dtype=bool)

    # Spread part of each score over its neighbors to ease changes in pacing.
    smooth = np.convolve(np.pad(weights, 2, mode="edge"), [1, 2, 6, 2, 1], "valid")
    # Cap each frame at one slot and redistribute the excess. This avoids
    # duplicates at high-scoring reveals and reaches the budget even near 1x.
    while slots:
        available = np.flatnonzero(~keep)
        shares = smooth[available]
        shares *= slots / shares.sum()
        full = shares >= 1
        if not full.any():
            # Walk the cumulative allocation at regular half-integer marks.
            positions = np.searchsorted(shares.cumsum(), np.arange(slots) + 0.5)
            keep[available[positions]] = True
            break
        keep[available[full]] = True
        slots -= int(full.sum())
    return keep


def _difference(a, b):
    # Take the absolute difference before converting to gray so that similarly
    # bright bricks of different colors can still change the score.
    return cv2.cvtColor(cv2.absdiff(a, b), cv2.COLOR_BGR2GRAY)


def _persistent_change(change, delta):
    """Reward clusters of changed pixels that stayed put for a second frame."""
    stable = (change > 18) & (delta < 10)
    if np.count_nonzero(stable) >= stable.size / 4:
        return 0.0  # Broad exposure shifts and cuts are poor placement cues.
    # Ignore scattered compression noise. A small, contiguous patch is enough.
    density = cv2.boxFilter(
        stable.astype(np.uint8), cv2.CV_16U, (5, 5), normalize=False
    )
    peak = cv2.minMaxLoc(density)[1]
    return min(1.0, max(0.0, (peak - 3) / 12))


class SpeedupPlanner:
    """Collect one source index and score per cleaned frame, plus small previews."""

    def __init__(self, args, hand_spans, camera_spans):
        self.args = args
        self.camera_spans = camera_spans
        self.phases = iter(hand_spans)
        self.phase = next(self.phases, None)
        self.indices = array("q")
        self.weights = array("d")
        self.previous = self.last_clear = self.change = None
        self.was_hand = False
        self.settled = None
        self.best_pause = -1
        self.anchors = array("q")

    def add(self, index, frame):
        self.indices.append(index)
        if self.args.speedup_mode == "uniform":
            self.weights.append(1.0)
            return
        while self.phase and index >= self.phase[1]:
            self.phase = next(self.phases, None)
            self.best_pause = -1
        hand = self.phase is not None and index >= self.phase[0]
        region = crop_for_analysis(frame, self.args.roi)
        small = cv2.resize(region, (160, 90), interpolation=cv2.INTER_LINEAR)
        delta = _difference(small, self.previous) if self.previous is not None else None
        if hand:
            # Large, fast hand movements are common and usually obscure the build.
            motion = min(1.0, cv2.mean(delta)[0] / 24) if delta is not None else 1.0
            weight = 0.35 + 0.55 * (1 - motion)
            # Favor a pause toward the end of the phase as a possible placement.
            start, end = self.phase
            score = 1 - motion + 0.5 * (index - start) / (end - start)
            if score > self.best_pause:
                self.best_pause = score
                self.settled = len(self.weights)
            self.change = None
        else:
            weight = 2.5 if self.was_hand else 1.0
            if self.was_hand:
                # Compare the first unobstructed view to the one before the hand.
                self.change = None
                if self.last_clear is not None:
                    self.change = _difference(small, self.last_clear)
                else:
                    self.settled = None
            else:
                if self.change is not None:
                    strength = _persistent_change(self.change, delta)
                    self.weights[-1] += 5 * strength
                    weight += strength
                    if strength and self.settled is not None:
                        self.weights[self.settled] += 2 * strength
                        # A long protected pan must not crowd out the entire build.
                        self.anchors.extend((self.settled, len(self.weights) - 1))
                self.settled = None
                self.change = delta
            self.last_clear = small
        self.previous = small
        self.was_hand = hand
        self.weights.append(weight)

    def finish(self, fps):
        indices = np.frombuffer(self.indices, dtype=np.int64)
        count = len(indices)
        desired = (
            count / self.args.speedup
            if self.args.speedup is not None
            else min(count, self.args.target_duration * fps)
        )
        target = max(1, int(desired + 0.5)) if count else 0
        protected = np.zeros(count, dtype=bool)
        if count:
            protected[0] = protected[-1] = True
            protected[np.frombuffer(self.anchors, dtype=np.int64)] = True
        for start, end in self.camera_spans:
            a, b = indices.searchsorted([start, end])
            protected[a:b] = True
        keep = _sample(np.frombuffer(self.weights, dtype=np.float64), protected, target)
        selected = indices[keep]
        return selected, {
            "mode": self.args.speedup_mode,
            "cleanup_frames": count,
            "target_frames": target,
            "protected_frames": int(protected.sum()),
            "selected_frames": len(selected),
            "effective_factor": count / len(selected) if len(selected) else None,
            "confirmed_reveals": len(self.anchors) // 2,
        }
