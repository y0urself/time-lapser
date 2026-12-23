"""Pinned hand models. Only the explicit download command accesses the network."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


@dataclass(frozen=True)
class HandModel:
    url: str
    size: int
    sha256: str
    confidence: float

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]

    def verify(self, path: Path) -> None:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != self.sha256:
            raise ValueError(
                f"SHA-256 mismatch for {self.filename}: expected {self.sha256}, "
                f"got {digest.hexdigest()}."
            )


MODELS = {
    "mediapipe": HandModel(
        url="https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
        size=7_819_105,
        sha256="fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
        confidence=0.5,
    ),
    "yolo": HandModel(
        url="https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/"
        "datasets/hagrid_v2/models/YOLOv10x_hands.pt",
        size=64_252_091,
        sha256="f7925d7b03883de8c2efa763e7c6c8278f870a8f4c321e881882efa52ef3ea6e",
        confidence=0.1,
    ),
}


def download_model(model: HandModel, destination: Path) -> None:
    """Verify an existing file offline or publish a complete, verified download."""
    if destination.exists():
        try:
            model.verify(destination)
        except ValueError as exc:
            raise ValueError(
                f"{exc} Existing file left untouched. Move {destination} aside to retry."
            ) from exc
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".castlestube-") as tmp:
        staged = Path(tmp) / model.filename
        with urlopen(model.url, timeout=60) as response, staged.open("wb") as target:
            while chunk := response.read(1024 * 1024):
                if target.tell() + len(chunk) > model.size:
                    raise ValueError(f"Download exceeds {model.size} bytes.")
                target.write(chunk)
        model.verify(staged)
        # Publish atomically without replacing a file created during the download.
        if os.name == "nt":
            staged.rename(destination)
        else:
            destination.hardlink_to(staged)
