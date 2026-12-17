"""Placeholder detector used when detection is disabled or no model is available."""

from __future__ import annotations

import numpy as np

from sentinelvision.vision.base import Detector, DetectorUnavailableError
from sentinelvision.vision.types import Detection, DetectorHealth, DetectorState


class UnavailableDetector(Detector):
    name = "UnavailableDetector"

    def __init__(self, reason: str, detector_type: str = "none", state: DetectorState = DetectorState.UNAVAILABLE):
        self.reason = reason
        self.detector_type = detector_type
        self._state = state

    def load(self) -> None:
        return None

    def predict(self, frame: np.ndarray) -> list[Detection]:
        raise DetectorUnavailableError(self.reason)

    def health(self) -> DetectorHealth:
        return DetectorHealth(state=self._state, detector_type=self.detector_type, message=self.reason)

    def close(self) -> None:
        return None
