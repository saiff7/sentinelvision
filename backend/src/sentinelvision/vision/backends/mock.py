"""MockDetector - DEMO ONLY. NOT ARTIFICIAL INTELLIGENCE. DOES NOT DETECT FIREARMS.

It finds solid magenta (BGR 255,0,255) rectangles - a synthetic marker drawn into the
generated test fixture video - and reports them under a configured class name so the
camera -> inference -> event -> incident -> dashboard pipeline can be exercised without
a trained model. Every detection it emits has ``is_simulated=True`` and the backend name
``mock-demo``; incidents created from them are flagged as simulated in the API and UI.
"""

from __future__ import annotations

from datetime import UTC, datetime

import cv2
import numpy as np

from sentinelvision.vision.base import Detector
from sentinelvision.vision.types import (
    CANONICAL_CLASSES,
    BoundingBox,
    Detection,
    DetectorHealth,
    DetectorState,
)

MOCK_MODEL_VERSION = "mock-demo-0"
MOCK_BACKEND = "mock-demo"
# Marker colour range (BGR). Tolerant of video-compression artefacts.
_LO = np.array([200, 0, 200], dtype=np.uint8)
_HI = np.array([255, 70, 255], dtype=np.uint8)


class MockDetector(Detector):
    name = "MockDetector (DEMO ONLY)"
    is_simulated = True

    def __init__(self, marker_class: str = "handgun", min_area: int = 100):
        if marker_class not in CANONICAL_CLASSES:
            raise ValueError(f"marker_class must be one of {CANONICAL_CLASSES}")
        self.marker_class = marker_class
        self.min_area = min_area
        self._state = DetectorState.NOT_LOADED

    def load(self) -> None:
        self._state = DetectorState.READY

    def predict(self, frame: np.ndarray) -> list[Detection]:
        if self._state != DetectorState.READY:
            return []
        mask = cv2.inRange(frame, _LO, _HI)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        now = datetime.now(UTC)
        out: list[Detection] = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < self.min_area:
                continue
            fill = float(mask[y : y + h, x : x + w].mean() / 255.0)
            out.append(
                Detection(
                    class_name=self.marker_class,
                    confidence=round(min(0.99, 0.5 + 0.5 * fill), 3),  # synthetic score
                    bounding_box=BoundingBox(float(x), float(y), float(x + w), float(y + h)),
                    model_version=MOCK_MODEL_VERSION,
                    inference_backend=MOCK_BACKEND,
                    timestamp=now,
                    is_simulated=True,
                )
            )
        return out

    def health(self) -> DetectorHealth:
        return DetectorHealth(
            state=self._state,
            detector_type="mock",
            model_name="DEMO synthetic-marker detector (not AI)",
            model_version=MOCK_MODEL_VERSION,
            is_simulated=True,
            classes=[self.marker_class],
            validation_status="demo_only",
            message="DEMO MODE: detections are simulated from a magenta test marker. No firearm detection.",
        )

    def close(self) -> None:
        self._state = DetectorState.CLOSED
