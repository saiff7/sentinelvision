"""Detector interface. Camera and event logic depend only on this."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from sentinelvision.vision.types import Detection, DetectorHealth


class DetectorUnavailableError(RuntimeError):
    """Raised when inference is requested but no usable model is loaded."""


class Detector(ABC):
    name: str = "detector"
    is_simulated: bool = False

    @abstractmethod
    def load(self) -> None:
        """Load the model. Must not raise for a missing model; set UNAVAILABLE instead."""

    @abstractmethod
    def predict(self, frame: np.ndarray) -> list[Detection]:
        """Run inference on one BGR uint8 frame (H, W, 3)."""

    @abstractmethod
    def health(self) -> DetectorHealth: ...

    @abstractmethod
    def close(self) -> None: ...

    @property
    def ready(self) -> bool:
        from sentinelvision.vision.types import DetectorState

        return self.health().state == DetectorState.READY
