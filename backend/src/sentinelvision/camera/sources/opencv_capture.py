"""Shared OpenCV VideoCapture wrapper."""

from __future__ import annotations

import cv2
import numpy as np

from sentinelvision.camera.sources.base import CameraSource, SourceError, SourceInfo


class OpenCVCaptureSource(CameraSource):
    def __init__(self, target, api_preference: int = cv2.CAP_ANY, params: list[int] | None = None):
        self._target = target
        self._api = api_preference
        self._params = params or []
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> SourceInfo:
        self.close()
        cap = (
            cv2.VideoCapture(self._target, self._api, self._params)
            if self._params
            else cv2.VideoCapture(self._target, self._api)
        )
        if not cap.isOpened():
            cap.release()
            raise SourceError(f"Could not open {self.describe()}")
        self._cap = cap
        fc = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        return SourceInfo(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or None,
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None,
            fps=float(cap.get(cv2.CAP_PROP_FPS)) or None,
            backend=cap.getBackendName(),
            frame_count=int(fc) if fc and fc > 0 else None,
        )

    def read(self) -> np.ndarray | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        return frame

    def position_ms(self) -> float | None:
        if self._cap is None:
            return None
        return float(self._cap.get(cv2.CAP_PROP_POS_MSEC))

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def describe(self) -> str:  # pragma: no cover - overridden
        return "video source"
