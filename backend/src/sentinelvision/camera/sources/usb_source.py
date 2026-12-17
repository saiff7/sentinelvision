"""Local USB/built-in camera by device index.

On macOS this uses AVFoundation and requires the Camera privacy permission for the
process running SentinelVision. Not available inside Linux Docker without device passthrough.
"""

from __future__ import annotations

import platform

import cv2

from sentinelvision.camera.sources.base import SourceError
from sentinelvision.camera.sources.opencv_capture import OpenCVCaptureSource


def parse_index(uri: str) -> int:
    try:
        idx = int(uri)
    except ValueError as exc:
        raise SourceError("USB camera URI must be a device index such as 0") from exc
    if not 0 <= idx <= 63:
        raise SourceError("USB camera index out of range")
    return idx


class USBSource(OpenCVCaptureSource):
    is_live = True

    def __init__(self, index: int):
        self.index = index
        api = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY
        super().__init__(index, api)

    def describe(self) -> str:
        return f"usb:{self.index}"
