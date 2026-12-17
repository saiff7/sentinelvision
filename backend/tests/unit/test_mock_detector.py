import cv2
import numpy as np
import pytest

from sentinelvision.vision.backends.mock import MOCK_BACKEND, MockDetector
from sentinelvision.vision.types import DetectorState


def test_mock_is_clearly_simulated():
    d = MockDetector()
    d.load()
    h = d.health()
    assert h.is_simulated is True
    assert "DEMO" in (h.message or "")
    assert h.state == DetectorState.READY


def test_detects_only_magenta_marker():
    d = MockDetector()
    d.load()
    frame = np.full((100, 200, 3), 40, np.uint8)
    cv2.rectangle(frame, (10, 10), (60, 40), (0, 0, 255), -1)  # red: ignored
    assert d.predict(frame) == []
    cv2.rectangle(frame, (100, 50), (150, 80), (255, 0, 255), -1)
    dets = d.predict(frame)
    assert len(dets) == 1
    det = dets[0]
    assert det.is_simulated and det.inference_backend == MOCK_BACKEND
    assert det.bounding_box.x1 == 100 and det.bounding_box.y2 == 81


def test_not_loaded_returns_nothing_and_rejects_bad_class():
    assert MockDetector().predict(np.zeros((10, 10, 3), np.uint8)) == []
    with pytest.raises(ValueError):
        MockDetector(marker_class="person")
