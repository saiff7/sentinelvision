from datetime import UTC, datetime

import numpy as np
import pytest

from sentinelvision.vision.backends.tiled import TiledDetector, tile_windows
from sentinelvision.vision.base import Detector
from sentinelvision.vision.types import BoundingBox, Detection, DetectorHealth, DetectorState


class FakeDetector(Detector):
    """Reports one fixed box per call in the coordinates of whatever image it is given."""

    name = "fake"

    def __init__(self):
        self.calls: list[tuple[int, int]] = []

    def load(self):
        pass

    def predict(self, frame):
        h, w = frame.shape[:2]
        self.calls.append((w, h))
        return [
            Detection("handgun", 0.9 if w > 600 else 0.7, BoundingBox(10, 10, 30, 30), "m:1", "fake", datetime.now(UTC))
        ]

    def health(self):
        return DetectorHealth(DetectorState.READY, "fake")

    def close(self):
        pass


def test_tile_windows_cover_frame_with_overlap():
    wins = tile_windows(1280, 720, 2, 1, 0.2)
    assert len(wins) == 2
    assert wins[0][0] == 0 and wins[-1][2] == 1280
    assert wins[0][2] > wins[1][0]  # overlap
    assert all(y1 == 0 and y2 == 720 for _, y1, _, y2 in wins)
    assert len(tile_windows(1920, 1080, 2, 2, 0.1)) == 4


def test_tiled_offsets_boxes_and_runs_full_frame():
    base = FakeDetector()
    td = TiledDetector(base, 2, 1, 0.2)
    dets = td.predict(np.zeros((720, 1280, 3), np.uint8))
    assert len(base.calls) == 3 and base.calls[0] == (1280, 720)
    xs = sorted(d.bounding_box.x1 for d in dets)
    assert xs[0] == 10 and xs[-1] > 500  # second tile's box shifted into frame coordinates
    assert any("+tiled" in d.inference_backend for d in dets)


def test_tiled_nms_merges_duplicates():
    base = FakeDetector()
    td = TiledDetector(base, 1, 1, 0.0)  # one tile == full frame -> identical boxes must merge
    dets = td.predict(np.zeros((720, 1280, 3), np.uint8))
    assert len(dets) == 1 and dets[0].confidence == 0.9


def test_invalid_tiling():
    with pytest.raises(ValueError):
        TiledDetector(FakeDetector(), 0, 1)
    from sentinelvision.config import Settings

    with pytest.raises(ValueError):
        Settings(tiling="9x9")
    assert Settings(tiling="2x1").tiling == "2x1"
