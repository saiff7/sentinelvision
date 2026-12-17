"""Generate a synthetic test video. NOT real footage and NOT a firearm demonstration.

The clip shows moving grey/blue rectangles on a dark background with a banner reading
"SYNTHETIC TEST FIXTURE". During configured intervals a solid magenta rectangle (the
DEMO marker understood by MockDetector) is drawn. It exists only to exercise the
pipeline end to end without cameras or a trained model.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MARKER_BGR = (255, 0, 255)


def generate_fixture(
    path: Path,
    seconds: float = 12.0,
    fps: int = 10,
    size: tuple[int, int] = (640, 360),
    marker_intervals: tuple[tuple[float, float], ...] = ((2.0, 5.0), (9.0, 10.5)),
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter could not open an mp4v writer")
    n = int(seconds * fps)
    rng = np.random.default_rng(7)
    for i in range(n):
        t = i / fps
        frame = np.full((h, w, 3), 30, dtype=np.uint8)
        frame += rng.integers(0, 6, size=frame.shape, dtype=np.uint8)  # mild sensor-like noise
        x = int((t * 40) % (w - 80))
        cv2.rectangle(frame, (x, 150), (x + 60, 300), (120, 120, 120), -1)
        cv2.rectangle(frame, (w - x - 70, 120), (w - x - 20, 280), (160, 90, 40), -1)
        cv2.putText(
            frame,
            "SYNTHETIC TEST FIXTURE - NOT REAL FOOTAGE",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(frame, f"t={t:5.1f}s", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        if any(a <= t < b for a, b in marker_intervals):
            mx = 300 + int(20 * np.sin(t * 3))
            cv2.rectangle(frame, (mx, 200), (mx + 50, 230), MARKER_BGR, -1)
        writer.write(frame)
    writer.release()
    return path
