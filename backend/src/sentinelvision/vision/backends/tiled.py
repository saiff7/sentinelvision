"""Optional tiled inference wrapper (in-house; no SAHI dependency).

Small, distant objects in wide CCTV frames shrink to a few pixels when the whole frame is resized to
the model input. ``TiledDetector`` additionally runs the wrapped detector on overlapping crops and
merges everything with class-wise NMS. Cost grows with the number of tiles (cols x rows + 1 full
frame), so it is OFF by default (SV_TILING=off) and must be benchmarked before use.
"""

from __future__ import annotations

import numpy as np

from sentinelvision.vision.base import Detector
from sentinelvision.vision.postprocessing import nms
from sentinelvision.vision.types import BoundingBox, Detection, DetectorHealth


def tile_windows(w: int, h: int, cols: int, rows: int, overlap: float) -> list[tuple[int, int, int, int]]:
    tw, th = w / (cols - (cols - 1) * overlap), h / (rows - (rows - 1) * overlap)
    sx, sy = tw * (1 - overlap), th * (1 - overlap)
    out = []
    for r in range(rows):
        for c in range(cols):
            x1, y1 = round(c * sx), round(r * sy)
            out.append((x1, y1, min(w, round(x1 + tw)), min(h, round(y1 + th))))
    return out


class TiledDetector(Detector):
    def __init__(
        self,
        base: Detector,
        cols: int = 2,
        rows: int = 1,
        overlap: float = 0.2,
        include_full_frame: bool = True,
        nms_iou: float = 0.5,
    ):
        if cols < 1 or rows < 1 or not 0 <= overlap < 0.9:
            raise ValueError("invalid tiling parameters")
        self.base = base
        self.cols, self.rows, self.overlap = cols, rows, overlap
        self.include_full_frame = include_full_frame
        self.nms_iou = nms_iou
        self.name = f"Tiled[{cols}x{rows}]({base.name})"
        self.is_simulated = base.is_simulated

    def load(self) -> None:
        self.base.load()

    def predict(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        dets: list[Detection] = list(self.base.predict(frame)) if self.include_full_frame else []
        for x1, y1, x2, y2 in tile_windows(w, h, self.cols, self.rows, self.overlap):
            for d in self.base.predict(np.ascontiguousarray(frame[y1:y2, x1:x2])):
                b = d.bounding_box
                dets.append(
                    Detection(
                        d.class_name,
                        d.confidence,
                        BoundingBox(b.x1 + x1, b.y1 + y1, b.x2 + x1, b.y2 + y1),
                        d.model_version,
                        d.inference_backend + "+tiled",
                        d.timestamp,
                        d.is_simulated,
                    )
                )
        if not dets:
            return []
        kept: list[Detection] = []
        for cls in {d.class_name for d in dets}:
            group = [d for d in dets if d.class_name == cls]
            boxes = np.array(
                [[d.bounding_box.x1, d.bounding_box.y1, d.bounding_box.x2, d.bounding_box.y2] for d in group],
                np.float32,
            )
            scores = np.array([d.confidence for d in group], np.float32)
            kept += [group[i] for i in nms(boxes, scores, self.nms_iou)]
        return sorted(kept, key=lambda d: -d.confidence)

    def health(self) -> DetectorHealth:
        h = self.base.health()
        h.message = f"{h.message or ''} [tiling {self.cols}x{self.rows}, overlap {self.overlap}]".strip()
        return h

    def close(self) -> None:
        self.base.close()

    @property
    def ready(self) -> bool:
        return self.base.ready
