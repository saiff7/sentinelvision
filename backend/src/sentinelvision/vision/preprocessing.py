"""Frame -> model input tensor, driven entirely by the manifest InputSpec."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from sentinelvision.vision.manifest import InputSpec


@dataclass(frozen=True)
class Transform:
    """Maps model-input pixel coordinates back to original-frame pixels."""

    scale_x: float
    scale_y: float
    pad_x: float
    pad_y: float
    orig_w: int
    orig_h: int

    def to_original(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (x - self.pad_x) / self.scale_x, (y - self.pad_y) / self.scale_y


def preprocess(frame_bgr: np.ndarray, spec: InputSpec) -> tuple[np.ndarray, Transform]:
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
        raise ValueError(f"Expected HxWx3 uint8 BGR frame, got shape={frame_bgr.shape} dtype={frame_bgr.dtype}")
    h, w = frame_bgr.shape[:2]
    th, tw = spec.height, spec.width
    if spec.resize == "stretch":
        img = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_LINEAR)
        tr = Transform(tw / w, th / h, 0.0, 0.0, w, h)
    else:
        r = min(tw / w, th / h)
        nw, nh = round(w * r), round(h * r)
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        img = np.full((th, tw, 3), spec.letterbox_fill, dtype=np.uint8)
        px, py = (tw - nw) // 2, (th - nh) // 2
        img[py : py + nh, px : px + nw] = resized
        tr = Transform(r, r, float(px), float(py), w, h)
    if spec.color_order == "RGB":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = img.astype(np.float32) * np.float32(spec.scale)
    mean = np.asarray(spec.mean, dtype=np.float32)
    std = np.asarray(spec.std, dtype=np.float32)
    x = (x - mean) / std
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])  # NCHW
    return x, tr
