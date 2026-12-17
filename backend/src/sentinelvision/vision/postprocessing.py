"""Model outputs -> (class_index, score, xyxy box in original pixels)."""

from __future__ import annotations

import numpy as np

from sentinelvision.vision.manifest import OutputSpec
from sentinelvision.vision.preprocessing import Transform


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    """Plain greedy NMS. boxes: [K,4] xyxy. Returns kept indices."""
    order = scores.argsort()[::-1]
    keep: list[int] = []
    areas = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        union = areas[i] + areas[order[1:]] - inter
        ious = np.where(union > 0, inter / np.maximum(union, 1e-12), 0)
        order = order[1:][ious <= iou]
    return np.asarray(keep, dtype=np.int64)


def postprocess(
    outputs: dict[str, np.ndarray], spec: OutputSpec, tr: Transform, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (labels int64 [K], scores float32 [K], boxes float32 [K,4] xyxy original pixels)."""
    if spec.format.value == "rtdetr_postprocessed":
        lab_n, box_n, sc_n = spec.names
        labels = np.asarray(outputs[lab_n])
        boxes = np.asarray(outputs[box_n], dtype=np.float32)
        scores = np.asarray(outputs[sc_n], dtype=np.float32)
        if labels.ndim != 2 or scores.ndim != 2 or boxes.ndim != 3 or boxes.shape[-1] != 4:
            raise ValueError(
                f"Unexpected rtdetr output shapes labels={labels.shape} boxes={boxes.shape} scores={scores.shape}"
            )
        labels, boxes, scores = labels[0].astype(np.int64), boxes[0], scores[0]
        # Boxes are already in original-image pixels (scaled by orig_target_sizes).
    else:
        log_n, box_n = spec.names
        logits = np.asarray(outputs[log_n], dtype=np.float32)
        pboxes = np.asarray(outputs[box_n], dtype=np.float32)
        if logits.ndim != 3 or pboxes.ndim != 3 or pboxes.shape[-1] != 4 or logits.shape[1] != pboxes.shape[1]:
            raise ValueError(f"Unexpected detr output shapes logits={logits.shape} pred_boxes={pboxes.shape}")
        logits, pboxes = logits[0], pboxes[0]
        if spec.score_activation == "sigmoid":
            probs = _sigmoid(logits)
        elif spec.score_activation == "softmax":
            probs = _softmax(logits)
            if spec.softmax_has_background:
                probs = probs[:, :-1]
        else:
            probs = logits
        labels = probs.argmax(axis=-1).astype(np.int64)
        scores = probs.max(axis=-1).astype(np.float32)
        # normalised cxcywh in model-input space -> model-input pixels -> original pixels
        in_w = tr.orig_w * tr.scale_x + 2 * tr.pad_x
        in_h = tr.orig_h * tr.scale_y + 2 * tr.pad_y
        cx, cy, bw, bh = (pboxes[:, i] for i in range(4))
        x1, y1 = (cx - bw / 2) * in_w, (cy - bh / 2) * in_h
        x2, y2 = (cx + bw / 2) * in_w, (cy + bh / 2) * in_h
        x1, y1 = tr.to_original(x1, y1)
        x2, y2 = tr.to_original(x2, y2)
        boxes = np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)

    keep = scores >= threshold
    labels, scores, boxes = labels[keep], scores[keep], boxes[keep]
    if spec.nms_iou is not None and len(scores):
        kept: list[np.ndarray] = []
        for c in np.unique(labels):
            idx = np.where(labels == c)[0]
            kept.append(idx[nms(boxes[idx], scores[idx], spec.nms_iou)])
        k = np.concatenate(kept)
        labels, scores, boxes = labels[k], scores[k], boxes[k]
    order = scores.argsort()[::-1][: spec.max_detections]
    boxes = boxes[order]
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, tr.orig_w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, tr.orig_h)
    return labels[order], scores[order], boxes
