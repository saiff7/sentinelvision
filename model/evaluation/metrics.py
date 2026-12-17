"""Detection and event-level metrics (numpy only).

Frame level: COCO-style AP with 101-point interpolation at IoU 0.50 and averaged over
IoU 0.50:0.05:0.95, plus precision/recall/F1 at an operating score threshold.
Event level: ground-truth event intervals vs. predicted incidents per video; event recall,
event precision and false alerts per camera-hour.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.951, 0.05), 2)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: [N,4], b: [M,4] xyxy -> [N,M]."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def _match_image(pred_boxes, pred_scores, gt_boxes, iou_thr):
    """Greedy, score-ordered one-to-one matching. Returns tp flags for preds (in score order) + order."""
    order = np.argsort(-pred_scores, kind="stable")
    tp = np.zeros(len(order), bool)
    if len(gt_boxes) == 0 or len(order) == 0:
        return tp, order
    ious = iou_matrix(pred_boxes[order], gt_boxes)
    used = np.zeros(len(gt_boxes), bool)
    for i in range(len(order)):
        cand = np.where(~used & (ious[i] >= iou_thr))[0]
        if len(cand):
            j = cand[np.argmax(ious[i, cand])]
            used[j] = True
            tp[i] = True
    return tp, order


def average_precision(tp: np.ndarray, scores: np.ndarray, n_gt: int) -> float:
    """COCO 101-point interpolated AP. Returns nan when there is no ground truth."""
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(np.float64)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    for i in range(len(precision) - 2, -1, -1):  # make precision monotonically decreasing
        precision[i] = max(precision[i], precision[i + 1])
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rs, side="left")
    return float(np.mean([precision[k] if k < len(precision) else 0.0 for k in idx]))


@dataclass
class ImageEval:
    pred_boxes: np.ndarray  # [K,4]
    pred_scores: np.ndarray  # [K]
    pred_labels: np.ndarray  # [K]
    gt_boxes: np.ndarray  # [G,4]
    gt_labels: np.ndarray  # [G]


def evaluate_detections(images: list[ImageEval], classes: dict[int, str], score_threshold: float = 0.5) -> dict:
    per_class: dict[str, dict] = {}
    for c, name in classes.items():
        n_gt = int(sum((im.gt_labels == c).sum() for im in images))
        aps = []
        for thr in IOU_THRESHOLDS:
            all_tp, all_sc = [], []
            for im in images:
                pm, gm = im.pred_labels == c, im.gt_labels == c
                tp, order = _match_image(im.pred_boxes[pm], im.pred_scores[pm], im.gt_boxes[gm], thr)
                all_tp.append(tp)
                all_sc.append(im.pred_scores[pm][order])
            tp = np.concatenate(all_tp) if all_tp else np.zeros(0, bool)
            sc = np.concatenate(all_sc) if all_sc else np.zeros(0)
            aps.append(average_precision(tp, sc, n_gt))
        # operating point at IoU 0.5
        tp_n = fp_n = 0
        for im in images:
            pm = (im.pred_labels == c) & (im.pred_scores >= score_threshold)
            tp, _ = _match_image(im.pred_boxes[pm], im.pred_scores[pm], im.gt_boxes[im.gt_labels == c], 0.5)
            tp_n += int(tp.sum())
            fp_n += int((~tp).sum())
        prec = tp_n / (tp_n + fp_n) if tp_n + fp_n else float("nan")
        rec = tp_n / n_gt if n_gt else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (prec == prec and rec == rec and prec + rec > 0) else float("nan")
        per_class[name] = {
            "gt_instances": n_gt,
            "AP50": aps[0],
            "AP50_95": float(np.nanmean(aps)) if n_gt else float("nan"),
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "tp": tp_n,
            "fp": fp_n,
            "fn": n_gt - tp_n,
        }
    valid = [v for v in per_class.values() if v["gt_instances"] > 0]
    return {
        "score_threshold": score_threshold,
        "images": len(images),
        "mAP50": float(np.mean([v["AP50"] for v in valid])) if valid else float("nan"),
        "mAP50_95": float(np.mean([v["AP50_95"] for v in valid])) if valid else float("nan"),
        "per_class": per_class,
    }


def evaluate_events(
    gt: list[tuple[float, float, str]],
    pred: list[tuple[float, float, str]],
    video_seconds: float,
    tolerance_s: float = 2.0,
) -> dict:
    """gt/pred: (start_s, end_s, category) for ONE camera/video."""

    def overlaps(a, b):
        return a[2] == b[2] and a[0] <= b[1] + tolerance_s and b[0] <= a[1] + tolerance_s

    gt_hit = [any(overlaps(g, p) for p in pred) for g in gt]
    pred_hit = [any(overlaps(p, g) for g in gt) for p in pred]
    hours = video_seconds / 3600.0
    false_alerts = sum(1 for h in pred_hit if not h)
    latency = []
    for g in gt:
        starts = [p[0] - g[0] for p in pred if overlaps(g, p)]
        if starts:
            latency.append(max(0.0, min(starts)))
    return {
        "gt_events": len(gt),
        "pred_incidents": len(pred),
        "event_recall": sum(gt_hit) / len(gt) if gt else float("nan"),
        "event_precision": sum(pred_hit) / len(pred) if pred else float("nan"),
        "false_alerts": false_alerts,
        "camera_hours": round(hours, 4),
        "false_alerts_per_camera_hour": false_alerts / hours if hours > 0 else float("nan"),
        "median_time_to_alert_s": float(np.median(latency)) if latency else float("nan"),
    }
