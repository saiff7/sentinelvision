"""Evaluate a SentinelVision ONNX model. Run in the APP environment (uses the runtime detector,
so the exact production preprocessing/postprocessing is what gets measured).

Frame level on a prepared COCO split:
  backend/.venv/bin/python model/evaluation/evaluate.py frames \
      --manifest model/weights/exp1/manifest.yaml --dataset datasets/processed/my-dataset --split test \
      --out model/reports/exp1

Images may carry condition tags in their COCO entry (e.g. "lighting": "night",
"distance": "far", "occlusion": "partial", "compression": "h264_low"); metrics are also
reported per tag value. "resolution" is derived automatically.

Event level on annotated videos (YAML: videos: [{path, events: [{start_s, end_s, category}]}]):
  backend/.venv/bin/python model/evaluation/evaluate.py events \
      --manifest ... --videos datasets/manifests/eval_videos.yaml --out model/reports/exp1
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "training"))
from coco_utils import CANONICAL_CLASSES, coco_to_targets, load_coco  # noqa: E402
from metrics import ImageEval, evaluate_detections, evaluate_events  # noqa: E402
from reports import write_report  # noqa: E402

CONDITION_KEYS = ("dataset", "camera", "lighting", "distance", "occlusion", "compression", "weather", "camera_angle")


def _resolution_bucket(h: int) -> str:
    return "<=480p" if h <= 480 else "<=720p" if h <= 720 else "<=1080p" if h <= 1080 else ">1080p"


def load_detector(manifest: Path, cpu: bool, threshold: float, tiling: str = "off"):
    from sentinelvision.vision.backends.onnx_runtime import ONNXRuntimeDetector
    from sentinelvision.vision.backends.tiled import TiledDetector

    det = ONNXRuntimeDetector(manifest, prefer_coreml=not cpu, score_threshold=threshold)
    if tiling != "off":
        cols, rows = (int(v) for v in tiling.split("x"))
        det = TiledDetector(det, cols, rows, 0.2)
    det.load()
    if not det.ready:
        raise SystemExit(f"Model not usable: {det.health().message}")
    return det


def _timed_predict(det, img, lat: list[float]):
    t = time.perf_counter()
    out = det.predict(img)
    lat.append((time.perf_counter() - t) * 1000)
    return out


def eval_frames(a: argparse.Namespace) -> dict:
    det = load_detector(a.manifest, a.cpu, threshold=a.min_score, tiling=a.tiling)
    lat: list[float] = []
    split_dir = a.dataset / a.split
    data = load_coco(split_dir / "annotations.json")
    targets, idx_to_name = coco_to_targets(data)
    name_to_idx = {v: k for k, v in idx_to_name.items()}
    evals: list[ImageEval] = []
    tags: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for im in data["images"]:
        img = cv2.imread(str(split_dir / "images" / im["file_name"]))
        if img is None:
            raise SystemExit(f"missing image {im['file_name']}")
        dets = _timed_predict(det, img, lat)
        gts = targets.get(im["id"], [])
        evals.append(
            ImageEval(
                pred_boxes=np.array(
                    [[d.bounding_box.x1, d.bounding_box.y1, d.bounding_box.x2, d.bounding_box.y2] for d in dets],
                    np.float32,
                ).reshape(-1, 4),
                pred_scores=np.array([d.confidence for d in dets], np.float32),
                pred_labels=np.array([name_to_idx[d.class_name] for d in dets], np.int64),
                gt_boxes=np.array([g[1] for g in gts], np.float32).reshape(-1, 4),
                gt_labels=np.array([g[0] for g in gts], np.int64),
            )
        )
        i = len(evals) - 1
        tags["resolution"][_resolution_bucket(img.shape[0])].append(i)
        for k in CONDITION_KEYS:
            if k in im:
                tags[k][str(im[k])].append(i)
    classes = dict(enumerate(CANONICAL_CLASSES))
    report = {
        "frame_metrics": evaluate_detections(evals, classes, a.threshold),
        "by_condition": {
            k: {
                v: {kk: m[kk] for kk in ("images", "mAP50", "mAP50_95")}
                for v, idxs in vals.items()
                for m in [evaluate_detections([evals[j] for j in idxs], classes, a.threshold)]
            }
            for k, vals in tags.items()
        },
        "split": a.split,
        "dataset": str(a.dataset),
        "tiling": a.tiling,
        "latency_ms_mean": round(float(np.mean(lat)), 2) if lat else None,
    }
    return report, det


def _frame_no(file_name: str) -> int | None:
    m = re.search(r"_frame_(\d+)\.", file_name)
    return int(m.group(1)) if m else None


def gt_events_from_frames(frames: list[tuple[int, set[str]]], fps: float, gap_frames: int) -> list[tuple]:
    """Runs of consecutive annotated frames per class (gaps <= gap_frames merged) -> (start_s, end_s, cls)."""
    events = []
    for cls in {c for _, cs in frames for c in cs}:
        run = None
        for n, cs in frames:
            if cls in cs:
                if run and n - run[1] <= gap_frames + 1:
                    run[1] = n
                else:
                    if run:
                        events.append((run[0] / fps, run[1] / fps, cls))
                    run = [n, n]
        if run:
            events.append((run[0] / fps, run[1] / fps, cls))
    return sorted(events)


def eval_sequences(a: argparse.Namespace) -> dict:
    """Replay annotated frame sequences (e.g. 2 fps CCTV) through the production EventEngine."""
    from sentinelvision.events.engine import EngineConfig, EventEngine

    det = load_detector(a.manifest, a.cpu, threshold=a.threshold, tiling=a.tiling)
    split_dir = a.dataset / a.split
    data = load_coco(split_dir / "annotations.json")
    targets, idx_to_name = coco_to_targets(data)
    by_session: dict[str, list[dict]] = defaultdict(list)
    for im in data["images"]:
        if fnmatch.fnmatch(im.get("session", ""), a.sessions) and _frame_no(im["file_name"]) is not None:
            by_session[im["session"]].append(im)
    cfg = EngineConfig()
    out, totals = {}, defaultdict(float)
    t0 = datetime(2000, 1, 1, tzinfo=UTC)
    lat: list[float] = []
    for sess, ims in sorted(by_session.items()):
        ims.sort(key=lambda im: _frame_no(im["file_name"]))
        engine = EventEngine(cfg)
        frames, incidents = [], {}
        for im in ims:
            n = _frame_no(im["file_name"])
            frames.append((n, {idx_to_name[c] for c, _ in targets.get(im["id"], [])}))
            img = cv2.imread(str(split_dir / "images" / im["file_name"]))
            ts = n / a.fps
            for act in engine.process(0, _timed_predict(det, img, lat), t0 + timedelta(seconds=ts), None):
                rec = incidents.setdefault(act.event_id, [ts, ts, act.detection.class_name])
                rec[1] = ts
        gt = gt_events_from_frames(frames, a.fps, a.gap_frames)
        pred = [tuple(v) for v in incidents.values()]
        span = (frames[-1][0] - frames[0][0] + 1) / a.fps
        m = evaluate_events(gt, pred, span, a.tolerance_s)
        out[sess] = m
        totals["gt"] += m["gt_events"]
        totals["pred"] += m["pred_incidents"]
        totals["gt_hit"] += 0 if m["gt_events"] == 0 else m["event_recall"] * m["gt_events"]
        totals["pred_hit"] += 0 if m["pred_incidents"] == 0 else m["event_precision"] * m["pred_incidents"]
        totals["false_alerts"] += m["false_alerts"]
        totals["seconds"] += span
    hours = totals["seconds"] / 3600
    summary = {
        "gt_events": int(totals["gt"]),
        "pred_incidents": int(totals["pred"]),
        "event_recall": totals["gt_hit"] / totals["gt"] if totals["gt"] else float("nan"),
        "event_precision": totals["pred_hit"] / totals["pred"] if totals["pred"] else float("nan"),
        "false_alerts": int(totals["false_alerts"]),
        "camera_hours": round(hours, 4),
        "false_alerts_per_camera_hour": totals["false_alerts"] / hours if hours else float("nan"),
        "note": "frame sequences replayed at --fps; spans cover annotated motion segments only",
    }
    return {
        "event_metrics": {"ALL": summary, **out},
        "engine": cfg.model_dump(),
        "fps": a.fps,
        "tiling": a.tiling,
        "latency_ms_mean": round(float(np.mean(lat)), 2) if lat else None,
    }, det


def eval_events(a: argparse.Namespace) -> dict:
    from sentinelvision.events.engine import EngineConfig, EventEngine

    det = load_detector(a.manifest, a.cpu, threshold=a.threshold, tiling=a.tiling)
    spec = yaml.safe_load(a.videos.read_text()) or {}
    cfg = EngineConfig(**(spec.get("engine") or {}))
    out = {}
    for v in spec.get("videos", []):
        path = (a.videos.parent / v["path"]).resolve()
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(fps / a.sample_fps))
        engine = EventEngine(cfg)
        t0 = datetime(2000, 1, 1, tzinfo=UTC)
        incidents: dict[str, list[float]] = {}
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if n % step == 0:
                ts_s = n / fps
                for act in engine.process(0, det.predict(frame), t0 + timedelta(seconds=ts_s), None):
                    rec = incidents.setdefault(act.event_id, [ts_s, ts_s, act.detection.class_name])
                    rec[1] = ts_s
            n += 1
        cap.release()
        gt = [(e["start_s"], e["end_s"], e["category"]) for e in v.get("events", [])]
        pred = [(s, e, c) for s, e, c in incidents.values()]
        out[v["path"]] = evaluate_events(gt, pred, n / fps, a.tolerance_s)
    return {"event_metrics": out, "engine": cfg.model_dump(), "sample_fps": a.sample_fps}, det


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("SV_CONFIG_FILE", "")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frames")
    f.add_argument("--dataset", type=Path, required=True)
    f.add_argument("--split", default="test")
    f.add_argument("--min-score", type=float, default=0.01, help="keep low scores for AP computation")
    e = sub.add_parser("events")
    e.add_argument("--videos", type=Path, required=True)
    e.add_argument("--sample-fps", type=float, default=2.0)
    e.add_argument("--tolerance-s", type=float, default=2.0)
    q = sub.add_parser("sequences")
    q.add_argument("--dataset", type=Path, required=True)
    q.add_argument("--split", default="test")
    q.add_argument("--sessions", default="*", help="glob over session names, e.g. 'cctv_mock:*'")
    q.add_argument("--fps", type=float, default=2.0)
    q.add_argument("--gap-frames", type=int, default=2)
    q.add_argument("--tolerance-s", type=float, default=2.0)
    for p in (f, e, q):
        p.add_argument("--tiling", default="off", help="off or CxR, e.g. 2x1")
        p.add_argument("--stem", help="report file name stem")
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--threshold", type=float, default=0.5, help="operating score threshold")
        p.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    report, det = {"frames": eval_frames, "events": eval_events, "sequences": eval_sequences}[a.cmd](a)
    h = det.health()
    report.update(
        {
            "model": f"{h.model_name} {h.model_version}",
            "validation_status": h.validation_status,
            "providers": h.active_providers,
            "created_at": datetime.now(UTC).isoformat(),
        }
    )
    jp, mp = write_report(report, a.out, stem=a.stem or f"evaluation_{a.cmd}")
    print(json.dumps({"json": str(jp), "markdown": str(mp)}))
    if h.validation_status == "smoke_test_untrained":
        print("NOTE: smoke-test model - these numbers are meaningless for detection quality.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
