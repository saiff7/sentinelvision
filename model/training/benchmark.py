"""Benchmark a model manifest and the camera pipeline on THIS machine. Run in the APP env:

  backend/.venv/bin/python model/training/benchmark.py model --manifest model/manifest.yaml --iters 100
  backend/.venv/bin/python model/training/benchmark.py pipeline --video data/media/x.mp4 --streams 1 2 4 8

``model``: per-provider latency (p50/p95/mean), FPS, process CPU%, RSS, and - with --profile -
the number of graph nodes ONNX Runtime actually executed on each execution provider.
``pipeline``: N simultaneous file streams through the shared scheduler with a given detector;
reports processed FPS, drops, backlog. Results are printed as JSON; nothing is estimated.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np


def _rss_mb() -> float:
    # ru_maxrss is bytes on macOS, kilobytes on Linux.
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024 * 1024) if platform.system() == "Darwin" else r / 1024, 1)


def _pct(v: list[float], p: float) -> float:
    return round(float(np.percentile(np.asarray(v), p)), 2)


def bench_model(
    manifest: Path, providers: list[str], iters: int, warmup: int, profile: bool, frame_size: tuple[int, int]
) -> list[dict]:
    from sentinelvision.vision.backends.onnx_runtime import ONNXRuntimeDetector

    results = []
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (frame_size[1], frame_size[0], 3), dtype=np.uint8)
    for prov in providers:
        det = ONNXRuntimeDetector(manifest, prefer_coreml=(prov == "coreml"))
        t_load = time.perf_counter()
        det.load()
        load_s = time.perf_counter() - t_load
        h = det.health()
        if h.state.value != "ready":
            results.append({"provider_request": prov, "error": h.message})
            continue
        for _ in range(warmup):
            det.predict(frame)
        lat = []
        c0, w0 = time.process_time(), time.perf_counter()
        for _ in range(iters):
            t = time.perf_counter()
            det.predict(frame)
            lat.append((time.perf_counter() - t) * 1000)
        wall = time.perf_counter() - w0
        cpu = time.process_time() - c0
        r = {
            "provider_request": prov,
            "active_providers": h.active_providers,
            "model": f"{h.model_name} {h.model_version}",
            "validation_status": h.validation_status,
            "frame": f"{frame_size[0]}x{frame_size[1]}",
            "iters": iters,
            "session_load_s": round(load_s, 2),
            "latency_ms_p50": _pct(lat, 50),
            "latency_ms_p95": _pct(lat, 95),
            "latency_ms_mean": round(statistics.fmean(lat), 2),
            "fps_single_stream": round(iters / wall, 2),
            "process_cpu_percent": round(100 * cpu / wall, 1),
            "peak_rss_mb": _rss_mb(),
            "note": "end-to-end predict(): preprocessing + inference + postprocessing",
        }
        if profile:
            r["node_providers"] = profile_nodes(det.manifest_path, prov == "coreml", frame)
        det.close()
        results.append(r)
    return results


def profile_nodes(manifest: Path, coreml: bool, frame: np.ndarray) -> dict:
    """Run once with ORT profiling and count executed nodes per provider."""
    import onnxruntime as ort
    from sentinelvision.vision import providers as prov
    from sentinelvision.vision.manifest import load_manifest
    from sentinelvision.vision.preprocessing import preprocess

    lm = load_manifest(manifest)
    so = ort.SessionOptions()
    so.enable_profiling = True
    so.profile_file_prefix = str(Path(tempfile.mkdtemp()) / "ort_profile")
    sess = ort.InferenceSession(str(lm.weights_path), so, providers=prov.select_providers(coreml))
    x, _ = preprocess(frame, lm.manifest.input)
    feed = {lm.manifest.input.name: x}
    if lm.manifest.input.orig_size_input:
        feed[lm.manifest.input.orig_size_input] = np.array([[frame.shape[1], frame.shape[0]]], np.int64)
    sess.run(None, feed)
    events = json.loads(Path(sess.end_profiling()).read_text())
    counts = Counter(
        e["args"].get("provider", "?")
        for e in events
        if e.get("cat") == "Node" and e.get("name", "").endswith("_kernel_time")
    )
    return dict(counts)


def bench_pipeline(
    video: Path, streams: list[int], seconds: float, sample_fps: float, detector: str, manifest: Path | None
) -> list[dict]:
    from sentinelvision.camera.manager import CameraManager, CameraSpec, ManagerConfig
    from sentinelvision.vision.backends.mock import MockDetector
    from sentinelvision.vision.backends.onnx_runtime import ONNXRuntimeDetector
    from sentinelvision.vision.scheduler import InferenceScheduler

    if detector == "mock":
        det = MockDetector()
    else:
        det = ONNXRuntimeDetector(manifest, prefer_coreml=(detector == "onnx-coreml"))
    det.load()
    out = []
    for n in streams:
        mgr = CameraManager(ManagerConfig(media_dir=video.parent.resolve(), queue_size=2))
        sched = InferenceScheduler(mgr, lambda: det, lambda f, d: None)
        sched.start()
        for i in range(n):
            mgr.start(CameraSpec(i + 1, f"s{i}", "file", video.name, sample_fps=sample_fps, loop_file=True))
        c0, w0 = time.process_time(), time.perf_counter()
        time.sleep(seconds)
        wall = time.perf_counter() - w0
        cpu = time.process_time() - c0
        snap = sched.snapshot()
        sampled = sum(w.stats.frames_sampled for w in mgr.workers())
        backlog = max(snap["queue_backlog"], 0)
        mgr.stop_all()
        sched.stop()
        out.append(
            {
                "detector": detector,
                "streams": n,
                "sample_fps_per_stream": sample_fps,
                "requested_inference_fps": n * sample_fps,
                "processed_fps": round(snap["frames_processed"] / wall, 2),
                "frames_sampled": sampled,
                "frames_processed": snap["frames_processed"],
                "frames_dropped": snap["frames_dropped_total"],
                "queue_backlog_at_end": backlog,
                "latency_ms_p50": snap["latency_ms_p50"],
                "latency_ms_p95": snap["latency_ms_p95"],
                "process_cpu_percent": round(100 * cpu / wall, 1),
                "peak_rss_mb": _rss_mb(),
                "threads": threading.active_count(),
            }
        )
    det.close()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model")
    m.add_argument("--manifest", type=Path, required=True)
    m.add_argument("--providers", nargs="+", default=["cpu", "coreml"], choices=["cpu", "coreml"])
    m.add_argument("--iters", type=int, default=50)
    m.add_argument("--warmup", type=int, default=5)
    m.add_argument("--profile", action="store_true")
    m.add_argument("--frame", default="1920x1080")
    p = sub.add_parser("pipeline")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--streams", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--sample-fps", type=float, default=2.0)
    p.add_argument("--detector", choices=["mock", "onnx-cpu", "onnx-coreml"], default="mock")
    p.add_argument("--manifest", type=Path)
    a = ap.parse_args(argv)
    os.environ.setdefault("SV_CONFIG_FILE", "")
    info = {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    if a.cmd == "model":
        w, h = (int(v) for v in a.frame.split("x"))
        res = bench_model(a.manifest, a.providers, a.iters, a.warmup, a.profile, (w, h))
    else:
        res = bench_pipeline(a.video, a.streams, a.seconds, a.sample_fps, a.detector, a.manifest)
    print(json.dumps({"system": info, "results": res}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
