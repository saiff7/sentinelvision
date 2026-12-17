"""Shared inference scheduler: one detector instance serves every camera.

A single thread round-robins over camera frame queues, so the model is loaded once and
cameras cannot starve each other. Latency statistics are measured, not estimated.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from sentinelvision.camera.frame_queue import Frame
from sentinelvision.camera.manager import CameraManager
from sentinelvision.vision.base import Detector, DetectorUnavailableError
from sentinelvision.vision.types import Detection

log = logging.getLogger(__name__)

FrameHandler = Callable[[Frame, list[Detection]], None]


@dataclass
class SchedulerStats:
    frames_processed: int = 0
    frames_skipped_no_model: int = 0
    errors: int = 0
    started_at: float | None = None


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values), pct))


class InferenceScheduler(threading.Thread):
    def __init__(self, manager: CameraManager, detector_getter: Callable[[], Detector], handler: FrameHandler):
        super().__init__(name="inference-scheduler", daemon=True)
        self.manager = manager
        self._detector_getter = detector_getter
        self._handler = handler
        self._stop_evt = threading.Event()
        self.stats = SchedulerStats()
        self._latencies: deque[float] = deque(maxlen=1000)
        self._done_times: deque[float] = deque(maxlen=1000)
        self._per_camera: dict[int, int] = {}
        self._rr = 0

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_evt.set()
        self.manager.frame_ready.set()
        if self.is_alive():
            self.join(timeout)

    def _next_frame(self) -> Frame | None:
        workers = self.manager.workers()
        if not workers:
            return None
        n = len(workers)
        for i in range(n):
            w = workers[(self._rr + i) % n]
            f = w.queue.get_nowait()
            if f is not None:
                self._rr = (self._rr + i + 1) % n
                return f
        return None

    def run(self) -> None:
        self.stats.started_at = time.monotonic()
        while not self._stop_evt.is_set():
            frame = self._next_frame()
            if frame is None:
                self.manager.frame_ready.wait(0.25)
                self.manager.frame_ready.clear()
                continue
            self.process(frame)

    def process(self, frame: Frame) -> list[Detection]:
        det = self._detector_getter()
        if not det.ready:
            self.stats.frames_skipped_no_model += 1
            return []
        t0 = time.perf_counter()
        try:
            dets = det.predict(frame.image)
        except DetectorUnavailableError:
            self.stats.frames_skipped_no_model += 1
            return []
        except Exception:  # noqa: BLE001 - keep the scheduler alive
            self.stats.errors += 1
            log.exception("Inference failed on camera %s", frame.camera_id)
            return []
        dt = (time.perf_counter() - t0) * 1000
        self._latencies.append(dt)
        self._done_times.append(time.monotonic())
        self.stats.frames_processed += 1
        self._per_camera[frame.camera_id] = self._per_camera.get(frame.camera_id, 0) + 1
        try:
            self._handler(frame, dets)
        except Exception:  # noqa: BLE001
            self.stats.errors += 1
            log.exception("Frame handler failed on camera %s", frame.camera_id)
        return dets

    def snapshot(self) -> dict:
        lat = list(self._latencies)
        done = list(self._done_times)
        fps = None
        if len(done) >= 2 and done[-1] > done[0]:
            recent = [t for t in done if t >= done[-1] - 10]
            if len(recent) >= 2 and recent[-1] > recent[0]:
                fps = round((len(recent) - 1) / (recent[-1] - recent[0]), 2)
        backlog = sum(len(w.queue) for w in self.manager.workers())
        dropped = sum(w.queue.stats.dropped for w in self.manager.workers())
        return {
            "running": self.is_alive(),
            "frames_processed": self.stats.frames_processed,
            "frames_skipped_no_model": self.stats.frames_skipped_no_model,
            "errors": self.stats.errors,
            "latency_ms_p50": round(percentile(lat, 50), 2) if lat else None,
            "latency_ms_p95": round(percentile(lat, 95), 2) if lat else None,
            "latency_samples": len(lat),
            "inference_fps_10s": fps,
            "queue_backlog": backlog,
            "frames_dropped_total": dropped,
            "per_camera_processed": dict(self._per_camera),
        }
