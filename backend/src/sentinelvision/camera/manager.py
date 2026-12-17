"""Camera manager: owns camera workers, one per camera, never duplicated."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from sentinelvision.camera.frame_queue import FrameQueue
from sentinelvision.camera.sources.base import CameraSource, SourceError
from sentinelvision.camera.sources.file_source import FileSource, resolve_media_path
from sentinelvision.camera.sources.rtsp_source import RTSPSource
from sentinelvision.camera.sources.usb_source import USBSource, parse_index
from sentinelvision.camera.worker import CameraStatus, CameraWorker, StatusCallback, WorkerOptions
from sentinelvision.logging_config import redact

log = logging.getLogger(__name__)


@dataclass
class CameraSpec:
    id: int
    name: str
    source_type: str  # file | rtsp | usb
    uri: str
    username: str | None = field(default=None, repr=False)
    password: str | None = field(default=None, repr=False)
    sample_fps: float = 2.0
    loop_file: bool = False
    realtime: bool = True


@dataclass
class ManagerConfig:
    media_dir: Path
    queue_size: int = 2
    reconnect_initial_s: float = 1.0
    reconnect_max_s: float = 60.0
    rtsp_open_timeout_ms: int = 10000
    rtsp_read_timeout_ms: int = 10000


@dataclass
class ConnectionTestResult:
    ok: bool
    message: str
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    backend: str | None = None
    elapsed_ms: float | None = None


class CameraManager:
    def __init__(self, config: ManagerConfig, on_status: StatusCallback | None = None):
        self.config = config
        self._on_status = on_status
        self._workers: dict[int, CameraWorker] = {}
        self._specs: dict[int, CameraSpec] = {}
        self._lock = threading.RLock()
        self.frame_ready = threading.Event()  # set whenever any queue receives a frame

    # ------------------------------------------------------------ sources
    def build_source(self, spec: CameraSpec) -> CameraSource:
        st = spec.source_type
        if st == "file":
            path = resolve_media_path(self.config.media_dir, spec.uri)
            return FileSource(path, display_name=spec.uri)
        if st == "rtsp":
            return RTSPSource(
                spec.uri,
                spec.username,
                spec.password,
                self.config.rtsp_open_timeout_ms,
                self.config.rtsp_read_timeout_ms,
            )
        if st == "usb":
            return USBSource(parse_index(spec.uri))
        raise SourceError(f"Unknown source type: {st}")

    # ------------------------------------------------------------ workers
    def start(self, spec: CameraSpec, source_factory: Callable[[], CameraSource] | None = None) -> CameraWorker:
        with self._lock:
            existing = self._workers.get(spec.id)
            if existing is not None and existing.is_alive():
                return existing  # never duplicate a worker
            factory = source_factory or (lambda: self.build_source(spec))
            if source_factory is None:
                self.build_source(spec)  # validate eagerly (path, URI) so errors surface to the caller
            q = FrameQueue(self.config.queue_size, notify=self.frame_ready)
            w = CameraWorker(
                spec.id,
                factory,
                q,
                WorkerOptions(
                    sample_fps=spec.sample_fps,
                    realtime=spec.realtime,
                    loop_file=spec.loop_file,
                    reconnect_initial_s=self.config.reconnect_initial_s,
                    reconnect_max_s=self.config.reconnect_max_s,
                ),
                on_status=self._on_status,
            )
            self._workers[spec.id] = w
            self._specs[spec.id] = spec
            w.start()
            return w

    def stop(self, camera_id: int, timeout: float = 5.0) -> None:
        with self._lock:
            w = self._workers.pop(camera_id, None)
            self._specs.pop(camera_id, None)
        if w is not None:
            w.stop(timeout)
            w.queue.clear()

    def restart(self, spec: CameraSpec) -> CameraWorker:
        self.stop(spec.id)
        return self.start(spec)

    def stop_all(self, timeout: float = 5.0) -> None:
        with self._lock:
            ids = list(self._workers)
        for cid in ids:
            self.stop(cid, timeout)

    def workers(self) -> list[CameraWorker]:
        with self._lock:
            return list(self._workers.values())

    def worker(self, camera_id: int) -> CameraWorker | None:
        with self._lock:
            return self._workers.get(camera_id)

    def spec(self, camera_id: int) -> CameraSpec | None:
        with self._lock:
            return self._specs.get(camera_id)

    def status(self, camera_id: int) -> dict:
        w = self.worker(camera_id)
        if w is None:
            return {"status": CameraStatus.STOPPED.value, "error": None}
        s = w.stats
        info = s.source_info
        return {
            "status": w.status.value,
            "error": w.error,
            "frames_read": s.frames_read,
            "frames_sampled": s.frames_sampled,
            "frames_dropped": w.queue.stats.dropped,
            "queue_depth": len(w.queue),
            "queue_high_water": w.queue.stats.high_water,
            "reconnects": s.reconnects,
            "last_reconnect_s": s.last_reconnect_s,
            "measured_read_fps": s.measured_fps,
            "last_frame_at": s.last_frame_at.isoformat() if s.last_frame_at else None,
            "resolution": f"{info.width}x{info.height}" if info and info.width else None,
            "source_fps": info.fps if info else None,
            "backend": info.backend if info else None,
        }

    def snapshot_jpeg(self, camera_id: int, max_width: int = 960, quality: int = 80) -> bytes | None:
        w = self.worker(camera_id)
        frame = w.latest_frame() if w else None
        if frame is None:
            return None
        h, wd = frame.shape[:2]
        if wd > max_width:
            frame = cv2.resize(frame, (max_width, int(h * max_width / wd)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None

    # ------------------------------------------------------- connection test
    def test_connection(self, spec: CameraSpec, timeout_s: float = 15.0) -> ConnectionTestResult:
        """Open the source, read one frame, close. Runs in a helper thread with a hard timeout."""
        result: dict = {}

        def _probe() -> None:
            t0 = time.monotonic()
            src: CameraSource | None = None
            try:
                src = self.build_source(spec)
                info = src.open()
                frame: np.ndarray | None = src.read()
                elapsed = (time.monotonic() - t0) * 1000
                if frame is None:
                    result["r"] = ConnectionTestResult(False, "Opened, but no frame could be read", elapsed_ms=elapsed)
                    return
                h, w = frame.shape[:2]
                result["r"] = ConnectionTestResult(
                    True, "Connected and read one frame", w, h, info.fps, info.backend, round(elapsed, 1)
                )
            except SourceError as exc:
                result["r"] = ConnectionTestResult(False, str(exc))
            except Exception as exc:  # noqa: BLE001
                result["r"] = ConnectionTestResult(False, redact(f"Unexpected error: {type(exc).__name__}"))
            finally:
                if src is not None:
                    src.close()

        t = threading.Thread(target=_probe, name=f"camera-test-{spec.id}", daemon=True)
        t.start()
        t.join(timeout_s)
        if t.is_alive():
            return ConnectionTestResult(False, f"Timed out after {timeout_s:.0f}s")
        return result.get("r", ConnectionTestResult(False, "No result"))
