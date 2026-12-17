"""One thread per camera: read frames, sample, push into a bounded queue, reconnect on failure."""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

import numpy as np

from sentinelvision.camera.frame_queue import Frame, FrameQueue
from sentinelvision.camera.sources.base import CameraSource, SourceError, SourceInfo
from sentinelvision.logging_config import redact

log = logging.getLogger(__name__)


class CameraStatus(StrEnum):
    STOPPED = "stopped"
    CONNECTING = "connecting"
    ONLINE = "online"
    RECONNECTING = "reconnecting"
    COMPLETED = "completed"  # file source reached the end
    ERROR = "error"


@dataclass
class WorkerOptions:
    sample_fps: float = 2.0
    realtime: bool = True  # pace file playback at its native frame rate
    loop_file: bool = False
    reconnect_initial_s: float = 1.0
    reconnect_max_s: float = 60.0
    max_consecutive_read_failures: int = 1


@dataclass
class WorkerStats:
    frames_read: int = 0
    frames_sampled: int = 0
    reconnects: int = 0
    last_reconnect_s: float | None = None  # time from loss to reopen
    connected_at: datetime | None = None
    last_frame_at: datetime | None = None
    source_info: SourceInfo | None = None
    measured_fps: float | None = None
    _fps_window: list[float] = field(default_factory=list)


StatusCallback = Callable[[int, CameraStatus, str | None], None]


class CameraWorker(threading.Thread):
    def __init__(
        self,
        camera_id: int,
        source_factory: Callable[[], CameraSource],
        queue: FrameQueue,
        options: WorkerOptions,
        on_status: StatusCallback | None = None,
        sleep: Callable[[float], None] | None = None,
    ):
        super().__init__(name=f"camera-{camera_id}", daemon=True)
        self.camera_id = camera_id
        self._factory = source_factory
        self.queue = queue
        self.opts = options
        self._on_status = on_status
        self._stop_evt = threading.Event()
        self.status = CameraStatus.STOPPED
        self.error: str | None = None
        self.stats = WorkerStats()
        self._latest: np.ndarray | None = None
        self._latest_lock = threading.Lock()
        self._seq = 0
        self._source: CameraSource | None = None

    # ----------------------------------------------------------------- API
    def stop(self, timeout: float = 5.0) -> None:
        self._stop_evt.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)

    @property
    def stopping(self) -> bool:
        return self._stop_evt.is_set()

    def latest_frame(self) -> np.ndarray | None:
        with self._latest_lock:
            return None if self._latest is None else self._latest

    # ------------------------------------------------------------- internal
    def _set_status(self, status: CameraStatus, error: str | None = None) -> None:
        error = redact(error) if error else None
        if status == self.status and error == self.error:
            return
        self.status, self.error = status, error
        if self._on_status:
            try:
                self._on_status(self.camera_id, status, error)
            except Exception:  # noqa: BLE001 - status callbacks must not kill the worker
                log.exception("status callback failed")

    def _wait(self, seconds: float) -> bool:
        """Sleep unless stopped. Returns True if stop requested."""
        return self._stop_evt.wait(seconds)

    def run(self) -> None:
        backoff = self.opts.reconnect_initial_s
        lost_at: float | None = None
        try:
            while not self._stop_evt.is_set():
                self._set_status(CameraStatus.CONNECTING if lost_at is None else CameraStatus.RECONNECTING, self.error)
                source = self._factory()
                self._source = source
                try:
                    info = source.open()
                except SourceError as exc:
                    source.close()
                    if not source.is_live:
                        self._set_status(CameraStatus.ERROR, str(exc))
                        return
                    lost_at = lost_at or time.monotonic()
                    self._set_status(CameraStatus.RECONNECTING, str(exc))
                    delay = backoff * (0.8 + 0.4 * random.random())  # noqa: S311 - jitter, not crypto
                    if self._wait(delay):
                        return
                    backoff = min(backoff * 2, self.opts.reconnect_max_s)
                    continue

                if lost_at is not None:
                    self.stats.reconnects += 1
                    self.stats.last_reconnect_s = round(time.monotonic() - lost_at, 3)
                lost_at = None
                backoff = self.opts.reconnect_initial_s
                self.stats.source_info = info
                self.stats.connected_at = datetime.now(UTC)
                self._set_status(CameraStatus.ONLINE, None)

                ended = self._read_loop(source, info)
                source.close()
                if self._stop_evt.is_set():
                    return
                if ended == "eof":
                    if self.opts.loop_file:
                        continue
                    self._set_status(CameraStatus.COMPLETED, None)
                    return
                # live stream lost
                lost_at = time.monotonic()
                self._set_status(CameraStatus.RECONNECTING, "Stream lost; reconnecting")
        finally:
            if self._source is not None:
                self._source.close()
            if self.status not in (CameraStatus.COMPLETED, CameraStatus.ERROR):
                self._set_status(CameraStatus.STOPPED, None)

    def _read_loop(self, source: CameraSource, info: SourceInfo) -> str:
        interval = 1.0 / self.opts.sample_fps if self.opts.sample_fps > 0 else 0.0
        next_sample_t: float | None = None
        file_fps = info.fps if (not source.is_live and info.fps and info.fps > 0) else None
        t0_wall = time.monotonic()
        t0_media: float | None = None
        failures = 0
        while not self._stop_evt.is_set():
            frame = source.read()
            if frame is None:
                if not source.is_live:
                    return "eof"
                failures += 1
                if failures >= self.opts.max_consecutive_read_failures:
                    return "lost"
                continue
            failures = 0
            now_wall = time.monotonic()
            self.stats.frames_read += 1
            self.stats.last_frame_at = datetime.now(UTC)
            win = self.stats._fps_window
            win.append(now_wall)
            if len(win) > 30:
                del win[0]
            if len(win) >= 2 and win[-1] > win[0]:
                self.stats.measured_fps = round((len(win) - 1) / (win[-1] - win[0]), 2)
            with self._latest_lock:
                self._latest = frame

            # Timeline: media time for files, wall clock for live sources.
            if source.is_live:
                t = now_wall
                pos = None
            else:
                pos = source.position_ms()
                t = (pos / 1000.0) if pos is not None else self.stats.frames_read / (file_fps or 25.0)
                if self.opts.realtime:
                    if t0_media is None:
                        t0_media = t
                    ahead = (t - t0_media) - (now_wall - t0_wall)
                    if ahead > 0 and self._wait(ahead):
                        return "stopped"

            if next_sample_t is None or t >= next_sample_t:
                next_sample_t = t + interval
                self._seq += 1
                self.stats.frames_sampled += 1
                self.queue.put(
                    Frame(self.camera_id, frame, datetime.now(UTC), self._seq, pos),
                    block=not source.is_live and not self.opts.realtime,
                    stop=self._stop_evt,
                )
        return "stopped"
