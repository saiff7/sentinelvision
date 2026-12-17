import logging
import socket
import time

import numpy as np
import pytest

from conftest import wait_for
from sentinelvision.camera.frame_queue import FrameQueue
from sentinelvision.camera.manager import CameraManager, CameraSpec, ManagerConfig
from sentinelvision.camera.sources.base import CameraSource, SourceError, SourceInfo
from sentinelvision.camera.sources.file_source import FileSource, resolve_media_path
from sentinelvision.camera.sources.rtsp_source import RTSPSource, build_url, split_credentials
from sentinelvision.camera.worker import CameraStatus, CameraWorker, WorkerOptions
from sentinelvision.logging_config import RedactingFilter, redact, register_secret


# ------------------------------------------------------------------ helpers
class FlakySource(CameraSource):
    """Fails to open ``fail_opens`` times, then yields ``frames`` frames, then 'loses' the stream."""

    is_live = True
    opens = 0

    def __init__(self, state: dict):
        self.state = state
        self.n = 0

    def open(self) -> SourceInfo:
        self.state["opens"] += 1
        if self.state["opens"] <= self.state["fail_opens"]:
            raise SourceError("connection refused rtsp://user:hunter2pw@10.0.0.9/stream")
        self.n = 0
        return SourceInfo(4, 4, 25.0, "fake")

    def read(self):
        self.n += 1
        if self.n > self.state["frames"]:
            return None
        time.sleep(0.005)
        return np.zeros((4, 4, 3), np.uint8)

    def close(self):
        pass

    def describe(self):
        return "fake"


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


# ------------------------------------------------------------------- tests
def test_file_source_reads_fixture(fixture_video):
    src = FileSource(fixture_video)
    info = src.open()
    assert info.backend == "FFMPEG" and info.width == 640 and info.height == 360
    assert src.read().shape == (360, 640, 3)
    src.close()


def test_media_path_traversal_rejected(tmp_path):
    (tmp_path / "media").mkdir()
    with pytest.raises(SourceError):
        resolve_media_path(tmp_path / "media", "../secret.mp4")
    with pytest.raises(SourceError):
        resolve_media_path(tmp_path / "media", "/etc/passwd")
    with pytest.raises(SourceError):
        resolve_media_path(tmp_path / "media", "clip.txt")
    assert resolve_media_path(tmp_path / "media", "sub/clip.mp4").name == "clip.mp4"


def test_rtsp_credentials_split_and_rebuild():
    clean, u, p = split_credentials("rtsp://admin:p%40ss:w0rd@192.168.1.20:554/Streaming/Channels/101")
    assert clean == "rtsp://192.168.1.20:554/Streaming/Channels/101"
    assert (u, p) == ("admin", "p@ss:w0rd")
    url = build_url(clean, u, p)
    assert split_credentials(url)[1:] == ("admin", "p@ss:w0rd")
    with pytest.raises(SourceError):
        split_credentials("http://cam/stream")


def test_redaction():
    register_secret("Sup3rSecretValue")
    msg = redact("open rtsp://bob:pw123@cam.local/live failed; pw Sup3rSecretValue")
    assert "pw123" not in msg and "bob" not in msg and "Sup3rSecretValue" not in msg
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "url %s", ("rtsp://a:b@h/x",), None)
    RedactingFilter().filter(rec)
    assert "a:b@" not in rec.getMessage()


def test_rtsp_unreachable_fails_fast_without_leaking_credentials():
    port = free_port()  # nothing listens here
    src = RTSPSource(f"rtsp://127.0.0.1:{port}/live", "operator", "Xy9-very-secret", 1500, 1500)
    t0 = time.monotonic()
    with pytest.raises(SourceError) as ei:
        src.open()
    assert time.monotonic() - t0 < 10
    assert "Xy9-very-secret" not in str(ei.value) and "operator" not in str(ei.value)
    assert src.describe() == f"rtsp:rtsp://127.0.0.1:{port}/live"


def test_worker_reconnects_with_backoff_and_redacts_errors():
    state = {"opens": 0, "fail_opens": 3, "frames": 20}
    statuses: list = []
    q = FrameQueue(2)
    w = CameraWorker(
        1,
        lambda: FlakySource(state),
        q,
        WorkerOptions(sample_fps=1000, reconnect_initial_s=0.02, reconnect_max_s=0.05),
        on_status=lambda cid, s, e: statuses.append((s, e)),
    )
    w.start()
    assert wait_for(lambda: w.stats.reconnects >= 1 and w.stats.frames_read > 0, 5)
    w.stop()
    assert state["opens"] >= 4
    assert CameraStatus.RECONNECTING in [s for s, _ in statuses]
    assert CameraStatus.ONLINE in [s for s, _ in statuses]
    errors = " ".join(e for _, e in statuses if e)
    assert "hunter2pw" not in errors and "user:" not in errors
    assert w.stats.last_reconnect_s is not None
    assert len(q) <= 2  # bounded under a fast producer and no consumer
    assert w.status == CameraStatus.STOPPED


def test_file_worker_completes_and_samples(fixture_video):
    q = FrameQueue(1000)
    w = CameraWorker(7, lambda: FileSource(fixture_video), q, WorkerOptions(sample_fps=2, realtime=False))
    w.start()
    w.join(10)
    assert w.status == CameraStatus.COMPLETED
    assert w.stats.frames_read == 60  # 6 s at 10 fps
    assert 11 <= len(q) <= 13  # ~2 samples per media second


def test_file_worker_missing_file_is_error(tmp_path):
    w = CameraWorker(1, lambda: FileSource(tmp_path / "x.mp4"), FrameQueue(2), WorkerOptions())
    w.start()
    w.join(5)
    assert w.status == CameraStatus.ERROR and "not found" in w.error


def test_manager_no_duplicate_workers_and_clean_stop(tmp_path):
    state = {"opens": 0, "fail_opens": 0, "frames": 10**9}
    m = CameraManager(ManagerConfig(media_dir=tmp_path))
    spec = CameraSpec(1, "c", "rtsp", "rtsp://127.0.0.1/x")
    w1 = m.start(spec, source_factory=lambda: FlakySource(state))
    w2 = m.start(spec, source_factory=lambda: FlakySource(state))
    assert w1 is w2 and len(m.workers()) == 1
    assert wait_for(lambda: w1.status == CameraStatus.ONLINE and w1.latest_frame() is not None, 3)
    assert m.snapshot_jpeg(1)[:2] == b"\xff\xd8"
    m.stop_all()
    assert not w1.is_alive() and m.workers() == []


def test_manager_connection_test_on_fixture(tmp_path, fixture_video):
    import shutil

    shutil.copy(fixture_video, tmp_path / "f.mp4")
    m = CameraManager(ManagerConfig(media_dir=tmp_path))
    r = m.test_connection(CameraSpec(1, "c", "file", "f.mp4"))
    assert r.ok and r.width == 640 and r.backend == "FFMPEG"
    r2 = m.test_connection(CameraSpec(2, "c", "file", "../f.mp4"))
    assert not r2.ok and "media directory" in r2.message
