"""Shared fixtures. Tests never touch the real data directory, a physical camera,
or a real firearm model. Simulated detections come from the DEMO MockDetector and a
generated synthetic video."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

os.environ["SV_CONFIG_FILE"] = ""  # ignore configs/default.yaml during tests

from fastapi.testclient import TestClient  # noqa: E402

from sentinelvision.config import DetectorMode, Settings  # noqa: E402
from sentinelvision.devtools.fixture import generate_fixture  # noqa: E402
from sentinelvision.main import create_app  # noqa: E402
from sentinelvision.vision.backends.mock import MockDetector  # noqa: E402

ADMIN_PW = "correct-horse-battery-1"
CSRF = {"X-Requested-With": "sentinelvision"}


@pytest.fixture(scope="session")
def fixture_video(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("media") / "synthetic_fixture.mp4"
    return generate_fixture(p, seconds=6.0, fps=10, marker_intervals=((1.0, 3.0),))


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(
        data_dir=tmp_path / "data",
        configs_dir=tmp_path / "no-configs",
        detector=DetectorMode.MOCK,
        model_manifest=tmp_path / "missing" / "manifest.yaml",
        start_cameras_on_boot=False,
        reconnect_initial_s=0.05,
        reconnect_max_s=0.2,
        rtsp_open_timeout_ms=1500,
        rtsp_read_timeout_ms=1500,
        log_level="WARNING",
    )
    s.ensure_dirs()
    return s


@pytest.fixture
def make_client(settings: Settings) -> Iterator[Callable[..., TestClient]]:
    clients: list[TestClient] = []

    def _make(detector=None, **overrides) -> TestClient:
        s = settings.model_copy(update=overrides) if overrides else settings
        app = create_app(s, detector=detector if detector is not None else MockDetector())
        c = TestClient(app)
        c.__enter__()
        clients.append(c)
        return c

    yield _make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(make_client) -> TestClient:
    return make_client()


def setup_admin(client: TestClient, username: str = "admin", password: str = ADMIN_PW) -> dict:
    r = client.post("/api/auth/setup", json={"username": username, "password": password}, headers=CSRF)
    assert r.status_code == 201, r.text
    return r.json()


def login(client: TestClient, username: str, password: str) -> None:
    r = client.post("/api/auth/login", json={"username": username, "password": password}, headers=CSRF)
    assert r.status_code == 200, r.text


@pytest.fixture
def admin_client(client: TestClient) -> TestClient:
    setup_admin(client)
    return client


def wait_for(pred: Callable[[], bool], timeout: float = 15.0, interval: float = 0.05) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(interval)
    return False


@pytest.fixture
def media_file(settings: Settings, fixture_video: Path) -> str:
    """Copy the synthetic fixture into the configured media dir; return its relative name."""
    import shutil

    dest = settings.resolved_media_dir / "synthetic_fixture.mp4"
    shutil.copy(fixture_video, dest)
    return "synthetic_fixture.mp4"
