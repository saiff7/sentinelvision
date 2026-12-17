"""Runs the real ASGI server (uvicorn) in a subprocess and exercises HTTP + SSE over TCP."""

import json
import os
import shutil
import socket
import subprocess
import sys
import time

import httpx
import pytest

from conftest import ADMIN_PW, CSRF


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def server(tmp_path, fixture_video):
    port = _port()
    data = tmp_path / "data"
    (data / "media").mkdir(parents=True)
    shutil.copy(fixture_video, data / "media" / "fx.mp4")
    env = {
        **os.environ,
        "SV_DATA_DIR": str(data),
        "SV_DETECTOR": "mock",
        "SV_CONFIG_FILE": "",
        "SV_CONFIGS_DIR": str(tmp_path / "none"),
        "SV_LOG_LEVEL": "WARNING",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "--factory",
            "sentinelvision.main:create_app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(base + "/api/health", timeout=0.5).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    else:
        proc.kill()
        raise RuntimeError(proc.stdout.read().decode())
    yield base
    proc.terminate()
    proc.wait(10)


def test_live_sse_receives_incident(server):
    with httpx.Client(base_url=server, timeout=10) as c:
        assert (
            c.post("/api/auth/setup", json={"username": "admin", "password": ADMIN_PW}, headers=CSRF).status_code == 201
        )
        events: list[dict] = []
        with c.stream("GET", "/api/events/stream", timeout=30) as stream:
            assert stream.headers["content-type"].startswith("text/event-stream")
            r = c.post(
                "/api/cameras",
                json={"name": "fx", "source_type": "file", "uri": "fx.mp4", "sample_fps": 4},
                headers=CSRF,
            )
            assert r.status_code == 201
            deadline = time.monotonic() + 25
            for line in stream.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
                    if any(e.get("type") == "incident.created" for e in events):
                        break
                if time.monotonic() > deadline:
                    break
        types = [e.get("type") for e in events]
        assert "hello" in types and "camera.status" in types and "incident.created" in types
        created = next(e for e in events if e.get("type") == "incident.created")
        assert created["data"]["is_simulated"] is True
