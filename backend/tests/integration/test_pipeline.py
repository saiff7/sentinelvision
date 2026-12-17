"""End-to-end pipeline with a SYNTHETIC fixture video and the DEMO MockDetector.

This verifies plumbing (camera -> scheduler -> event engine -> incident -> review),
not firearm detection. All incidents here are flagged is_simulated=True.
"""

import asyncio
import threading

import pytest

from conftest import ADMIN_PW, CSRF, login, wait_for
from sentinelvision.api.routes.events import sse_stream
from sentinelvision.events.bus import EventBus


@pytest.fixture
def incident_setup(admin_client, media_file):
    c = admin_client
    r = c.post(
        "/api/cameras",
        json={"name": "Synthetic", "source_type": "file", "uri": media_file, "sample_fps": 4},
        headers=CSRF,
    )
    assert r.status_code == 201
    cid = r.json()["id"]
    assert wait_for(lambda: c.get(f"/api/cameras/{cid}").json()["status"] == "completed", 20)
    return c, cid


def test_simulated_incident_created_deduplicated_and_reviewed(incident_setup):
    c, cid = incident_setup
    items = c.get("/api/incidents").json()["items"]
    assert len(items) == 1, items  # one marker interval -> one incident (deduplicated)
    inc = items[0]
    assert inc["is_simulated"] is True
    assert inc["inference_backend"] == "mock-demo" and inc["model_version"] == "mock-demo-0"
    assert inc["camera_name"] == "Synthetic" and inc["category"] == "handgun"
    assert inc["observation_count"] > 1 and inc["state"] == "NEW" and inc["has_evidence"]
    bbox = inc["evidence_bbox"]
    assert 250 <= bbox["x1"] <= 340 and 195 <= bbox["y1"] <= 205  # marker drawn at y=200

    summ = c.get("/api/incidents/summary").json()
    assert summ["unreviewed"] == 1 and summ["simulated_total"] == 1

    ev = c.get(f"/api/incidents/{inc['id']}/evidence")
    assert ev.status_code == 200 and ev.content[:2] == b"\xff\xd8"
    assert "no-store" in ev.headers["cache-control"]
    assert c.get(f"/api/incidents/{inc['id']}/evidence/verify").json()["intact"] is True
    assert inc["evidence_version"] == c.get(f"/api/incidents/{inc['id']}/evidence/verify").json()["sha256"][:16]

    # role checks: viewer cannot review
    c.post("/api/users", json={"username": "viewer1", "password": ADMIN_PW, "role": "viewer"}, headers=CSRF)
    c.post("/api/users", json={"username": "operator1", "password": ADMIN_PW, "role": "operator"}, headers=CSRF)
    c.post("/api/auth/logout", headers=CSRF)
    login(c, "viewer1", ADMIN_PW)
    assert c.post(f"/api/incidents/{inc['id']}/acknowledge", headers=CSRF).status_code == 403
    c.post("/api/auth/logout", headers=CSRF)
    login(c, "operator1", ADMIN_PW)
    iid = inc["id"]
    assert (
        c.post(f"/api/incidents/{iid}/acknowledge", json={"note": "looking"}, headers=CSRF).json()["state"]
        == "ACKNOWLEDGED"
    )
    assert c.post(f"/api/incidents/{iid}/acknowledge", headers=CSRF).status_code == 409
    assert c.post(f"/api/incidents/{iid}/verify", headers=CSRF).json()["state"] == "VERIFIED"
    assert c.post(f"/api/incidents/{iid}/dismiss", headers=CSRF).status_code == 409
    assert c.post(f"/api/incidents/{iid}/escalate", headers=CSRF).json()["state"] == "ESCALATED"
    done = c.post(f"/api/incidents/{iid}/close", json={"note": "handled"}, headers=CSRF).json()
    assert done["state"] == "CLOSED" and done["reviewed_by"] == "operator1"
    assert c.post(f"/api/incidents/{iid}/frobnicate", headers=CSRF).status_code == 422

    detail = c.get(f"/api/incidents/{iid}").json()
    actions = [a["action"] for a in detail["audit"]]
    assert actions[0] == "incident.created"
    for a in ("incident.acknowledge", "incident.verify", "incident.escalate", "incident.close", "evidence.viewed"):
        assert a in actions
    assert [a["actor"] for a in detail["audit"] if a["action"] == "incident.verify"] == ["operator1"]

    # filters
    assert c.get("/api/incidents?state=CLOSED").json()["total"] == 1
    assert c.get("/api/incidents?state=NEW").json()["total"] == 0
    assert c.get("/api/incidents?simulated=false").json()["total"] == 0


def test_evidence_requires_authentication(incident_setup):
    c, _ = incident_setup
    iid = c.get("/api/incidents").json()["items"][0]["id"]
    c.post("/api/auth/logout", headers=CSRF)
    assert c.get(f"/api/incidents/{iid}/evidence").status_code == 401
    assert c.get(f"/api/incidents/{iid}").status_code == 401


def test_system_reports_scheduler_metrics(incident_setup):
    c, cid = incident_setup
    s = c.get("/api/system").json()
    assert s["demo_mode"] is True and s["detector"]["is_simulated"] is True
    assert s["scheduler"]["frames_processed"] > 0
    assert s["scheduler"]["latency_ms_p50"] is not None
    assert s["cameras"]["total"] == 1


def test_sse_stream_delivers_published_events():
    bus = EventBus()

    async def consume():
        gen = sse_stream(bus, heartbeat_s=5, max_events=1)
        chunks = [await gen.__anext__(), await gen.__anext__()]  # retry + hello (subscribed now)
        threading.Thread(target=lambda: bus.publish("incident.created", {"id": 1})).start()
        chunks.append(await asyncio.wait_for(gen.__anext__(), 5))
        await gen.aclose()
        return chunks

    chunks = asyncio.run(consume())
    assert chunks[2].startswith("event: incident.created\n") and '"id": 1' in chunks[2]
    assert bus.subscriber_count == 0


def test_sse_requires_auth(client):
    assert client.get("/api/events/stream").status_code == 401
