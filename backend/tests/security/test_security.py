"""Security regression tests."""

import re

import pytest

from conftest import ADMIN_PW, CSRF, login
from sentinelvision.vision.backends.null import UnavailableDetector

PROTECTED_GET = [
    "/api/cameras",
    "/api/cameras/1",
    "/api/cameras/1/snapshot",
    "/api/cameras/media",
    "/api/incidents",
    "/api/incidents/1",
    "/api/incidents/1/evidence",
    "/api/incidents/summary",
    "/api/settings",
    "/api/system",
    "/api/audit",
    "/api/users",
    "/api/auth/me",
    "/api/events/stream",
]
PROTECTED_WRITE = [
    ("post", "/api/cameras"),
    ("put", "/api/cameras/1"),
    ("delete", "/api/cameras/1"),
    ("post", "/api/cameras/1/test"),
    ("post", "/api/incidents/1/verify"),
    ("put", "/api/settings"),
    ("post", "/api/users"),
    ("post", "/api/settings/test-notification"),
]


@pytest.mark.parametrize("path", PROTECTED_GET)
def test_unauthenticated_reads_rejected(client, path):
    assert client.get(path).status_code == 401


@pytest.mark.parametrize("method,path", PROTECTED_WRITE)
def test_unauthenticated_writes_rejected(client, method, path):
    r = getattr(client, method)(path, headers=CSRF, **({"json": {}} if method in ("post", "put") else {}))
    assert r.status_code in (401, 422)  # 422 only if body validation runs first; never 2xx
    assert r.status_code != 200


def test_forged_cookie_rejected(client):
    client.cookies.set("sv_session", "A" * 43, path="/api")
    assert client.get("/api/auth/me").status_code == 401


def test_security_headers(client):
    r = client.get("/api/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]


def test_no_cors_allowed(client):
    r = client.options(
        "/api/auth/login", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"}
    )
    assert "access-control-allow-origin" not in {k.lower() for k in r.headers}


def test_settings_secrets_never_returned_or_audited(admin_client):
    c = admin_client
    secret = "whsec-very-private-123"
    r = c.put(
        "/api/settings",
        json={
            "alerts": {"webhook": {"url": "https://x.test/h", "secret": secret}, "email": {"password": "smtp-pass-456"}}
        },
        headers=CSRF,
    )
    assert r.status_code == 200, r.text
    body = r.text
    assert secret not in body and "smtp-pass-456" not in body
    assert r.json()["alerts"]["webhook"]["has_secret"] is True
    assert secret not in c.get("/api/settings").text
    audit = c.get("/api/audit").text
    assert secret not in audit and "smtp-pass-456" not in audit
    assert c.put("/api/settings", json={"alerts": {"webhook": {"url": "ftp://x"}}}, headers=CSRF).status_code == 422
    assert c.put("/api/settings", json={"detection": {"min_score": 7}}, headers=CSRF).status_code == 422
    assert c.put("/api/settings", json={"bogus": 1}, headers=CSRF).status_code == 422


def test_external_notifications_disabled_by_default(admin_client):
    s = admin_client.get("/api/settings").json()
    assert s["alerts"]["email"]["enabled"] is False and s["alerts"]["webhook"]["enabled"] is False
    assert s["alerts"]["include_simulated"] is False
    r = admin_client.post("/api/settings/test-notification", headers=CSRF).json()
    assert r["results"] == []


def test_viewer_role_cannot_escalate_privileges(admin_client):
    c = admin_client
    c.post("/api/users", json={"username": "viewer1", "password": ADMIN_PW, "role": "viewer"}, headers=CSRF)
    c.post("/api/auth/logout", headers=CSRF)
    login(c, "viewer1", ADMIN_PW)
    me = c.get("/api/auth/me").json()
    assert c.put(f"/api/users/{me['id']}", json={"role": "admin"}, headers=CSRF).status_code == 403
    assert c.put("/api/settings", json={}, headers=CSRF).status_code == 403
    assert c.get("/api/audit").status_code == 403


def test_missing_model_is_reported_not_faked(make_client):
    c = make_client(detector=UnavailableDetector("Model manifest not found: model/manifest.yaml", "onnx"))
    c.post("/api/auth/setup", json={"username": "admin", "password": ADMIN_PW}, headers=CSRF)
    s = c.get("/api/system").json()
    assert s["demo_mode"] is False
    assert s["detector"]["state"] == "unavailable" and "not found" in s["detector"]["message"]


def test_no_secrets_in_repository_sources():
    """Cheap guard: no private keys / obvious credentials committed in backend sources."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "src"
    pat = re.compile(r"(BEGIN (RSA|EC|OPENSSH) PRIVATE KEY|AKIA[0-9A-Z]{16})")
    for p in root.rglob("*.py"):
        assert not pat.search(p.read_text()), p
