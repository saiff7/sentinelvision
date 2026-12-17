import json
from datetime import UTC, datetime, timedelta

import httpx
import numpy as np

from sentinelvision.alerts.dispatcher import AlertDispatcher
from sentinelvision.alerts.email_channel import build_message
from sentinelvision.alerts.webhook_channel import send_webhook, sign, verify
from sentinelvision.auth.crypto import SecretBox
from sentinelvision.db.models import Incident, IncidentState, utcnow
from sentinelvision.db.session import Database, run_migrations
from sentinelvision.services.incidents import purge_expired_evidence
from sentinelvision.services.settings_service import (
    AlertSettings,
    EmailSettings,
    SettingsService,
    WebhookSettings,
)
from sentinelvision.storage.evidence import EvidenceError, EvidenceStore

PAYLOAD = {
    "event": "incident.created",
    "incident_id": 5,
    "camera_name": "Lobby",
    "category": "handgun",
    "model_score": 0.81,
    "first_seen_at": "2026-01-01T00:00:00+00:00",
    "review_status": "NEW",
    "is_simulated": False,
    "evidence_reference": "/incidents/5",
    "notice": "review",
}


def test_webhook_is_signed_and_verifiable():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["body"] = req.content
        seen["ts"] = req.headers["X-SentinelVision-Timestamp"]
        seen["sig"] = req.headers["X-SentinelVision-Signature"]
        return httpx.Response(204)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = WebhookSettings(enabled=True, url="https://hooks.example.test/sv", secret="s3cr3t-key")
    assert send_webhook(cfg, PAYLOAD, client) == 204
    assert verify("s3cr3t-key", seen["ts"], seen["body"], seen["sig"])
    assert not verify("wrong", seen["ts"], seen["body"], seen["sig"])
    assert not verify("s3cr3t-key", "1", seen["body"], sign("s3cr3t-key", "1", seen["body"]))  # stale
    body = json.loads(seen["body"])
    assert body["evidence_reference"] == "/incidents/5" and "http" not in body["evidence_reference"]


def test_email_message_content():
    cfg = EmailSettings(
        enabled=True, smtp_host="smtp.example.test", from_addr="sv@example.test", to_addrs=["ops@example.test"]
    )
    msg = build_message(cfg, {**PAYLOAD, "is_simulated": True})
    assert msg["Subject"].startswith("[DEMO/SIMULATED]")
    body = msg.get_content()
    assert "human review" in body and "Incident ID:  5" in body and "login required" in body


def test_dispatcher_respects_disabled_and_simulated_filters():
    d = AlertDispatcher()
    assert d.dispatch("incident.created", PAYLOAD, AlertSettings()) == []  # all external disabled by default
    cfg = AlertSettings(webhook=WebhookSettings(enabled=True, url="http://127.0.0.1:9/x", secret="k"))
    assert d.dispatch("incident.created", {**PAYLOAD, "is_simulated": True}, cfg) == []
    assert d.dispatch("incident.updated", PAYLOAD, cfg) == []
    results = []
    d2 = AlertDispatcher(on_result=lambda *a: results.append(a))
    d2.dispatch("incident.created", PAYLOAD, cfg, wait=True)  # port 9: connection refused
    assert results and results[0][2] is False and d2.failed == 1
    d.shutdown()
    d2.shutdown()


def test_evidence_store_and_path_safety(tmp_path):
    st = EvidenceStore(tmp_path / "ev", max_width=320)
    frame = np.zeros((360, 640, 3), np.uint8)
    stored, scale = st.save(frame, 1, datetime(2026, 3, 4, tzinfo=UTC))
    assert stored.relative_path.startswith("2026/03/04/incident-1-")
    assert (stored.width, stored.height, scale) == (320, 180, 0.5)
    assert st.verify(stored.relative_path, stored.sha256)
    (tmp_path / "ev" / stored.relative_path).write_bytes(b"tampered")
    assert not st.verify(stored.relative_path, stored.sha256)
    try:
        st.resolve("../../etc/passwd")
        raise AssertionError("expected EvidenceError")
    except EvidenceError:
        pass


def test_retention_purge(tmp_path):
    url = f"sqlite:///{tmp_path / 'db.sqlite'}"
    run_migrations(url)
    db = Database(url)
    st = EvidenceStore(tmp_path / "ev")
    old = utcnow() - timedelta(days=40)
    frame = np.zeros((10, 10, 3), np.uint8)
    with db.session() as s:
        ids = {}
        for name, state, created in (
            ("old_new", IncidentState.NEW, old),
            ("old_verified", IncidentState.VERIFIED, old),
            ("recent", IncidentState.NEW, utcnow()),
        ):
            inc = Incident(
                camera_name="c",
                category="handgun",
                max_score=0.9,
                trigger="temporal",
                first_seen_at=created,
                last_seen_at=created,
                model_name="m",
                model_version="m:1",
                inference_backend="x",
                state=state.value,
                created_at=created,
            )
            s.add(inc)
            s.flush()
            inc.evidence_path = st.save(frame, inc.id, created)[0].relative_path
            ids[name] = (inc.id, inc.evidence_path)
    with db.session() as s:
        assert purge_expired_evidence(s, st, retention_days=30, keep_positive=True) == 1
    with db.session() as s:
        assert s.get(Incident, ids["old_new"][0]).evidence_path is None
        assert s.get(Incident, ids["old_new"][0]).evidence_purged_at is not None
        assert s.get(Incident, ids["old_verified"][0]).evidence_path is not None
        assert s.get(Incident, ids["recent"][0]).evidence_path is not None
    assert not (st.root / ids["old_new"][1]).exists()


def test_settings_service_secrets_write_only(tmp_path):
    url = f"sqlite:///{tmp_path / 'db.sqlite'}"
    run_migrations(url)
    db = Database(url)
    svc = SettingsService(SecretBox.from_settings(None, tmp_path / "k"))
    with db.session() as s:
        svc.update(s, {"alerts": {"webhook": {"enabled": True, "url": "https://x.test/h", "secret": "abc123"}}}, "t")
    with db.session() as s:
        pub = svc.public_view(s)
        assert pub["alerts"]["webhook"]["has_secret"] is True
        assert "abc123" not in json.dumps(pub)
        assert svc.load(s).alerts.webhook.secret == "abc123"
        from sentinelvision.db.models import SystemSetting

        assert "abc123" not in json.dumps(s.get(SystemSetting, "runtime").value)
        # omitting the secret keeps it; empty string clears it
        svc.update(s, {"alerts": {"webhook": {"timeout_s": 3}}}, "t")
        assert svc.load(s).alerts.webhook.secret == "abc123"
        svc.update(s, {"alerts": {"webhook": {"secret": ""}}}, "t")
        assert svc.load(s).alerts.webhook.secret is None
