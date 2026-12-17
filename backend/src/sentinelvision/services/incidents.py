"""Incident persistence, review workflow and serialisation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from sentinelvision.db.models import AuditLog, Incident, IncidentState, User, utcnow
from sentinelvision.db.session import Database, as_utc
from sentinelvision.events.engine import ActionType, EngineAction
from sentinelvision.services.audit import audit
from sentinelvision.storage.evidence import EvidenceStore

log = logging.getLogger(__name__)

S = IncidentState
# action -> (allowed source states, target state)
TRANSITIONS: dict[str, tuple[frozenset[str], str]] = {
    "acknowledge": (frozenset({S.NEW}), S.ACKNOWLEDGED),
    "verify": (frozenset({S.NEW, S.ACKNOWLEDGED}), S.VERIFIED),
    "dismiss": (frozenset({S.NEW, S.ACKNOWLEDGED}), S.FALSE_POSITIVE),
    "escalate": (frozenset({S.NEW, S.ACKNOWLEDGED, S.VERIFIED}), S.ESCALATED),
    "close": (frozenset({S.NEW, S.ACKNOWLEDGED, S.VERIFIED, S.FALSE_POSITIVE, S.ESCALATED}), S.CLOSED),
}


class TransitionError(ValueError):
    pass


def serialize_incident(inc: Incident) -> dict[str, Any]:
    return {
        "id": inc.id,
        "camera_id": inc.camera_id,
        "camera_name": inc.camera_name,
        "category": inc.category,
        "state": inc.state,
        "model_score": round(inc.max_score, 4),
        "trigger": inc.trigger,
        "observation_count": inc.observation_count,
        "first_seen_at": as_utc(inc.first_seen_at).isoformat(),
        "last_seen_at": as_utc(inc.last_seen_at).isoformat(),
        "model_name": inc.model_name,
        "model_version": inc.model_version,
        "inference_backend": inc.inference_backend,
        "is_simulated": inc.is_simulated,
        "has_evidence": bool(inc.evidence_path),
        "evidence_purged": inc.evidence_purged_at is not None,
        "evidence_bbox": inc.evidence_bbox,
        # Changes whenever the stored image is replaced, so clients never pair a new box with a cached old image.
        "evidence_version": inc.evidence_sha256[:16] if inc.evidence_path and inc.evidence_sha256 else None,
        "frame_width": inc.frame_width,
        "frame_height": inc.frame_height,
        "review_note": inc.review_note,
        "reviewed_by": inc.reviewed_by,
        "created_at": as_utc(inc.created_at).isoformat(),
        "updated_at": as_utc(inc.updated_at).isoformat(),
    }


def serialize_audit(a: AuditLog) -> dict[str, Any]:
    return {
        "id": a.id,
        "timestamp": as_utc(a.timestamp).isoformat(),
        "actor": a.actor,
        "action": a.action,
        "target_type": a.target_type,
        "target_id": a.target_id,
        "details": a.details,
    }


def transition(db: Session, inc: Incident, action: str, user: User, note: str | None, ip: str | None) -> Incident:
    if action not in TRANSITIONS:
        raise TransitionError(f"Unknown action {action}")
    allowed, target = TRANSITIONS[action]
    if inc.state not in allowed:
        raise TransitionError(f"Cannot {action} an incident in state {inc.state}")
    prev = inc.state
    inc.state = target.value
    inc.reviewed_by = user.username
    if note:
        inc.review_note = note[:2000]
    audit(db, f"incident.{action}", user, "incident", inc.id, {"from": prev, "to": target.value, "note": note}, ip)
    db.flush()
    return inc


class IncidentSink:
    """Executes event-engine actions: persists incidents, stores evidence, publishes, notifies."""

    def __init__(
        self,
        db: Database,
        evidence: EvidenceStore,
        publish: Callable[[str, dict], None],
        notify: Callable[[str, Incident], None],
        privacy_getter: Callable[[], Any],
    ):
        self.db = db
        self.evidence = evidence
        self.publish = publish
        self.notify = notify
        self.privacy = privacy_getter

    def apply(self, act: EngineAction, camera_name: str) -> int | None:
        det = act.detection
        privacy = self.privacy()
        with self.db.session() as s:
            if act.type == ActionType.CREATE:
                inc = Incident(
                    camera_id=act.camera_id,
                    camera_name=camera_name,
                    category=det.class_name,
                    state=IncidentState.NEW.value,
                    max_score=act.max_score,
                    trigger=act.trigger or "temporal",
                    observation_count=act.observation_count,
                    first_seen_at=act.first_seen,
                    last_seen_at=act.last_seen,
                    model_name=det.model_version.split(":")[0],
                    model_version=det.model_version,
                    inference_backend=det.inference_backend,
                    is_simulated=det.is_simulated,
                )
                s.add(inc)
                s.flush()
                if act.frame is not None and privacy.store_evidence:
                    self._store(inc, act)
                audit(
                    s,
                    "incident.created",
                    "system",
                    "incident",
                    inc.id,
                    {"trigger": inc.trigger, "score": round(inc.max_score, 4), "simulated": inc.is_simulated},
                )
                s.flush()
                data = serialize_incident(inc)
                incident_id = inc.id
                event = "incident.created"
            else:
                if act.incident_id is None:
                    return None
                inc = s.get(Incident, act.incident_id)
                if inc is None:
                    return None
                inc.observation_count = act.observation_count
                inc.last_seen_at = act.last_seen
                if act.max_score > inc.max_score:
                    inc.max_score = act.max_score
                    # Replace evidence with a better frame only while nobody has reviewed it yet.
                    if act.frame is not None and inc.state == IncidentState.NEW and privacy.store_evidence:
                        old = inc.evidence_path
                        self._store(inc, act)
                        if old:
                            self.evidence.delete(old)
                s.flush()
                data = serialize_incident(inc)
                incident_id = inc.id
                event = "incident.updated"
        self.publish(event, data)
        if event == "incident.created":
            self.notify("incident.created", inc)
        return incident_id

    def _store(self, inc: Incident, act: EngineAction) -> None:
        h, w = act.frame.shape[:2]
        stored, scale = self.evidence.save(act.frame, inc.id, act.last_seen)
        b = act.detection.bounding_box
        inc.evidence_path = stored.relative_path
        inc.evidence_sha256 = stored.sha256
        inc.frame_width, inc.frame_height = stored.width, stored.height
        inc.evidence_bbox = {
            "x1": round(b.x1 * scale, 1),
            "y1": round(b.y1 * scale, 1),
            "x2": round(b.x2 * scale, 1),
            "y2": round(b.y2 * scale, 1),
            "score": round(act.detection.confidence, 4),
        }


def purge_expired_evidence(db: Session, store: EvidenceStore, retention_days: int, keep_positive: bool) -> int:
    """Delete evidence files older than the retention period. Incident metadata is kept."""
    cutoff = utcnow() - timedelta(days=retention_days)
    q = select(Incident).where(
        Incident.evidence_path.is_not(None), Incident.created_at < cutoff, Incident.evidence_purged_at.is_(None)
    )
    n = 0
    for inc in db.scalars(q):
        if keep_positive and inc.state in (IncidentState.VERIFIED, IncidentState.ESCALATED):
            continue
        try:
            store.delete(inc.evidence_path)
        except Exception:  # noqa: BLE001
            log.exception("Failed deleting evidence for incident %s", inc.id)
            continue
        inc.evidence_path = None
        inc.evidence_purged_at = utcnow()
        n += 1
    if n:
        audit(db, "evidence.retention_purge", "system", None, None, {"deleted": n, "retention_days": retention_days})
    return n
