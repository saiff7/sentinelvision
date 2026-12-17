"""Incident listing, review workflow and protected evidence access."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from sentinelvision.api.deps import client_ip, get_db, get_runtime, require
from sentinelvision.auth.roles import Permission
from sentinelvision.db.models import AuditLog, Incident, IncidentState, User
from sentinelvision.services.audit import audit
from sentinelvision.services.incidents import TransitionError, serialize_audit, serialize_incident, transition
from sentinelvision.services.runtime import Runtime
from sentinelvision.storage.evidence import EvidenceError

router = APIRouter(prefix="/incidents", tags=["incidents"])


class ReviewBody(BaseModel):
    note: str | None = Field(default=None, max_length=2000)


def _get(db: Session, incident_id: int) -> Incident:
    inc = db.get(Incident, incident_id)
    if inc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Incident not found")
    return inc


@router.get("")
def list_incidents(
    state: list[IncidentState] | None = Query(default=None),
    camera_id: int | None = None,
    category: str | None = None,
    simulated: bool | None = None,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    _: User = Depends(require(Permission.VIEW)),
    db: Session = Depends(get_db),
) -> dict:
    q = select(Incident)
    if state:
        q = q.where(Incident.state.in_([s.value for s in state]))
    if camera_id is not None:
        q = q.where(Incident.camera_id == camera_id)
    if category:
        q = q.where(Incident.category == category)
    if simulated is not None:
        q = q.where(Incident.is_simulated.is_(simulated))
    total = db.scalar(select(func.count()).select_from(q.subquery()))
    rows = db.scalars(q.order_by(Incident.created_at.desc(), Incident.id.desc()).limit(limit).offset(offset))
    return {"total": total, "items": [serialize_incident(i) for i in rows]}


@router.get("/summary")
def summary(_: User = Depends(require(Permission.VIEW)), db: Session = Depends(get_db)) -> dict:
    rows = db.execute(
        select(Incident.state, Incident.is_simulated, func.count()).group_by(Incident.state, Incident.is_simulated)
    ).all()
    by_state: dict[str, int] = {s.value: 0 for s in IncidentState}
    simulated = 0
    for st, sim, n in rows:
        by_state[st] = by_state.get(st, 0) + n
        if sim:
            simulated += n
    return {
        "by_state": by_state,
        "unreviewed": by_state[IncidentState.NEW.value],
        "total": sum(by_state.values()),
        "simulated_total": simulated,
    }


@router.get("/{incident_id}")
def get_incident(incident_id: int, _: User = Depends(require(Permission.VIEW)), db: Session = Depends(get_db)) -> dict:
    inc = _get(db, incident_id)
    history = db.scalars(
        select(AuditLog)
        .where(AuditLog.target_type == "incident", AuditLog.target_id == str(incident_id))
        .order_by(AuditLog.timestamp, AuditLog.id)
    )
    out = serialize_incident(inc)
    out["audit"] = [serialize_audit(a) for a in history]
    return out


@router.post("/{incident_id}/{action}")
def review(
    incident_id: int,
    action: Literal["acknowledge", "verify", "dismiss", "escalate", "close"],
    request: Request,
    body: ReviewBody | None = None,
    user: User = Depends(require(Permission.REVIEW)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    inc = _get(db, incident_id)
    try:
        transition(db, inc, action, user, body.note if body else None, client_ip(request))
    except TransitionError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    db.commit()
    data = serialize_incident(inc)
    rt.bus.publish("incident.updated", data)
    if action == "escalate":
        rt._notify("incident.escalated", inc)
    return data


@router.get("/{incident_id}/evidence")
def evidence(
    incident_id: int,
    request: Request,
    user: User = Depends(require(Permission.VIEW)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> FileResponse:
    inc = _get(db, incident_id)
    if not inc.evidence_path:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No evidence stored (disabled or purged by retention)")
    try:
        path = rt.evidence.resolve(inc.evidence_path)
    except EvidenceError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Evidence unavailable") from exc
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Evidence file missing")
    audit(db, "evidence.viewed", user, "incident", inc.id, None, client_ip(request))
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, private", "X-Content-Type-Options": "nosniff"},
    )


@router.get("/{incident_id}/evidence/verify")
def verify_evidence(
    incident_id: int,
    _: User = Depends(require(Permission.VIEW)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    inc = _get(db, incident_id)
    if not inc.evidence_path:
        return {"present": False, "intact": False}
    return {
        "present": True,
        "intact": rt.evidence.verify(inc.evidence_path, inc.evidence_sha256),
        "sha256": inc.evidence_sha256,
    }
