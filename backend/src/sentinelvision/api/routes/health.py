"""Health (public liveness) and system status (authenticated)."""

from __future__ import annotations

import shutil

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from sentinelvision import __version__
from sentinelvision.api.deps import get_db, get_runtime, require
from sentinelvision.auth.roles import Permission
from sentinelvision.db.models import AuditLog, Camera, User
from sentinelvision.services.incidents import serialize_audit
from sentinelvision.services.runtime import Runtime
from sentinelvision.vision.providers import runtime_info

router = APIRouter(tags=["system"])


@router.get("/health")
def health(db: Session = Depends(get_db), rt: Runtime = Depends(get_runtime)) -> dict:
    """Unauthenticated liveness. Exposes no camera, incident or model details."""
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:  # noqa: BLE001
        db_ok = False
    sched = rt.scheduler is not None and rt.scheduler.is_alive()
    return {
        "status": "ok" if db_ok and sched else "degraded",
        "version": __version__,
        "database": "ok" if db_ok else "error",
        "scheduler": "running" if sched else "stopped",
        "demo_mode": rt.demo_mode,
    }


@router.get("/system")
def system(
    _: User = Depends(require(Permission.VIEW)), db: Session = Depends(get_db), rt: Runtime = Depends(get_runtime)
) -> dict:
    cams = list(db.scalars(select(Camera)))
    statuses = [rt.manager.status(c.id)["status"] if rt.manager.worker(c.id) else c.last_status for c in cams]
    usage = shutil.disk_usage(rt.settings.resolved_evidence_dir)
    det = rt.detector.health().to_dict() if rt._detector else None
    return {
        "version": __version__,
        "demo_mode": rt.demo_mode,
        "detector": det,
        "runtime": runtime_info(),
        "scheduler": rt.scheduler.snapshot() if rt.scheduler else None,
        "event_engine": {"active_events": rt.engine.active_events(), **rt.runtime_settings.detection.model_dump()},
        "cameras": {
            "total": len(cams),
            "enabled": sum(1 for c in cams if c.enabled),
            "online": sum(1 for s in statuses if s == "online"),
            "offline": sum(
                1
                for c, s in zip(cams, statuses, strict=True)
                if c.enabled and s in ("reconnecting", "error", "stopped")
            ),
        },
        "alerts": {"sent": rt.alerts.sent, "failed": rt.alerts.failed},
        "sse_subscribers": rt.bus.subscriber_count,
        "storage": {"evidence_free_bytes": usage.free, "evidence_total_bytes": usage.total},
        "users": db.scalar(select(func.count(User.id))),
    }


@router.get("/audit")
def audit_log(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    _: User = Depends(require(Permission.VIEW_AUDIT)),
    db: Session = Depends(get_db),
) -> list[dict]:
    rows = db.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(limit).offset(offset))
    return [serialize_audit(a) for a in rows]
