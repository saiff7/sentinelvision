"""Runtime settings (admin only). Secrets are write-only."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status
from pydantic import ValidationError
from sqlalchemy.orm import Session

from sentinelvision.alerts.dispatcher import AlertDispatcher
from sentinelvision.api.deps import client_ip, get_db, get_runtime, require
from sentinelvision.auth.roles import Permission
from sentinelvision.db.models import User
from sentinelvision.services.audit import audit
from sentinelvision.services.runtime import Runtime

router = APIRouter(prefix="/settings", tags=["settings"])


def _redacted_keys(patch: dict, prefix: str = "") -> list[str]:
    keys: list[str] = []
    for k, v in patch.items():
        path = f"{prefix}{k}"
        if isinstance(v, dict):
            keys += _redacted_keys(v, path + ".")
        else:
            keys.append(path)
    return keys


@router.get("")
def get_settings(
    _: User = Depends(require(Permission.MANAGE_SETTINGS)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    return rt.settings_service.public_view(db)


@router.put("")
def put_settings(
    request: Request,
    patch: dict[str, Any] = Body(...),
    user: User = Depends(require(Permission.MANAGE_SETTINGS)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    keys = _redacted_keys(patch)  # names only; values (possibly secrets) are not audited
    try:
        rt.settings_service.update(db, patch, user.username)
    except ValidationError as exc:
        errs = [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, errs) from exc
    audit(db, "settings.updated", user, "settings", "runtime", {"keys": keys}, client_ip(request))
    db.commit()
    rt.reload_runtime_settings()
    return rt.settings_service.public_view(db)


@router.post("/test-notification")
def test_notification(
    request: Request,
    user: User = Depends(require(Permission.MANAGE_SETTINGS)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    """Send a clearly labelled TEST payload through each enabled external channel."""
    cfg = rt.runtime_settings.alerts.model_copy(deep=True)
    cfg.notify_on = ["test"]
    cfg.include_simulated = True
    results: list[dict] = []
    disp = AlertDispatcher(on_result=lambda ch, ev, ok, err, p: results.append({"channel": ch, "ok": ok, "error": err}))
    payload = {
        "event": "test",
        "incident_id": 0,
        "camera_name": "TEST",
        "category": "test",
        "model_score": 0.0,
        "first_seen_at": None,
        "review_status": "TEST",
        "is_simulated": True,
        "evidence_reference": "(none - test message)",
        "notice": "TEST NOTIFICATION from SentinelVision. No detection occurred.",
    }
    disp.dispatch("test", payload, cfg, wait=True)
    disp.shutdown()
    audit(db, "settings.test_notification", user, "settings", "alerts", {"results": results}, client_ip(request))
    if not results:
        return {"results": [], "message": "No external channel is enabled"}
    return {"results": results}
