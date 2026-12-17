"""Append-only audit trail helpers."""

from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from sentinelvision.db.models import AuditLog, User


def audit(
    db: Session,
    action: str,
    actor: User | str | None = None,
    target_type: str | None = None,
    target_id: object | None = None,
    details: dict[str, Any] | None = None,
    source_ip: str | None = None,
) -> AuditLog:
    if isinstance(actor, User):
        uid, name = actor.id, actor.username
    else:
        uid, name = None, actor or "system"
    entry = AuditLog(
        actor_user_id=uid,
        actor=name,
        action=action,
        target_type=target_type,
        target_id=None if target_id is None else str(target_id),
        details=details,
        source_ip=source_ip,
    )
    db.add(entry)
    return entry
