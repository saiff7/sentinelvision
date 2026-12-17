"""Server-side sessions.

A random 256-bit token is sent to the browser in an HttpOnly, SameSite=Strict cookie.
Only its SHA-256 digest is stored, so a database leak does not yield usable tokens.
Sessions have an absolute lifetime and an idle timeout.
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from sentinelvision.db.models import User, UserSession, utcnow
from sentinelvision.db.session import as_utc

COOKIE_NAME = "sv_session"


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(db: Session, user: User, ttl_hours: int) -> str:
    token = secrets.token_urlsafe(32)
    now = utcnow()
    db.add(
        UserSession(
            token_hash=_digest(token),
            user_id=user.id,
            created_at=now,
            last_seen_at=now,
            expires_at=now + timedelta(hours=ttl_hours),
        )
    )
    db.flush()
    return token


def resolve_session(db: Session, token: str | None, idle_minutes: int, now: datetime | None = None) -> User | None:
    if not token or len(token) > 128:
        return None
    now = now or utcnow()
    sess = db.scalar(select(UserSession).where(UserSession.token_hash == _digest(token)))
    if sess is None:
        return None
    if as_utc(sess.expires_at) <= now or as_utc(sess.last_seen_at) + timedelta(minutes=idle_minutes) <= now:
        db.delete(sess)
        db.flush()
        return None
    user = db.get(User, sess.user_id)
    if user is None or not user.is_active:
        return None
    # Throttle writes: only bump last_seen every 60 s.
    if (now - as_utc(sess.last_seen_at)).total_seconds() > 60:
        sess.last_seen_at = now
    return user


def revoke_session(db: Session, token: str | None) -> None:
    if token:
        db.execute(delete(UserSession).where(UserSession.token_hash == _digest(token)))


def revoke_user_sessions(db: Session, user_id: int) -> None:
    db.execute(delete(UserSession).where(UserSession.user_id == user_id))


def purge_expired(db: Session) -> int:
    res = db.execute(delete(UserSession).where(UserSession.expires_at <= utcnow()))
    return res.rowcount or 0
