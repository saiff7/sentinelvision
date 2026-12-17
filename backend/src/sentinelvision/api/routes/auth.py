"""Authentication, first-run setup and user management."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from sentinelvision.api.deps import client_ip, csrf_protect, current_user, get_db, get_runtime, require
from sentinelvision.auth.passwords import (
    DUMMY_HASH,
    WeakPasswordError,
    hash_password,
    needs_rehash,
    validate_password_strength,
    verify_password,
)
from sentinelvision.auth.roles import ROLE_PERMISSIONS, Permission
from sentinelvision.auth.sessions import COOKIE_NAME, create_session, revoke_session, revoke_user_sessions
from sentinelvision.db.models import Role, User, utcnow
from sentinelvision.db.session import as_utc
from sentinelvision.services.audit import audit
from sentinelvision.services.runtime import Runtime

router = APIRouter(tags=["auth"])

USERNAME_PATTERN = r"^[A-Za-z0-9_.-]{3,64}$"


class _IPLimiter:
    """At most ``limit`` login attempts per IP per ``window`` seconds (in-memory)."""

    def __init__(self, limit: int = 20, window: float = 60.0):
        self.limit, self.window = limit, window
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, ip: str) -> bool:
        now = time.monotonic()
        with self._lock:
            dq = self._hits[ip]
            while dq and now - dq[0] > self.window:
                dq.popleft()
            if len(dq) >= self.limit:
                return False
            dq.append(now)
            return True


_limiter = _IPLimiter()


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class SetupRequest(BaseModel):
    username: str = Field(pattern=USERNAME_PATTERN)
    password: str = Field(min_length=1, max_length=256)


class UserCreate(BaseModel):
    username: str = Field(pattern=USERNAME_PATTERN)
    password: str = Field(min_length=1, max_length=256)
    role: Role = Role.VIEWER


class UserUpdate(BaseModel):
    role: Role | None = None
    is_active: bool | None = None
    password: str | None = Field(default=None, max_length=256)


class PasswordChange(BaseModel):
    current_password: str = Field(max_length=256)
    new_password: str = Field(max_length=256)


def user_out(u: User) -> dict:
    return {
        "id": u.id,
        "username": u.username,
        "role": u.role,
        "is_active": u.is_active,
        "permissions": sorted(p.value for p in ROLE_PERMISSIONS.get(u.role, frozenset())),
        "created_at": as_utc(u.created_at).isoformat(),
        "last_login_at": as_utc(u.last_login_at).isoformat() if u.last_login_at else None,
    }


def _set_cookie(resp: Response, token: str, rt: Runtime) -> None:
    resp.set_cookie(
        COOKIE_NAME,
        token,
        httponly=True,
        samesite="strict",
        secure=rt.settings.cookie_secure,
        max_age=rt.settings.session_ttl_hours * 3600,
        path="/api",
    )


def _strong(pw: str) -> None:
    try:
        validate_password_strength(pw)
    except WeakPasswordError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


@router.get("/auth/setup-status")
def setup_status(db: Session = Depends(get_db)) -> dict:
    return {"needs_setup": db.scalar(select(func.count(User.id))) == 0}


@router.post("/auth/setup", status_code=201, dependencies=[Depends(csrf_protect)])
def first_run_setup(
    body: SetupRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    """Create the first administrator. Only possible while no users exist."""
    if db.scalar(select(func.count(User.id))) != 0:
        raise HTTPException(status.HTTP_409_CONFLICT, "Setup already completed")
    _strong(body.password)
    u = User(username=body.username, password_hash=hash_password(body.password), role=Role.ADMIN.value)
    db.add(u)
    db.flush()
    audit(db, "user.setup_admin", u, "user", u.id, None, client_ip(request))
    _set_cookie(response, create_session(db, u, rt.settings.session_ttl_hours), rt)
    return user_out(u)


@router.post("/auth/login", dependencies=[Depends(csrf_protect)])
def login(
    body: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    ip = client_ip(request) or "unknown"
    if not _limiter.allow(ip):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many login attempts; try again later")
    generic = HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid username or password")
    u = db.scalar(select(User).where(User.username == body.username))
    now = utcnow()
    if u is None:
        verify_password(DUMMY_HASH, body.password)  # equalise timing
        audit(db, "auth.login_failed", body.username[:64], "user", None, {"reason": "unknown_user"}, ip)
        db.commit()
        raise generic
    if u.locked_until and as_utc(u.locked_until) > now:
        audit(db, "auth.login_blocked", u, "user", u.id, {"reason": "locked"}, ip)
        db.commit()
        raise HTTPException(status.HTTP_423_LOCKED, "Account temporarily locked; try again later")
    if not u.is_active or not verify_password(u.password_hash, body.password):
        u.failed_login_count += 1
        if u.failed_login_count >= rt.settings.login_max_failures:
            u.locked_until = now + timedelta(minutes=rt.settings.login_lockout_minutes)
            u.failed_login_count = 0
        audit(db, "auth.login_failed", u, "user", u.id, {"reason": "bad_password_or_inactive"}, ip)
        db.commit()
        raise generic
    if needs_rehash(u.password_hash):
        u.password_hash = hash_password(body.password)
    u.failed_login_count = 0
    u.locked_until = None
    u.last_login_at = now
    audit(db, "auth.login", u, "user", u.id, None, ip)
    _set_cookie(response, create_session(db, u, rt.settings.session_ttl_hours), rt)
    return user_out(u)


@router.post("/auth/logout")
def logout(
    request: Request, response: Response, user: User = Depends(current_user), db: Session = Depends(get_db)
) -> dict:
    revoke_session(db, request.cookies.get(COOKIE_NAME))
    audit(db, "auth.logout", user, "user", user.id, None, client_ip(request))
    response.delete_cookie(COOKIE_NAME, path="/api")
    return {"ok": True}


@router.get("/auth/me")
def me(user: User = Depends(current_user)) -> dict:
    return user_out(user)


@router.post("/auth/password")
def change_password(
    body: PasswordChange,
    request: Request,
    response: Response,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    if not verify_password(user.password_hash, body.current_password):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Current password is incorrect")
    _strong(body.new_password)
    user.password_hash = hash_password(body.new_password)
    revoke_user_sessions(db, user.id)
    audit(db, "user.password_changed", user, "user", user.id, None, client_ip(request))
    _set_cookie(response, create_session(db, user, rt.settings.session_ttl_hours), rt)
    return {"ok": True}


@router.get("/users")
def list_users(_: User = Depends(require(Permission.MANAGE_USERS)), db: Session = Depends(get_db)) -> list[dict]:
    return [user_out(u) for u in db.scalars(select(User).order_by(User.id))]


@router.post("/users", status_code=201)
def create_user(
    body: UserCreate,
    request: Request,
    admin: User = Depends(require(Permission.MANAGE_USERS)),
    db: Session = Depends(get_db),
) -> dict:
    if db.scalar(select(User).where(User.username == body.username)):
        raise HTTPException(status.HTTP_409_CONFLICT, "Username already exists")
    _strong(body.password)
    u = User(username=body.username, password_hash=hash_password(body.password), role=body.role.value)
    db.add(u)
    db.flush()
    audit(db, "user.created", admin, "user", u.id, {"username": u.username, "role": u.role}, client_ip(request))
    return user_out(u)


@router.put("/users/{user_id}")
def update_user(
    user_id: int,
    body: UserUpdate,
    request: Request,
    admin: User = Depends(require(Permission.MANAGE_USERS)),
    db: Session = Depends(get_db),
) -> dict:
    u = db.get(User, user_id)
    if u is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found")
    changes: dict = {}
    if u.id == admin.id and (body.role not in (None, Role.ADMIN) or body.is_active is False):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "You cannot demote or deactivate yourself")
    if body.role is not None and body.role.value != u.role:
        changes["role"] = [u.role, body.role.value]
        u.role = body.role.value
    if body.is_active is not None and body.is_active != u.is_active:
        changes["is_active"] = body.is_active
        u.is_active = body.is_active
    if body.password:
        _strong(body.password)
        u.password_hash = hash_password(body.password)
        changes["password_reset"] = True
    if changes:
        revoke_user_sessions(db, u.id)
        audit(db, "user.updated", admin, "user", u.id, changes, client_ip(request))
    return user_out(u)
