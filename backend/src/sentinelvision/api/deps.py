"""FastAPI dependencies: DB session, authentication, permission and CSRF checks."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from sentinelvision.auth.roles import Permission, has_permission
from sentinelvision.auth.sessions import COOKIE_NAME, resolve_session
from sentinelvision.db.models import User
from sentinelvision.services.runtime import Runtime

CSRF_HEADER = "X-Requested-With"
CSRF_VALUE = "sentinelvision"
UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def get_runtime(request: Request) -> Runtime:
    return request.app.state.runtime


def get_db(rt: Runtime = Depends(get_runtime)) -> Iterator[Session]:
    with rt.db.session() as s:
        yield s


def client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None


def csrf_protect(request: Request) -> None:
    """State-changing requests must carry a custom header.

    Browsers cannot attach custom headers cross-origin without a CORS preflight, which this
    API never approves; combined with SameSite=Strict cookies this blocks CSRF.
    """
    if request.method in UNSAFE_METHODS and request.headers.get(CSRF_HEADER) != CSRF_VALUE:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Missing CSRF header")


def current_user(request: Request, db: Session = Depends(get_db), rt: Runtime = Depends(get_runtime)) -> User:
    user = resolve_session(db, request.cookies.get(COOKIE_NAME), rt.settings.session_idle_minutes)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
    csrf_protect(request)
    return user


def require(perm: Permission):
    def _dep(user: User = Depends(current_user)) -> User:
        if not has_permission(user.role, perm):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Insufficient permissions")
        return user

    return _dep
