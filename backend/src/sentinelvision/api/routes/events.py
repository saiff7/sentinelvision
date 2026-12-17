"""Server-Sent Events stream for live dashboard updates."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from sentinelvision.api.deps import get_runtime
from sentinelvision.auth.roles import Permission, has_permission
from sentinelvision.auth.sessions import COOKIE_NAME, resolve_session
from sentinelvision.events.bus import EventBus
from sentinelvision.services.runtime import Runtime

router = APIRouter(tags=["events"])

HEARTBEAT_S = 15.0


async def sse_stream(
    bus: EventBus, request: Request | None = None, heartbeat_s: float = HEARTBEAT_S, max_events: int | None = None
) -> AsyncIterator[str]:
    q = bus.subscribe()
    sent = 0
    try:
        yield "retry: 3000\n\n"
        yield f"event: hello\ndata: {json.dumps({'type': 'hello'})}\n\n"
        while max_events is None or sent < max_events:
            if request is not None and await request.is_disconnected():
                break
            try:
                payload = await asyncio.wait_for(q.get(), timeout=heartbeat_s)
            except TimeoutError:
                yield ": heartbeat\n\n"
                continue
            etype = json.loads(payload)["type"]
            yield f"event: {etype}\ndata: {payload}\n\n"
            sent += 1
    finally:
        bus.unsubscribe(q)


@router.get("/events/stream")
async def stream(request: Request, rt: Runtime = Depends(get_runtime)) -> StreamingResponse:
    # Authenticate with a short-lived DB session so long streams do not hold a pooled connection.
    with rt.db.session() as s:
        user = resolve_session(s, request.cookies.get(COOKIE_NAME), rt.settings.session_idle_minutes)
        if user is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
        if not has_permission(user.role, Permission.VIEW):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Insufficient permissions")
    return StreamingResponse(
        sse_stream(rt.bus, request),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )
