"""FastAPI application factory.

Run natively:  uv run --project backend uvicorn sentinelvision.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from sentinelvision import __version__
from sentinelvision.api.routes import auth, cameras, events, health, incidents
from sentinelvision.api.routes import settings as settings_routes
from sentinelvision.config import Settings, get_settings
from sentinelvision.db.session import run_migrations
from sentinelvision.logging_config import configure_logging, redact
from sentinelvision.services.runtime import Runtime
from sentinelvision.vision.base import Detector

log = logging.getLogger(__name__)

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    ),
}


def create_app(
    settings: Settings | None = None, detector: Detector | None = None, start_runtime: bool = True
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.ensure_dirs()
        if settings.auto_migrate:
            run_migrations(settings.resolved_database_url)
        rt = Runtime(settings, detector=detector)
        app.state.runtime = rt
        if start_runtime:
            rt.start()
        log.info(
            "SentinelVision %s started (detector=%s, demo_mode=%s)", __version__, settings.detector.value, rt.demo_mode
        )
        try:
            yield
        finally:
            rt.shutdown()

    app = FastAPI(
        title="SentinelVision",
        version=__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
        swagger_ui_oauth2_redirect_url=None,
    )

    @app.middleware("http")
    async def _headers(request: Request, call_next):
        response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        if request.url.path.startswith("/api/docs"):
            # Swagger UI loads assets from a CDN; relax CSP for the docs page only.
            del response.headers["Content-Security-Policy"]
        return response

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception):  # pragma: no cover - defensive
        log.error("Unhandled error on %s: %s", request.url.path, redact(repr(exc)))
        return JSONResponse({"detail": "Internal server error"}, status_code=500)

    for r in (health.router, auth.router, cameras.router, incidents.router, settings_routes.router, events.router):
        app.include_router(r, prefix="/api")

    static_dir = settings.serve_frontend_dir
    if static_dir and Path(static_dir).is_dir():
        root = Path(static_dir).resolve()
        app.mount("/assets", StaticFiles(directory=root / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def spa(full_path: str):
            candidate = (root / full_path).resolve()
            if full_path and root in candidate.parents and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(root / "index.html")

    return app


def __getattr__(name: str):
    # Lazily create the ASGI app so importing this module has no side effects.
    if name == "app":
        return create_app()
    raise AttributeError(name)
