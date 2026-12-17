"""Camera management. Credentials are write-only and never returned."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from sentinelvision.api.deps import client_ip, get_db, get_runtime, require
from sentinelvision.auth.roles import Permission
from sentinelvision.camera.sources.base import SourceError
from sentinelvision.camera.sources.file_source import ALLOWED_SUFFIXES, resolve_media_path
from sentinelvision.camera.sources.rtsp_source import split_credentials
from sentinelvision.camera.sources.usb_source import parse_index
from sentinelvision.db.models import Camera, User
from sentinelvision.db.session import as_utc
from sentinelvision.services.audit import audit
from sentinelvision.services.runtime import Runtime

router = APIRouter(prefix="/cameras", tags=["cameras"])


class CameraIn(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    location: str | None = Field(default=None, max_length=256)
    source_type: Literal["file", "rtsp", "usb"]
    uri: str = Field(min_length=1, max_length=1024)
    username: str | None = Field(default=None, max_length=256)
    password: str | None = Field(default=None, max_length=256)
    enabled: bool = True
    sample_fps: float = Field(default=2.0, gt=0, le=30)
    loop_file: bool = False

    @model_validator(mode="after")
    def _creds_only_rtsp(self) -> CameraIn:
        if self.source_type != "rtsp" and (self.username or self.password):
            raise ValueError("credentials are only supported for rtsp sources")
        return self


class CameraUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=128)
    location: str | None = Field(default=None, max_length=256)
    uri: str | None = Field(default=None, min_length=1, max_length=1024)
    username: str | None = Field(default=None, max_length=256)  # "" clears
    password: str | None = Field(default=None, max_length=256)  # "" clears; omitted keeps
    enabled: bool | None = None
    sample_fps: float | None = Field(default=None, gt=0, le=30)
    loop_file: bool | None = None


def _normalise_uri(rt: Runtime, source_type: str, uri: str) -> tuple[str, str | None, str | None]:
    try:
        if source_type == "rtsp":
            return split_credentials(uri.strip())
        if source_type == "file":
            resolve_media_path(rt.settings.resolved_media_dir, uri.strip())
            return uri.strip(), None, None
        parse_index(uri.strip())
        return uri.strip(), None, None
    except SourceError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


def camera_out(rt: Runtime, cam: Camera) -> dict:
    runtime = rt.manager.status(cam.id)
    return {
        "id": cam.id,
        "name": cam.name,
        "location": cam.location,
        "source_type": cam.source_type,
        "uri": cam.uri,  # credential-free by construction
        "has_credentials": bool(cam.username_enc or cam.password_enc),
        "enabled": cam.enabled,
        "sample_fps": cam.sample_fps,
        "loop_file": cam.loop_file,
        "status": runtime["status"] if rt.manager.worker(cam.id) else cam.last_status,
        "last_error": runtime.get("error") if rt.manager.worker(cam.id) else cam.last_error,
        "last_seen_at": as_utc(cam.last_seen_at).isoformat() if cam.last_seen_at else None,
        "runtime": runtime,
        "created_at": as_utc(cam.created_at).isoformat(),
    }


def _get(db: Session, camera_id: int) -> Camera:
    cam = db.get(Camera, camera_id)
    if cam is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Camera not found")
    return cam


def _start(rt: Runtime, cam: Camera) -> None:
    try:
        rt.start_camera(cam)
    except SourceError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


@router.get("")
def list_cameras(
    _: User = Depends(require(Permission.VIEW)), db: Session = Depends(get_db), rt: Runtime = Depends(get_runtime)
) -> list[dict]:
    return [camera_out(rt, c) for c in db.scalars(select(Camera).order_by(Camera.id))]


@router.get("/media")
def list_media(_: User = Depends(require(Permission.MANAGE_CAMERAS)), rt: Runtime = Depends(get_runtime)) -> dict:
    """Video files available for file sources (relative to the media directory)."""
    root = rt.settings.resolved_media_dir
    files = sorted(
        str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.suffix.lower() in ALLOWED_SUFFIXES
    )
    return {"media_dir": "SV_MEDIA_DIR", "files": files[:1000]}


@router.post("", status_code=201)
def create_camera(
    body: CameraIn,
    request: Request,
    user: User = Depends(require(Permission.MANAGE_CAMERAS)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    uri, u_from_uri, p_from_uri = _normalise_uri(rt, body.source_type, body.uri)
    username = body.username or u_from_uri
    password = body.password or p_from_uri
    cam = Camera(
        name=body.name.strip(),
        location=body.location,
        source_type=body.source_type,
        uri=uri,
        username_enc=rt.box.encrypt(username),
        password_enc=rt.box.encrypt(password),
        enabled=body.enabled,
        sample_fps=body.sample_fps,
        loop_file=body.loop_file,
    )
    db.add(cam)
    try:
        db.flush()
    except IntegrityError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, "A camera with this name already exists") from exc
    audit(
        db,
        "camera.created",
        user,
        "camera",
        cam.id,
        {"name": cam.name, "source_type": cam.source_type, "uri": cam.uri},
        client_ip(request),
    )
    db.commit()
    if cam.enabled:
        _start(rt, cam)
    return camera_out(rt, cam)


@router.get("/{camera_id}")
def get_camera(
    camera_id: int,
    _: User = Depends(require(Permission.VIEW)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    return camera_out(rt, _get(db, camera_id))


@router.put("/{camera_id}")
def update_camera(
    camera_id: int,
    body: CameraUpdate,
    request: Request,
    user: User = Depends(require(Permission.MANAGE_CAMERAS)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    cam = _get(db, camera_id)
    changed: list[str] = []
    if body.name is not None and body.name != cam.name:
        cam.name = body.name.strip()
        changed.append("name")
    if body.location is not None:
        cam.location = body.location
        changed.append("location")
    if body.uri is not None:
        uri, u, p = _normalise_uri(rt, cam.source_type, body.uri)
        cam.uri = uri
        changed.append("uri")
        if u:
            cam.username_enc = rt.box.encrypt(u)
        if p:
            cam.password_enc = rt.box.encrypt(p)
    if cam.source_type == "rtsp":
        if body.username is not None:
            cam.username_enc = rt.box.encrypt(body.username or None)
            changed.append("username")
        if body.password is not None:
            cam.password_enc = rt.box.encrypt(body.password or None)
            changed.append("password")
    elif body.username or body.password:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "credentials are only supported for rtsp")
    for field in ("enabled", "sample_fps", "loop_file"):
        v = getattr(body, field)
        if v is not None and v != getattr(cam, field):
            setattr(cam, field, v)
            changed.append(field)
    try:
        db.flush()
    except IntegrityError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, "A camera with this name already exists") from exc
    audit(db, "camera.updated", user, "camera", cam.id, {"fields": changed}, client_ip(request))
    db.commit()
    rt.stop_camera(cam.id)
    if cam.enabled:
        _start(rt, cam)
    return camera_out(rt, cam)


@router.delete("/{camera_id}", status_code=204)
def delete_camera(
    camera_id: int,
    request: Request,
    user: User = Depends(require(Permission.MANAGE_CAMERAS)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> Response:
    cam = _get(db, camera_id)
    rt.stop_camera(cam.id)
    audit(db, "camera.deleted", user, "camera", cam.id, {"name": cam.name}, client_ip(request))
    db.delete(cam)
    return Response(status_code=204)


@router.post("/{camera_id}/test")
def test_camera(
    camera_id: int,
    request: Request,
    user: User = Depends(require(Permission.OPERATE_CAMERAS)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    cam = _get(db, camera_id)
    res = rt.manager.test_connection(rt.camera_spec(cam))
    audit(db, "camera.tested", user, "camera", cam.id, {"ok": res.ok, "message": res.message}, client_ip(request))
    return res.__dict__


@router.post("/{camera_id}/start")
def start_camera(
    camera_id: int,
    request: Request,
    user: User = Depends(require(Permission.OPERATE_CAMERAS)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    cam = _get(db, camera_id)
    rt.stop_camera(cam.id)
    _start(rt, cam)
    audit(db, "camera.started", user, "camera", cam.id, None, client_ip(request))
    return camera_out(rt, cam)


@router.post("/{camera_id}/stop")
def stop_camera(
    camera_id: int,
    request: Request,
    user: User = Depends(require(Permission.OPERATE_CAMERAS)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> dict:
    cam = _get(db, camera_id)
    rt.stop_camera(cam.id)
    audit(db, "camera.stopped", user, "camera", cam.id, None, client_ip(request))
    return camera_out(rt, cam)


@router.get("/{camera_id}/snapshot")
def snapshot(
    camera_id: int,
    _: User = Depends(require(Permission.VIEW)),
    db: Session = Depends(get_db),
    rt: Runtime = Depends(get_runtime),
) -> Response:
    """Most recent real frame from the running camera worker (no synthetic placeholder)."""
    _get(db, camera_id)
    data = rt.manager.snapshot_jpeg(camera_id)
    if data is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No frame available (camera not running)")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
