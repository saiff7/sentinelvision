"""RTSP/RTSPS source using OpenCV's bundled FFmpeg backend.

Credentials are injected into the URL only in memory at open time. The URL with
credentials is never logged, persisted, or returned by the API.
"""

from __future__ import annotations

import os
from urllib.parse import quote, urlsplit, urlunsplit

import cv2

from sentinelvision.camera.sources.base import SourceError
from sentinelvision.camera.sources.opencv_capture import OpenCVCaptureSource
from sentinelvision.logging_config import register_secret

ALLOWED_SCHEMES = {"rtsp", "rtsps"}


def split_credentials(uri: str) -> tuple[str, str | None, str | None]:
    """Strip user:pass@ from an RTSP URI. Returns (clean_uri, username, password)."""
    parts = urlsplit(uri)
    if parts.scheme.lower() not in ALLOWED_SCHEMES:
        raise SourceError("RTSP URI must start with rtsp:// or rtsps://")
    if not parts.hostname:
        raise SourceError("RTSP URI has no host")
    host = parts.hostname
    if ":" in host:  # IPv6
        host = f"[{host}]"
    netloc = host + (f":{parts.port}" if parts.port else "")
    clean = urlunsplit((parts.scheme.lower(), netloc, parts.path, parts.query, ""))
    from urllib.parse import unquote

    user = unquote(parts.username) if parts.username else None
    pw = unquote(parts.password) if parts.password else None
    return clean, user, pw


def build_url(clean_uri: str, username: str | None, password: str | None) -> str:
    if not username:
        return clean_uri
    parts = urlsplit(clean_uri)
    cred = quote(username, safe="") + (":" + quote(password, safe="") if password else "")
    return urlunsplit((parts.scheme, f"{cred}@{parts.netloc}", parts.path, parts.query, ""))


def configure_ffmpeg_transport(transport: str) -> None:
    """OpenCV reads FFmpeg capture options from this env var at open time (process-wide)."""
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{transport}"


class RTSPSource(OpenCVCaptureSource):
    is_live = True

    def __init__(
        self,
        clean_uri: str,
        username: str | None = None,
        password: str | None = None,
        open_timeout_ms: int = 10000,
        read_timeout_ms: int = 10000,
    ):
        self.clean_uri, _, _ = split_credentials(clean_uri)
        register_secret(password)
        register_secret(username)
        url = build_url(self.clean_uri, username, password)
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, open_timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, read_timeout_ms]
        super().__init__(url, cv2.CAP_FFMPEG, params)

    def describe(self) -> str:
        return f"rtsp:{self.clean_uri}"
