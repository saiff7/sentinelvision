"""Local video file source (MP4 and any container the bundled FFmpeg can read)."""

from __future__ import annotations

from pathlib import Path

import cv2

from sentinelvision.camera.sources.base import SourceError, SourceInfo
from sentinelvision.camera.sources.opencv_capture import OpenCVCaptureSource

ALLOWED_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}


def resolve_media_path(media_dir: Path, relative: str) -> Path:
    """Resolve a user-supplied path strictly inside ``media_dir`` (no traversal, no symlink escape)."""
    base = media_dir.resolve()
    candidate = (base / relative).resolve()
    if base != candidate and base not in candidate.parents:
        raise SourceError("File path must be inside the configured media directory")
    if candidate.suffix.lower() not in ALLOWED_SUFFIXES:
        raise SourceError(f"Unsupported video file type: {candidate.suffix or '(none)'}")
    return candidate


class FileSource(OpenCVCaptureSource):
    is_live = False

    def __init__(self, path: Path, display_name: str | None = None):
        self.path = Path(path)
        self.display_name = display_name or self.path.name
        super().__init__(str(self.path), cv2.CAP_FFMPEG)

    def open(self) -> SourceInfo:
        if not self.path.is_file():
            raise SourceError(f"Video file not found: {self.display_name}")
        return super().open()

    def describe(self) -> str:
        return f"file:{self.display_name}"
