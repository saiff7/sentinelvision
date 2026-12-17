"""Evidence snapshot storage and retention.

Snapshots are written as JPEG under the evidence directory with a SHA-256 digest recorded
in the database for integrity checks. Paths in the DB are relative; reads are confined
to the evidence directory. Only still images are stored - no video clips.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class EvidenceError(RuntimeError):
    pass


@dataclass
class StoredEvidence:
    relative_path: str
    sha256: str
    width: int
    height: int


class EvidenceStore:
    def __init__(self, root: Path, max_width: int = 1920, jpeg_quality: int = 90):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality

    def save(self, frame: np.ndarray, incident_id: int, at: datetime) -> tuple[StoredEvidence, float]:
        """Save a frame. Returns stored evidence and the scale factor applied (for bbox adjustment)."""
        h, w = frame.shape[:2]
        scale = 1.0
        if w > self.max_width:
            scale = self.max_width / w
            frame = cv2.resize(frame, (self.max_width, round(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise EvidenceError("JPEG encoding failed")
        data = buf.tobytes()
        rel = Path(at.strftime("%Y/%m/%d")) / f"incident-{incident_id}-{uuid.uuid4().hex[:12]}.jpg"
        dest = self.root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o640)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, dest)
        return StoredEvidence(rel.as_posix(), hashlib.sha256(data).hexdigest(), frame.shape[1], frame.shape[0]), scale

    def resolve(self, relative_path: str) -> Path:
        p = (self.root / relative_path).resolve()
        if self.root not in p.parents:
            raise EvidenceError("Evidence path escapes evidence directory")
        return p

    def verify(self, relative_path: str, sha256: str | None) -> bool:
        p = self.resolve(relative_path)
        if not p.is_file() or not sha256:
            return False
        return hashlib.sha256(p.read_bytes()).hexdigest() == sha256

    def delete(self, relative_path: str) -> bool:
        p = self.resolve(relative_path)
        if p.is_file():
            p.unlink()
            return True
        return False
