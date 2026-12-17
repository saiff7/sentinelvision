"""Temporal event engine. Independent of the detector and of persistence.

Groups repeated observations of the same category on the same camera into one short-lived,
camera-local event. It does not track people or identities: association is by
(camera, category, time) only. An event becomes an incident when either

* ``confirm_observations`` frames with score >= ``min_score`` occur within
  ``confirm_window_s`` (trigger ``temporal``), or
* a single frame reaches ``high_score_single_frame`` (trigger ``single_frame_high_score``),
  so a brief high-scoring candidate is preserved for human review.

Further observations update the same incident until no observation arrives for
``event_timeout_s``; only then can a new incident be opened. This is the
deduplication rule.
"""

from __future__ import annotations

import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

import numpy as np
from pydantic import BaseModel, Field

from sentinelvision.vision.types import Detection


class EngineConfig(BaseModel):
    min_score: float = Field(default=0.5, ge=0, le=1)
    confirm_observations: int = Field(default=2, ge=1, le=100)
    confirm_window_s: float = Field(default=5.0, gt=0, le=600)
    high_score_single_frame: float = Field(default=0.85, ge=0, le=1)
    event_timeout_s: float = Field(default=15.0, gt=0, le=3600)


class ActionType(StrEnum):
    CREATE = "create"
    UPDATE = "update"


@dataclass
class EngineAction:
    type: ActionType
    event_id: str
    camera_id: int
    detection: Detection  # best detection of this frame (UPDATE) or of the pending event (CREATE)
    frame: np.ndarray | None  # evidence frame for CREATE, or for UPDATE when the score improved
    trigger: str | None
    observation_count: int
    max_score: float
    first_seen: datetime
    last_seen: datetime
    incident_id: int | None = None


@dataclass
class _Event:
    event_id: str
    camera_id: int
    category: str
    first_seen: datetime
    last_seen: datetime
    recent: deque = field(default_factory=deque)  # timestamps of qualifying observations
    count: int = 0
    max_score: float = 0.0
    best: Detection | None = None
    best_frame: np.ndarray | None = None
    incident_id: int | None = None
    confirmed: bool = False


class EventEngine:
    def __init__(self, config: EngineConfig | None = None):
        self.config = config or EngineConfig()
        self._events: dict[tuple[int, str], _Event] = {}

    def update_config(self, config: EngineConfig) -> None:
        self.config = config

    def active_events(self) -> int:
        return len(self._events)

    def expire(self, now: datetime) -> list[str]:
        gone = [k for k, e in self._events.items() if (now - e.last_seen).total_seconds() > self.config.event_timeout_s]
        return [self._events.pop(k).event_id for k in gone]

    def reset_camera(self, camera_id: int) -> None:
        for k in [k for k in self._events if k[0] == camera_id]:
            del self._events[k]

    def attach_incident(self, event_id: str, incident_id: int) -> None:
        for e in self._events.values():
            if e.event_id == event_id:
                e.incident_id = incident_id
                return

    def process(
        self, camera_id: int, detections: list[Detection], ts: datetime, frame: np.ndarray | None = None
    ) -> list[EngineAction]:
        cfg = self.config
        self.expire(ts)
        best_per_class: dict[str, Detection] = {}
        for d in detections:
            if d.confidence < cfg.min_score:
                continue
            cur = best_per_class.get(d.class_name)
            if cur is None or d.confidence > cur.confidence:
                best_per_class[d.class_name] = d

        actions: list[EngineAction] = []
        for cls, det in best_per_class.items():
            key = (camera_id, cls)
            ev = self._events.get(key)
            if ev is None:
                ev = _Event(uuid.uuid4().hex, camera_id, cls, ts, ts)
                self._events[key] = ev
            ev.last_seen = ts
            ev.count += 1
            ev.recent.append(ts)
            while ev.recent and (ts - ev.recent[0]).total_seconds() > cfg.confirm_window_s:
                ev.recent.popleft()
            improved = det.confidence > ev.max_score
            if improved:
                ev.max_score = det.confidence
                ev.best = det
                if not ev.confirmed and frame is not None:
                    ev.best_frame = frame.copy()

            if not ev.confirmed:
                trigger = None
                if det.confidence >= cfg.high_score_single_frame:
                    trigger = "single_frame_high_score"
                elif len(ev.recent) >= cfg.confirm_observations:
                    trigger = "temporal"
                if trigger:
                    ev.confirmed = True
                    actions.append(
                        EngineAction(
                            ActionType.CREATE,
                            ev.event_id,
                            camera_id,
                            ev.best or det,
                            ev.best_frame if ev.best_frame is not None else frame,
                            trigger,
                            ev.count,
                            ev.max_score,
                            ev.first_seen,
                            ev.last_seen,
                        )
                    )
                    ev.best_frame = None  # evidence handed over; free memory
            else:
                actions.append(
                    EngineAction(
                        ActionType.UPDATE,
                        ev.event_id,
                        camera_id,
                        det,
                        frame.copy() if (improved and frame is not None) else None,
                        None,
                        ev.count,
                        ev.max_score,
                        ev.first_seen,
                        ev.last_seen,
                        ev.incident_id,
                    )
                )
        return actions
