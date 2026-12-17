"""Application runtime: wires DB, cameras, detector, scheduler, events, evidence and alerts."""

from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select

from sentinelvision.alerts.dispatcher import AlertDispatcher
from sentinelvision.alerts.payload import incident_payload
from sentinelvision.auth.crypto import SecretBox
from sentinelvision.auth.sessions import purge_expired
from sentinelvision.camera.frame_queue import Frame
from sentinelvision.camera.manager import CameraManager, CameraSpec, ManagerConfig
from sentinelvision.camera.sources.rtsp_source import configure_ffmpeg_transport
from sentinelvision.camera.worker import CameraStatus
from sentinelvision.config import Settings
from sentinelvision.db.models import Camera, Incident, utcnow
from sentinelvision.db.session import Database
from sentinelvision.events.bus import EventBus
from sentinelvision.events.engine import ActionType, EventEngine
from sentinelvision.services.audit import audit
from sentinelvision.services.incidents import IncidentSink, purge_expired_evidence
from sentinelvision.services.settings_service import RuntimeSettings, SettingsService
from sentinelvision.storage.evidence import EvidenceStore
from sentinelvision.vision.base import Detector
from sentinelvision.vision.factory import build_detector
from sentinelvision.vision.scheduler import InferenceScheduler
from sentinelvision.vision.types import Detection, DetectorState

log = logging.getLogger(__name__)


class Runtime:
    def __init__(self, settings: Settings, detector: Detector | None = None):
        self.settings = settings
        settings.ensure_dirs()
        self.db = Database(settings.resolved_database_url)
        self.box = SecretBox.from_settings(settings.encryption_key, settings.resolved_secret_key_file)
        configs_dir = Path(settings.configs_dir).resolve()
        self.settings_service = SettingsService(self.box, configs_dir if configs_dir.is_dir() else None)
        self.bus = EventBus()
        self.evidence = EvidenceStore(settings.resolved_evidence_dir)
        configure_ffmpeg_transport(settings.rtsp_transport)
        self.manager = CameraManager(
            ManagerConfig(
                media_dir=settings.resolved_media_dir,
                queue_size=settings.frame_queue_size,
                reconnect_initial_s=settings.reconnect_initial_s,
                reconnect_max_s=settings.reconnect_max_s,
                rtsp_open_timeout_ms=settings.rtsp_open_timeout_ms,
                rtsp_read_timeout_ms=settings.rtsp_read_timeout_ms,
            ),
            on_status=self._on_camera_status,
        )
        self._detector = detector
        self.engine = EventEngine()
        self.alerts = AlertDispatcher(on_result=self._on_alert_result)
        self._runtime_settings: RuntimeSettings = RuntimeSettings()
        self.sink = IncidentSink(
            self.db, self.evidence, self.bus.publish, self._notify, lambda: self._runtime_settings.privacy
        )
        self.scheduler: InferenceScheduler | None = None
        self._camera_names: dict[int, str] = {}
        self._maint_stop = threading.Event()
        self._maint: threading.Thread | None = None
        self.started_at = datetime.now(UTC)

    # ------------------------------------------------------------ lifecycle
    @property
    def detector(self) -> Detector:
        assert self._detector is not None
        return self._detector

    def start(self, start_cameras: bool | None = None) -> None:
        self.reload_runtime_settings()
        if self._detector is None:
            self._detector = build_detector(self.settings)
        elif self._detector.health().state == DetectorState.NOT_LOADED:
            self._detector.load()
        self.scheduler = InferenceScheduler(self.manager, lambda: self.detector, self._handle_frame)
        self.scheduler.start()
        if self.settings.start_cameras_on_boot if start_cameras is None else start_cameras:
            self.start_enabled_cameras()
        self._maint = threading.Thread(target=self._maintenance_loop, name="maintenance", daemon=True)
        self._maint.start()

    def shutdown(self) -> None:
        self._maint_stop.set()
        self.manager.stop_all()
        if self.scheduler:
            self.scheduler.stop()
        self.alerts.shutdown()
        if self._detector:
            self._detector.close()
        self.db.dispose()

    def reload_runtime_settings(self) -> RuntimeSettings:
        with self.db.session() as s:
            self._runtime_settings = self.settings_service.load(s)
        self.engine.update_config(self._runtime_settings.detection)
        self.evidence.max_width = self._runtime_settings.privacy.snapshot_max_width
        return self._runtime_settings

    @property
    def runtime_settings(self) -> RuntimeSettings:
        return self._runtime_settings

    @property
    def demo_mode(self) -> bool:
        return bool(self._detector and self._detector.is_simulated)

    # -------------------------------------------------------------- cameras
    def camera_spec(self, cam: Camera, realtime: bool = True) -> CameraSpec:
        return CameraSpec(
            id=cam.id,
            name=cam.name,
            source_type=cam.source_type,
            uri=cam.uri,
            username=self.box.decrypt(cam.username_enc),
            password=self.box.decrypt(cam.password_enc),
            sample_fps=cam.sample_fps,
            loop_file=cam.loop_file,
            realtime=realtime,
        )

    def start_camera(self, cam: Camera) -> None:
        self._camera_names[cam.id] = cam.name
        self.engine.reset_camera(cam.id)
        self.manager.start(self.camera_spec(cam))

    def stop_camera(self, camera_id: int) -> None:
        self.manager.stop(camera_id)
        self.engine.reset_camera(camera_id)

    def start_enabled_cameras(self) -> None:
        with self.db.session() as s:
            cams = list(s.scalars(select(Camera).where(Camera.enabled.is_(True))))
        for cam in cams:
            try:
                self.start_camera(cam)
            except Exception as exc:  # noqa: BLE001
                log.warning("Camera %s could not start: %s", cam.id, exc)
                self._on_camera_status(cam.id, CameraStatus.ERROR, str(exc))

    def _on_camera_status(self, camera_id: int, status: CameraStatus, error: str | None) -> None:
        try:
            with self.db.session() as s:
                cam = s.get(Camera, camera_id)
                if cam is not None:
                    cam.last_status = status.value
                    cam.last_error = error
                    if status == CameraStatus.ONLINE:
                        cam.last_seen_at = utcnow()
        except Exception:  # noqa: BLE001
            log.exception("Failed to persist camera status")
        self.bus.publish("camera.status", {"camera_id": camera_id, "status": status.value, "error": error})

    # ------------------------------------------------------------- pipeline
    def _handle_frame(self, frame: Frame, detections: list[Detection]) -> None:
        actions = self.engine.process(frame.camera_id, detections, frame.captured_at, frame.image)
        name = self._camera_names.get(frame.camera_id, f"camera-{frame.camera_id}")
        for act in actions:
            incident_id = self.sink.apply(act, name)
            if act.type == ActionType.CREATE and incident_id is not None:
                self.engine.attach_incident(act.event_id, incident_id)

    def _notify(self, event: str, inc: Incident) -> None:
        cfg = self._runtime_settings.alerts
        self.alerts.dispatch(event, incident_payload(event, inc), cfg)

    def _on_alert_result(self, channel: str, event: str, ok: bool, err: str | None, payload: dict) -> None:
        with self.db.session() as s:
            audit(
                s,
                "alert.sent" if ok else "alert.failed",
                "system",
                "incident",
                payload.get("incident_id"),
                {"channel": channel, "event": event, "error": err},
            )
        self.bus.publish("alert.result", {"channel": channel, "ok": ok, "incident_id": payload.get("incident_id")})

    # ---------------------------------------------------------- maintenance
    def run_maintenance(self) -> int:
        p = self._runtime_settings.privacy
        with self.db.session() as s:
            purge_expired(s)
            return purge_expired_evidence(
                s, self.evidence, p.evidence_retention_days, p.keep_reviewed_positive_evidence
            )

    def _maintenance_loop(self) -> None:
        while not self._maint_stop.wait(5):
            try:
                self.run_maintenance()
            except Exception:  # noqa: BLE001
                log.exception("maintenance failed")
            if self._maint_stop.wait(3600):
                return
