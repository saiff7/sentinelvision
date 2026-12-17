"""Runtime (database-backed) settings: detection thresholds, privacy/retention, alerts.

Defaults come from ``configs/alerts.yaml`` and ``configs/privacy.yaml`` (when present)
and the models below. Secrets (SMTP password, webhook secret) are stored encrypted and
are never returned by the API - only ``has_*`` flags.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.orm import Session

from sentinelvision.auth.crypto import SecretBox
from sentinelvision.db.models import SystemSetting
from sentinelvision.events.engine import EngineConfig

log = logging.getLogger(__name__)


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PrivacySettings(_M):
    store_evidence: bool = True
    evidence_retention_days: int = Field(default=30, ge=1, le=3650)
    keep_reviewed_positive_evidence: bool = True  # VERIFIED / ESCALATED keep evidence past retention
    snapshot_max_width: int = Field(default=1920, ge=320, le=7680)


class EmailSettings(_M):
    enabled: bool = False
    smtp_host: str = ""
    smtp_port: int = Field(default=587, ge=1, le=65535)
    security: str = "starttls"  # starttls | ssl | none
    username: str = ""
    password: str | None = Field(default=None, exclude=True)  # write-only
    from_addr: str = ""
    to_addrs: list[str] = Field(default_factory=list)

    @field_validator("security")
    @classmethod
    def _sec(cls, v: str) -> str:
        if v not in {"starttls", "ssl", "none"}:
            raise ValueError("security must be starttls, ssl or none")
        return v


class WebhookSettings(_M):
    enabled: bool = False
    url: str = ""
    secret: str | None = Field(default=None, exclude=True)  # write-only; HMAC-SHA256 signing key
    timeout_s: float = Field(default=5.0, gt=0, le=60)

    @field_validator("url")
    @classmethod
    def _url(cls, v: str) -> str:
        if v and not (v.startswith("https://") or v.startswith("http://")):
            raise ValueError("webhook url must be http(s)")
        return v


class AlertSettings(_M):
    in_app: bool = True
    notify_on: list[str] = Field(default_factory=lambda: ["incident.created", "incident.escalated"])
    include_simulated: bool = False  # external channels ignore DEMO incidents unless enabled
    email: EmailSettings = Field(default_factory=EmailSettings)
    webhook: WebhookSettings = Field(default_factory=WebhookSettings)


class RuntimeSettings(_M):
    detection: EngineConfig = Field(default_factory=EngineConfig)
    privacy: PrivacySettings = Field(default_factory=PrivacySettings)
    alerts: AlertSettings = Field(default_factory=AlertSettings)


_SECRET_FIELDS = {("alerts", "email", "password"), ("alerts", "webhook", "secret")}


def _yaml_defaults(configs_dir: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not configs_dir:
        return out
    for key, fname in (("alerts", "alerts.yaml"), ("privacy", "privacy.yaml")):
        p = configs_dir / fname
        if p.is_file():
            data = yaml.safe_load(p.read_text()) or {}
            if isinstance(data, dict):
                out[key] = data
    det = configs_dir / "default.yaml"
    if det.is_file():
        data = yaml.safe_load(det.read_text()) or {}
        if isinstance(data, dict) and isinstance(data.get("detection"), dict):
            out["detection"] = data["detection"]
    return out


def _deep_merge(base: dict, upd: dict) -> dict:
    out = dict(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class SettingsService:
    KEY = "runtime"

    def __init__(self, box: SecretBox, configs_dir: Path | None = None):
        self.box = box
        self.configs_dir = configs_dir

    def _raw(self, db: Session) -> dict[str, Any]:
        row = db.get(SystemSetting, self.KEY)
        stored = row.value if row else {}
        # deepcopy: callers mutate the result; never alias the ORM-held JSON value.
        return copy.deepcopy(_deep_merge(_yaml_defaults(self.configs_dir), stored or {}))

    def load(self, db: Session) -> RuntimeSettings:
        raw = self._raw(db)
        # Decrypt secrets into the model (in memory only).
        for path in _SECRET_FIELDS:
            node = raw
            for p in path[:-1]:
                node = node.setdefault(p, {})
            enc = node.pop(path[-1] + "_enc", None)
            node.pop(path[-1], None)
            if enc:
                try:
                    node[path[-1]] = self.box.decrypt(enc)
                except ValueError:
                    log.error("Stored secret %s cannot be decrypted; ignoring", ".".join(path))
        return RuntimeSettings.model_validate(raw)

    def public_view(self, db: Session) -> dict[str, Any]:
        s = self.load(db)
        d = s.model_dump()
        d["alerts"]["email"]["has_password"] = bool(s.alerts.email.password)
        d["alerts"]["webhook"]["has_secret"] = bool(s.alerts.webhook.secret)
        return d

    def update(self, db: Session, patch: dict[str, Any], actor: str) -> RuntimeSettings:
        current = self._raw(db)
        # Pull secrets out of the patch for separate, encrypted storage.
        secrets: dict[tuple, str | None] = {}
        for path in _SECRET_FIELDS:
            node = patch
            for p in path[:-1]:
                node = node.get(p) if isinstance(node, dict) else None
                if node is None:
                    break
            if isinstance(node, dict) and path[-1] in node:
                secrets[path] = node.pop(path[-1])
        merged = _deep_merge(current, patch)
        # Validate (secrets excluded, *_enc keys stripped for validation).
        probe = copy.deepcopy(merged)
        for path in _SECRET_FIELDS:
            node = probe
            for p in path[:-1]:
                node = node.setdefault(p, {})
            node.pop(path[-1] + "_enc", None)
        RuntimeSettings.model_validate(probe)
        for path, value in secrets.items():
            node = merged
            for p in path[:-1]:
                node = node.setdefault(p, {})
            node.pop(path[-1], None)
            if value:
                node[path[-1] + "_enc"] = self.box.encrypt(value)
            else:
                node.pop(path[-1] + "_enc", None)
        row = db.get(SystemSetting, self.KEY)
        if row is None:
            row = SystemSetting(key=self.KEY, value=merged, updated_by=actor)
            db.add(row)
        else:
            row.value = merged
            row.updated_by = actor
        db.flush()
        return self.load(db)
