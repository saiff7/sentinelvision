"""Application configuration.

Precedence (highest first): environment variables (``SV_*``), ``.env`` file,
the YAML file named by ``SV_CONFIG_FILE`` (default ``configs/default.yaml`` if present),
then the defaults below.

Relative paths are resolved against the current working directory. The provided
scripts always run from the repository root.
"""

from __future__ import annotations

import os
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)


class DetectorMode(StrEnum):
    ONNX = "onnx"  # Real ONNX Runtime model described by a manifest.
    MOCK = "mock"  # DEMO ONLY synthetic-marker detector. Never real AI.
    NONE = "none"  # No detector; cameras stream, no detections.


def _yaml_path() -> Path | None:
    raw = os.environ.get("SV_CONFIG_FILE", "configs/default.yaml")
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_file() else None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SV_", env_file=".env", extra="ignore")

    # --- paths ---
    data_dir: Path = Path("data")
    configs_dir: Path = Path("configs")  # alerts.yaml / privacy.yaml / default.yaml defaults
    database_url: str | None = None  # defaults to sqlite in data_dir
    evidence_dir: Path | None = None  # defaults to data_dir/evidence
    media_dir: Path | None = None  # file sources must live under this directory
    secret_key_file: Path | None = None  # Fernet key; defaults to data_dir/secret.key
    encryption_key: str | None = Field(default=None, repr=False)  # overrides key file

    # --- server ---
    host: str = "127.0.0.1"
    port: int = 8000
    auto_migrate: bool = True
    cookie_secure: bool = False  # set true behind HTTPS
    session_ttl_hours: int = 12
    session_idle_minutes: int = 60
    login_max_failures: int = 5
    login_lockout_minutes: int = 15
    log_level: str = "INFO"
    serve_frontend_dir: Path | None = None  # optional built frontend to serve

    # --- vision ---
    detector: DetectorMode = DetectorMode.ONNX
    model_manifest: Path = Path("model/manifest.yaml")
    prefer_coreml: bool = True
    inference_threads: int = 0  # 0 = ORT default
    mock_marker_class: str = "handgun"  # class name reported by the DEMO marker detector
    tiling: str = "off"  # "off" or "CxR" (e.g. "2x1"): extra inference on overlapping crops for small objects
    tiling_overlap: float = 0.2

    @field_validator("tiling")
    @classmethod
    def _tiling(cls, v: str) -> str:
        if v != "off":
            c, _, r = v.partition("x")
            if not (c.isdigit() and r.isdigit() and 1 <= int(c) <= 4 and 1 <= int(r) <= 4):
                raise ValueError("tiling must be 'off' or CxR with 1-4 columns/rows, e.g. 2x1")
        return v

    # --- cameras / workers ---
    start_cameras_on_boot: bool = True
    frame_queue_size: int = 2
    default_sample_fps: float = 2.0
    reconnect_initial_s: float = 1.0
    reconnect_max_s: float = 60.0
    rtsp_open_timeout_ms: int = 10000
    rtsp_read_timeout_ms: int = 10000
    rtsp_transport: str = "tcp"

    @field_validator("rtsp_transport")
    @classmethod
    def _transport(cls, v: str) -> str:
        if v not in {"tcp", "udp"}:
            raise ValueError("rtsp_transport must be tcp or udp")
        return v

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings, dotenv_settings]
        yp = _yaml_path()
        if yp is not None:
            sources.append(YamlConfigSettingsSource(settings_cls, yaml_file=yp, yaml_config_section="server"))
        sources.append(file_secret_settings)
        return tuple(sources)

    # --- derived ---
    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{(self.data_dir / 'sentinelvision.db').resolve()}"

    @property
    def resolved_evidence_dir(self) -> Path:
        return (self.evidence_dir or self.data_dir / "evidence").resolve()

    @property
    def resolved_media_dir(self) -> Path:
        return (self.media_dir or self.data_dir / "media").resolve()

    @property
    def resolved_secret_key_file(self) -> Path:
        return (self.secret_key_file or self.data_dir / "secret.key").resolve()

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.resolved_evidence_dir, self.resolved_media_dir):
            Path(d).mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
