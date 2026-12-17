"""SMTP email notifications (stdlib smtplib)."""

from __future__ import annotations

import smtplib
import ssl
from email.message import EmailMessage
from typing import Any

from sentinelvision.services.settings_service import EmailSettings


def build_message(cfg: EmailSettings, payload: dict[str, Any]) -> EmailMessage:
    msg = EmailMessage()
    sim = "[DEMO/SIMULATED] " if payload.get("is_simulated") else ""
    msg["Subject"] = (
        f"{sim}SentinelVision: possible {payload['category']} - {payload['camera_name']} "
        f"(incident #{payload['incident_id']}, review required)"
    )
    msg["From"] = cfg.from_addr
    msg["To"] = ", ".join(cfg.to_addrs)
    lines = [
        f"{sim}Possible detection requiring human review.",
        "",
        f"Event:        {payload['event']}",
        f"Incident ID:  {payload['incident_id']}",
        f"Camera:       {payload['camera_name']}",
        f"Category:     {payload['category']}",
        f"Model score:  {payload['model_score']}",
        f"First seen:   {payload['first_seen_at']}",
        f"Review state: {payload['review_status']}",
        f"Evidence:     {payload['evidence_reference']} (login required)",
        "",
        payload["notice"],
    ]
    msg.set_content("\n".join(lines))
    return msg


def send_email(cfg: EmailSettings, payload: dict[str, Any], timeout: float = 15.0) -> None:
    if not cfg.smtp_host or not cfg.from_addr or not cfg.to_addrs:
        raise ValueError("Email channel is not fully configured")
    msg = build_message(cfg, payload)
    ctx = ssl.create_default_context()
    if cfg.security == "ssl":
        server: smtplib.SMTP = smtplib.SMTP_SSL(cfg.smtp_host, cfg.smtp_port, timeout=timeout, context=ctx)
    else:
        server = smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=timeout)
    with server:
        if cfg.security == "starttls":
            server.starttls(context=ctx)
        if cfg.username and cfg.password:
            server.login(cfg.username, cfg.password)
        server.send_message(msg)
