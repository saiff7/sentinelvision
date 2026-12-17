"""Authenticated webhooks.

Each request carries ``X-SentinelVision-Timestamp`` (unix seconds) and
``X-SentinelVision-Signature: sha256=<hex>`` where the HMAC-SHA256 key is the configured
secret and the message is ``f"{timestamp}.{raw_body}"``. Receivers should reject stale
timestamps (e.g. > 5 minutes) to prevent replay.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Any

import httpx

from sentinelvision.services.settings_service import WebhookSettings


def sign(secret: str, timestamp: str, body: bytes) -> str:
    mac = hmac.new(secret.encode(), f"{timestamp}.".encode() + body, hashlib.sha256)
    return "sha256=" + mac.hexdigest()


def verify(secret: str, timestamp: str, body: bytes, signature: str, max_age_s: int = 300) -> bool:
    try:
        if abs(time.time() - int(timestamp)) > max_age_s:
            return False
    except ValueError:
        return False
    return hmac.compare_digest(sign(secret, timestamp, body), signature)


def send_webhook(cfg: WebhookSettings, payload: dict[str, Any], client: httpx.Client | None = None) -> int:
    if not cfg.url:
        raise ValueError("Webhook URL is not configured")
    if not cfg.secret:
        raise ValueError("Webhook secret is required (requests are always signed)")
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    ts = str(int(time.time()))
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "SentinelVision-Webhook/0.1",
        "X-SentinelVision-Timestamp": ts,
        "X-SentinelVision-Signature": sign(cfg.secret, ts, body),
    }
    own = client is None
    client = client or httpx.Client(timeout=cfg.timeout_s, follow_redirects=False)
    try:
        r = client.post(cfg.url, content=body, headers=headers)
        r.raise_for_status()
        return r.status_code
    finally:
        if own:
            client.close()
