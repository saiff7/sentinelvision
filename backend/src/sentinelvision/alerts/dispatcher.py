"""Dispatches incident notifications to configured channels off the inference thread.

In-app notifications are the SSE events published by the incident service. External
channels (email, webhook) are disabled by default and never contact emergency services.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from sentinelvision.alerts.email_channel import send_email
from sentinelvision.alerts.webhook_channel import send_webhook
from sentinelvision.logging_config import redact
from sentinelvision.services.settings_service import AlertSettings

log = logging.getLogger(__name__)

ResultCallback = Callable[[str, str, bool, str | None, dict[str, Any]], None]


class AlertDispatcher:
    def __init__(self, on_result: ResultCallback | None = None, max_workers: int = 2):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="alerts")
        self._on_result = on_result
        self.sent = 0
        self.failed = 0

    def dispatch(self, event: str, payload: dict[str, Any], cfg: AlertSettings, wait: bool = False) -> list:
        if event not in cfg.notify_on:
            return []
        if payload.get("is_simulated") and not cfg.include_simulated:
            return []
        futures = []
        if cfg.email.enabled:
            futures.append(
                self._pool.submit(self._run, "email", event, payload, lambda: send_email(cfg.email, payload))
            )
        if cfg.webhook.enabled:
            futures.append(
                self._pool.submit(self._run, "webhook", event, payload, lambda: send_webhook(cfg.webhook, payload))
            )
        if wait:
            for f in futures:
                f.result()
        return futures

    def _run(self, channel: str, event: str, payload: dict[str, Any], fn: Callable[[], Any]) -> None:
        try:
            fn()
            self.sent += 1
            ok, err = True, None
        except Exception as exc:  # noqa: BLE001 - report any delivery failure
            self.failed += 1
            ok, err = False, redact(f"{type(exc).__name__}: {exc}")[:300]
            log.warning("Notification via %s failed for incident %s: %s", channel, payload.get("incident_id"), err)
        if self._on_result:
            try:
                self._on_result(channel, event, ok, err, payload)
            except Exception:  # noqa: BLE001
                log.exception("alert result callback failed")

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=False)
