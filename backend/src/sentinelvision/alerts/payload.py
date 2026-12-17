"""Notification payload. Contains no media and no unauthenticated media URLs."""

from __future__ import annotations

from typing import Any

from sentinelvision.db.models import Incident

DISCLAIMER = (
    "Possible detection requiring human review. The score is a model output, not a "
    "probability that any person is dangerous. Verify before taking any action."
)


def incident_payload(event: str, inc: Incident, dashboard_base_url: str | None = None) -> dict[str, Any]:
    ref = f"/incidents/{inc.id}"
    return {
        "event": event,
        "incident_id": inc.id,
        "camera_name": inc.camera_name,
        "category": inc.category,
        "model_score": round(inc.max_score, 4),
        "first_seen_at": inc.first_seen_at.isoformat() if inc.first_seen_at else None,
        "review_status": inc.state,
        "is_simulated": inc.is_simulated,
        # A reference that requires dashboard login; never a direct image URL.
        "evidence_reference": (dashboard_base_url.rstrip("/") + ref) if dashboard_base_url else ref,
        "notice": DISCLAIMER,
    }
