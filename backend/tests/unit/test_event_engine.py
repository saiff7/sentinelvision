from datetime import UTC, datetime, timedelta

import numpy as np

from sentinelvision.events.engine import ActionType, EngineConfig, EventEngine
from sentinelvision.vision.types import BoundingBox, Detection

T0 = datetime(2026, 1, 1, tzinfo=UTC)
FRAME = np.zeros((10, 10, 3), np.uint8)


def det(score: float, cls: str = "handgun") -> Detection:
    return Detection(cls, score, BoundingBox(1, 1, 5, 5), "m:1", "test", T0)


def cfg(**kw) -> EngineConfig:
    base = dict(
        min_score=0.5, confirm_observations=3, confirm_window_s=5, high_score_single_frame=0.9, event_timeout_s=10
    )
    base.update(kw)
    return EngineConfig(**base)


def test_temporal_confirmation_requires_n_observations():
    e = EventEngine(cfg())
    assert e.process(1, [det(0.6)], T0, FRAME) == []
    assert e.process(1, [det(0.7)], T0 + timedelta(seconds=1), FRAME) == []
    acts = e.process(1, [det(0.65)], T0 + timedelta(seconds=2), FRAME)
    assert len(acts) == 1 and acts[0].type == ActionType.CREATE
    assert acts[0].trigger == "temporal"
    assert acts[0].max_score == 0.7  # evidence is the best pending observation
    assert acts[0].frame is not None


def test_observations_outside_window_do_not_confirm():
    e = EventEngine(cfg(event_timeout_s=60))
    e.process(1, [det(0.6)], T0, FRAME)
    e.process(1, [det(0.6)], T0 + timedelta(seconds=6), FRAME)
    assert e.process(1, [det(0.6)], T0 + timedelta(seconds=12), FRAME) == []


def test_single_high_score_frame_preserved():
    e = EventEngine(cfg())
    acts = e.process(1, [det(0.95)], T0, FRAME)
    assert len(acts) == 1 and acts[0].trigger == "single_frame_high_score"


def test_below_min_score_ignored():
    e = EventEngine(cfg())
    for i in range(10):
        assert e.process(1, [det(0.3)], T0 + timedelta(seconds=i), FRAME) == []
    assert e.active_events() == 0


def test_deduplication_until_timeout():
    e = EventEngine(cfg(confirm_observations=1))
    a = e.process(1, [det(0.6)], T0, FRAME)
    assert a[0].type == ActionType.CREATE
    e.attach_incident(a[0].event_id, 42)
    for i in range(1, 8):
        acts = e.process(1, [det(0.6)], T0 + timedelta(seconds=i), FRAME)
        assert [x.type for x in acts] == [ActionType.UPDATE]
        assert acts[0].incident_id == 42
        assert acts[0].observation_count == i + 1
    # gap longer than timeout -> new event / incident
    acts = e.process(1, [det(0.6)], T0 + timedelta(seconds=30), FRAME)
    assert acts[0].type == ActionType.CREATE and acts[0].event_id != a[0].event_id


def test_update_carries_frame_only_when_score_improves():
    e = EventEngine(cfg(confirm_observations=1))
    a = e.process(1, [det(0.6)], T0, FRAME)
    e.attach_incident(a[0].event_id, 1)
    assert e.process(1, [det(0.55)], T0 + timedelta(seconds=1), FRAME)[0].frame is None
    up = e.process(1, [det(0.8)], T0 + timedelta(seconds=2), FRAME)[0]
    assert up.frame is not None and up.max_score == 0.8


def test_cameras_and_classes_are_independent():
    e = EventEngine(cfg(confirm_observations=1))
    a1 = e.process(1, [det(0.6, "handgun"), det(0.7, "long_gun")], T0, FRAME)
    a2 = e.process(2, [det(0.6)], T0, FRAME)
    assert len(a1) == 2 and len(a2) == 1
    assert len({x.event_id for x in a1 + a2}) == 3


def test_multiple_boxes_same_class_count_as_one_observation():
    e = EventEngine(cfg(confirm_observations=2))
    assert e.process(1, [det(0.6), det(0.7), det(0.65)], T0, FRAME) == []


def test_reset_camera():
    e = EventEngine(cfg())
    e.process(1, [det(0.6)], T0, FRAME)
    e.reset_camera(1)
    assert e.active_events() == 0
