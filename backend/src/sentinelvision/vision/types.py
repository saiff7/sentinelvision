"""Detector-independent data types."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum

# The only detection categories SentinelVision reports. See model/labels.yaml.
CANONICAL_CLASSES: tuple[str, ...] = ("handgun", "long_gun")


@dataclass(frozen=True)
class BoundingBox:
    """Pixel coordinates in the original frame: top-left (x1, y1), bottom-right (x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def iou(self, other: BoundingBox) -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def clip(self, width: int, height: int) -> BoundingBox:
        return BoundingBox(
            min(max(self.x1, 0.0), width),
            min(max(self.y1, 0.0), height),
            min(max(self.x2, 0.0), width),
            min(max(self.y2, 0.0), height),
        )

    def to_dict(self) -> dict[str, float]:
        return {k: round(v, 2) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float  # model score in [0, 1]; NOT a probability that a person is dangerous
    bounding_box: BoundingBox
    model_version: str
    inference_backend: str
    timestamp: datetime
    is_simulated: bool = False  # True only for the DEMO mock detector


class DetectorState(StrEnum):
    NOT_LOADED = "not_loaded"
    READY = "ready"
    UNAVAILABLE = "unavailable"  # e.g. missing weights - explicit, never faked
    ERROR = "error"
    CLOSED = "closed"


@dataclass
class DetectorHealth:
    state: DetectorState
    detector_type: str
    model_name: str | None = None
    model_version: str | None = None
    is_simulated: bool = False
    requested_providers: list[str] = field(default_factory=list)
    active_providers: list[str] = field(default_factory=list)
    available_providers: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    validation_status: str | None = None  # from manifest: "unvalidated" / "validated"
    message: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["state"] = self.state.value
        return d
