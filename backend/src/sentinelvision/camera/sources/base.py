"""Common camera-source interface. Manufacturer-independent."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from sentinelvision.logging_config import redact


class SourceError(RuntimeError):
    """Raised when a source cannot be opened. The message is always credential-free."""

    def __init__(self, message: str):
        super().__init__(redact(message))


@dataclass
class SourceInfo:
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    backend: str | None = None
    frame_count: int | None = None


class CameraSource(ABC):
    #: live sources reconnect on failure; file sources end.
    is_live: bool = True

    @abstractmethod
    def open(self) -> SourceInfo: ...

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """Return the next BGR frame, or None at end-of-stream / read failure."""

    def position_ms(self) -> float | None:
        return None

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def describe(self) -> str:
        """Human-readable, credential-free description."""
