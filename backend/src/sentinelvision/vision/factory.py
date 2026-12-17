"""Build the configured detector. A missing model yields an explicit UNAVAILABLE detector."""

from __future__ import annotations

import logging
import platform

from sentinelvision.config import DetectorMode, Settings
from sentinelvision.vision.backends.mock import MockDetector
from sentinelvision.vision.backends.null import UnavailableDetector
from sentinelvision.vision.backends.onnx_runtime import ONNXRuntimeDetector
from sentinelvision.vision.backends.tiled import TiledDetector
from sentinelvision.vision.base import Detector
from sentinelvision.vision.types import DetectorState

log = logging.getLogger(__name__)


def build_detector(settings: Settings) -> Detector:
    mode = settings.detector
    if mode == DetectorMode.MOCK:
        log.warning("DEMO MODE: MockDetector enabled. Detections are SIMULATED and are NOT firearm detection.")
        det: Detector = MockDetector(marker_class=settings.mock_marker_class)
    elif mode == DetectorMode.ONNX:
        cache = None
        if settings.prefer_coreml and platform.system() == "Darwin":
            cache_dir = (settings.data_dir / "coreml_cache").resolve()
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache = str(cache_dir)
        det = ONNXRuntimeDetector(
            settings.model_manifest,
            prefer_coreml=settings.prefer_coreml,
            intra_op_threads=settings.inference_threads,
            coreml_cache_dir=cache,
        )
    else:
        det = UnavailableDetector("Detection disabled (SV_DETECTOR=none)", "none", DetectorState.UNAVAILABLE)
    if settings.tiling != "off" and mode == DetectorMode.ONNX:
        cols, rows = (int(v) for v in settings.tiling.split("x"))
        det = TiledDetector(det, cols, rows, settings.tiling_overlap)
    det.load()
    return det
