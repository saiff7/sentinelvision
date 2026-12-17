"""ONNX Runtime detector driven by a model manifest.

load() performs, in order: manifest parse + schema validation, weights existence and
SHA-256 check, session creation with requested providers (CoreML first when available,
CPU always as fallback), input/output name and rank validation against the manifest,
and one warm-up inference whose output shapes are checked. Any failure leaves the
detector in UNAVAILABLE/ERROR state with a clear message; it never fabricates output.
"""

from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from sentinelvision.vision import providers as prov
from sentinelvision.vision.base import Detector, DetectorUnavailableError
from sentinelvision.vision.manifest import (
    LoadedManifest,
    ManifestError,
    OutputFormat,
    load_manifest,
    verify_weights,
)
from sentinelvision.vision.postprocessing import postprocess
from sentinelvision.vision.preprocessing import preprocess
from sentinelvision.vision.types import BoundingBox, Detection, DetectorHealth, DetectorState

log = logging.getLogger(__name__)


class ONNXRuntimeDetector(Detector):
    name = "ONNXRuntimeDetector"

    def __init__(
        self,
        manifest_path: Path,
        prefer_coreml: bool = True,
        score_threshold: float | None = None,
        intra_op_threads: int = 0,
        coreml_cache_dir: str | None = None,
    ):
        self.manifest_path = Path(manifest_path)
        self.prefer_coreml = prefer_coreml
        self._threshold_override = score_threshold
        self.intra_op_threads = intra_op_threads
        self.coreml_cache_dir = coreml_cache_dir
        self._lm: LoadedManifest | None = None
        self._session = None
        self._state = DetectorState.NOT_LOADED
        self._message: str | None = None
        self._requested: list[str] = []
        self._active: list[str] = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        try:
            self._lm = load_manifest(self.manifest_path)
        except ManifestError as exc:
            self._fail(DetectorState.UNAVAILABLE, str(exc))
            return
        try:
            verify_weights(self._lm)
        except ManifestError as exc:
            self._fail(DetectorState.UNAVAILABLE, str(exc))
            return
        try:
            self._create_session()
            self._validate_io()
            self._warmup()
        except Exception as exc:  # noqa: BLE001 - surface any ORT/model failure as state
            self._session = None
            self._fail(DetectorState.ERROR, f"Model failed validation: {exc}")
            return
        self._state = DetectorState.READY
        m = self._lm.manifest
        self._message = f"Loaded {m.name} {m.version}; validation_status={m.validation_status}"
        log.info("%s; providers=%s", self._message, self._active)

    def _fail(self, state: DetectorState, msg: str) -> None:
        self._state = state
        self._message = msg
        log.warning("ONNX detector not available: %s", msg)

    def _create_session(self) -> None:
        import onnxruntime as ort

        assert self._lm is not None
        so = ort.SessionOptions()
        if self.intra_op_threads > 0:
            so.intra_op_num_threads = self.intra_op_threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        requested = prov.select_providers(self.prefer_coreml, self.coreml_cache_dir)
        self._requested = prov.provider_names(requested)
        try:
            self._session = ort.InferenceSession(str(self._lm.weights_path), sess_options=so, providers=requested)
        except Exception as exc:  # noqa: BLE001
            if prov.COREML in self._requested:
                log.warning("CoreML session creation failed (%s); retrying CPU only", exc)
                self._requested = [prov.CPU]
                self._session = ort.InferenceSession(str(self._lm.weights_path), sess_options=so, providers=[prov.CPU])
            else:
                raise
        self._active = list(self._session.get_providers())

    def _validate_io(self) -> None:
        assert self._lm is not None and self._session is not None
        m = self._lm.manifest
        inputs = {i.name: i for i in self._session.get_inputs()}
        if m.input.name not in inputs:
            raise ManifestError(f"Input '{m.input.name}' not in model inputs {list(inputs)}")
        shape = inputs[m.input.name].shape
        if len(shape) != 4:
            raise ManifestError(f"Image input must be rank 4 (NCHW); model has {shape}")
        if isinstance(shape[1], int) and shape[1] != 3:
            raise ManifestError(f"Image input must have 3 channels; model has {shape}")
        for dim, want in ((shape[2], m.input.height), (shape[3], m.input.width)):
            if isinstance(dim, int) and dim != want:
                raise ManifestError(f"Manifest input size {m.input.height}x{m.input.width} != model {shape}")
        if inputs[m.input.name].type != "tensor(float)":
            raise ManifestError(f"Image input must be float32; model has {inputs[m.input.name].type}")
        expected_inputs = {m.input.name} | ({m.input.orig_size_input} if m.input.orig_size_input else set())
        if m.output.format == OutputFormat.RTDETR_POSTPROCESSED and not m.input.orig_size_input:
            raise ManifestError("rtdetr_postprocessed format requires input.orig_size_input")
        if set(inputs) != expected_inputs:
            raise ManifestError(f"Model inputs {sorted(inputs)} != manifest inputs {sorted(expected_inputs)}")
        outputs = [o.name for o in self._session.get_outputs()]
        missing = [n for n in m.output.names if n not in outputs]
        if missing:
            raise ManifestError(f"Outputs {missing} not in model outputs {outputs}")

    def _feed(self, x: np.ndarray, w: int, h: int) -> dict[str, np.ndarray]:
        assert self._lm is not None
        m = self._lm.manifest
        feed = {m.input.name: x}
        if m.input.orig_size_input:
            feed[m.input.orig_size_input] = np.array([[w, h]], dtype=np.int64)
        return feed

    def _run(self, frame: np.ndarray) -> tuple[dict[str, np.ndarray], object]:
        assert self._lm is not None and self._session is not None
        m = self._lm.manifest
        x, tr = preprocess(frame, m.input)
        h, w = frame.shape[:2]
        with self._lock:  # InferenceSession.run is thread-safe, but serialise for predictable latency
            outs = self._session.run(m.output.names, self._feed(x, w, h))
        return dict(zip(m.output.names, outs, strict=True)), tr

    def _warmup(self) -> None:
        assert self._lm is not None
        m = self._lm.manifest
        dummy = np.zeros((m.input.height, m.input.width, 3), dtype=np.uint8)
        outs, tr = self._run(dummy)
        postprocess(outs, m.output, tr, threshold=1.1)  # validates shapes; keeps nothing
        if m.output.format == OutputFormat.DETR_LOGITS:
            n_classes = outs[m.output.names[0]].shape[-1]
            if m.output.score_activation == "softmax" and m.output.softmax_has_background:
                n_classes -= 1
            bad = [i for i in m.label_map if i >= n_classes]
            if bad:
                raise ManifestError(f"label_map indices {bad} exceed model class count {n_classes}")

    # --------------------------------------------------------------- predict
    @property
    def threshold(self) -> float:
        if self._threshold_override is not None:
            return self._threshold_override
        return self._lm.manifest.default_score_threshold if self._lm else 0.5

    def set_threshold(self, value: float | None) -> None:
        self._threshold_override = value

    def predict(self, frame: np.ndarray) -> list[Detection]:
        if self._state != DetectorState.READY or self._lm is None:
            raise DetectorUnavailableError(self._message or "ONNX model not loaded")
        m = self._lm.manifest
        outs, tr = self._run(frame)
        labels, scores, boxes = postprocess(outs, m.output, tr, self.threshold)
        now = datetime.now(UTC)
        backend = self._active[0] if self._active else "unknown"
        dets: list[Detection] = []
        for lab, sc, b in zip(labels, scores, boxes, strict=True):
            cls = m.label_map.get(int(lab))
            if cls is None:
                continue
            dets.append(
                Detection(
                    class_name=cls,
                    confidence=float(sc),
                    bounding_box=BoundingBox(*(float(v) for v in b)),
                    model_version=f"{m.name}:{m.version}",
                    inference_backend=f"onnxruntime/{backend}",
                    timestamp=now,
                    is_simulated=False,
                )
            )
        return dets

    def health(self) -> DetectorHealth:
        m = self._lm.manifest if self._lm else None
        return DetectorHealth(
            state=self._state,
            detector_type="onnx",
            model_name=m.name if m else None,
            model_version=m.version if m else None,
            is_simulated=False,
            requested_providers=list(self._requested),
            active_providers=list(self._active),
            available_providers=prov.available_providers(),
            classes=m.classes if m else [],
            validation_status=m.validation_status if m else None,
            message=self._message,
        )

    @property
    def manifest(self):
        return self._lm.manifest if self._lm else None

    def close(self) -> None:
        self._session = None
        self._state = DetectorState.CLOSED
