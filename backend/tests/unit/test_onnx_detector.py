import platform

import numpy as np
import pytest

from onnx_models import detr_logits_model, rtdetr_postprocessed_model, write_manifest
from sentinelvision.vision.backends.onnx_runtime import ONNXRuntimeDetector
from sentinelvision.vision.base import DetectorUnavailableError
from sentinelvision.vision.manifest import ManifestError, load_manifest
from sentinelvision.vision.providers import COREML, CPU, available_providers
from sentinelvision.vision.types import DetectorState

FRAME = np.zeros((480, 640, 3), np.uint8)


@pytest.fixture
def rtdetr(tmp_path):
    sha = rtdetr_postprocessed_model(
        tmp_path / "m.onnx",
        64,
        labels=[0, 1, 2, 1],
        norm_boxes=[[0.1, 0.1, 0.2, 0.3], [0.5, 0.5, 0.75, 1.0], [0, 0, 1, 1], [0, 0, 0.1, 0.1]],
        scores=[0.9, 0.6, 0.99, 0.2],
    )
    return write_manifest(
        tmp_path / "manifest.yaml", "m.onnx", sha, "rtdetr_postprocessed", 64, {0: "handgun", 1: "long_gun"}
    )


def test_missing_manifest_is_explicit_unavailable(tmp_path):
    d = ONNXRuntimeDetector(tmp_path / "nope.yaml", prefer_coreml=False)
    d.load()
    h = d.health()
    assert h.state == DetectorState.UNAVAILABLE and "not found" in h.message
    with pytest.raises(DetectorUnavailableError):
        d.predict(FRAME)


def test_missing_weights_unavailable(tmp_path):
    p = write_manifest(tmp_path / "manifest.yaml", "absent.onnx", None, "detr_logits", 64, {0: "handgun"})
    d = ONNXRuntimeDetector(p, prefer_coreml=False)
    d.load()
    assert d.health().state == DetectorState.UNAVAILABLE
    assert "weights not found" in d.health().message


def test_checksum_mismatch_rejected(rtdetr, tmp_path):
    (tmp_path / "m.onnx").write_bytes((tmp_path / "m.onnx").read_bytes() + b"x")
    d = ONNXRuntimeDetector(rtdetr, prefer_coreml=False)
    d.load()
    assert d.health().state == DetectorState.UNAVAILABLE and "checksum" in d.health().message


def test_rtdetr_format_predict_cpu(rtdetr):
    d = ONNXRuntimeDetector(rtdetr, prefer_coreml=False)
    d.load()
    h = d.health()
    assert h.state == DetectorState.READY, h.message
    assert h.active_providers == [CPU]
    dets = d.predict(FRAME)
    # label 2 is unmapped -> ignored; score 0.2 below threshold -> dropped
    assert [x.class_name for x in dets] == ["handgun", "long_gun"]
    hb = dets[0].bounding_box
    assert (hb.x1, hb.y1, hb.x2, hb.y2) == pytest.approx((64, 48, 128, 144))
    lb = dets[1].bounding_box
    assert (lb.x1, lb.y1, lb.x2, lb.y2) == pytest.approx((320, 240, 480, 480))
    assert all(not x.is_simulated for x in dets)
    assert dets[0].inference_backend == "onnxruntime/CPUExecutionProvider"
    assert dets[0].model_version == "test-stub:0.0.1"


def test_threshold_override(rtdetr):
    d = ONNXRuntimeDetector(rtdetr, prefer_coreml=False, score_threshold=0.95)
    d.load()
    assert d.predict(FRAME) == []


def test_detr_logits_sigmoid_and_box_conversion(tmp_path):
    logit = lambda p: float(np.log(p / (1 - p)))  # noqa: E731
    sha = detr_logits_model(
        tmp_path / "d.onnx",
        32,
        logits=[[logit(0.8), logit(0.1)], [logit(0.1), logit(0.7)], [logit(0.2), logit(0.3)]],
        pred_boxes=[[0.5, 0.5, 0.2, 0.4], [0.25, 0.25, 0.1, 0.1], [0.5, 0.5, 1, 1]],
    )
    p = write_manifest(tmp_path / "manifest.yaml", "d.onnx", sha, "detr_logits", 32, {0: "handgun", 1: "long_gun"})
    d = ONNXRuntimeDetector(p, prefer_coreml=False)
    d.load()
    assert d.ready, d.health().message
    dets = d.predict(FRAME)
    assert [(x.class_name, round(x.confidence, 3)) for x in dets] == [("handgun", 0.8), ("long_gun", 0.7)]
    b = dets[0].bounding_box
    assert (b.x1, b.y1, b.x2, b.y2) == pytest.approx((256, 144, 384, 336), abs=1e-3)


def test_detr_letterbox_boxes_map_back(tmp_path):
    # 640x480 frame letterboxed into 64x64: scale 0.1, pad_y = (64-48)/2 = 8
    sha = detr_logits_model(tmp_path / "d.onnx", 64, logits=[[5.0]], pred_boxes=[[0.5, 0.5, 0.5, 0.25]])
    p = write_manifest(
        tmp_path / "manifest.yaml", "d.onnx", sha, "detr_logits", 64, {0: "handgun"}, input={"resize": "letterbox"}
    )
    d = ONNXRuntimeDetector(p, prefer_coreml=False)
    d.load()
    b = d.predict(FRAME)[0].bounding_box
    # model box: cx=32,cy=32,w=32,h=16 -> x 16..48, y 24..40 -> original: x 160..480, y (24-8)/0.1=160..320
    assert (b.x1, b.y1, b.x2, b.y2) == pytest.approx((160, 160, 480, 320), abs=1e-3)


def test_wrong_input_name_is_error(tmp_path):
    sha = detr_logits_model(tmp_path / "d.onnx", 32, logits=[[1.0]], pred_boxes=[[0.5, 0.5, 0.1, 0.1]])
    p = write_manifest(
        tmp_path / "manifest.yaml", "d.onnx", sha, "detr_logits", 32, {0: "handgun"}, input={"name": "pixel_values"}
    )
    d = ONNXRuntimeDetector(p, prefer_coreml=False)
    d.load()
    assert d.health().state == DetectorState.ERROR and "pixel_values" in d.health().message


def test_wrong_input_size_is_error(tmp_path):
    sha = detr_logits_model(tmp_path / "d.onnx", 32, logits=[[1.0]], pred_boxes=[[0.5, 0.5, 0.1, 0.1]])
    p = write_manifest(
        tmp_path / "manifest.yaml", "d.onnx", sha, "detr_logits", 32, {0: "handgun"}, input={"height": 64, "width": 64}
    )
    d = ONNXRuntimeDetector(p, prefer_coreml=False)
    d.load()
    assert d.health().state == DetectorState.ERROR


def test_label_index_beyond_model_classes_is_error(tmp_path):
    sha = detr_logits_model(tmp_path / "d.onnx", 32, logits=[[1.0]], pred_boxes=[[0.5, 0.5, 0.1, 0.1]])
    p = write_manifest(tmp_path / "manifest.yaml", "d.onnx", sha, "detr_logits", 32, {0: "handgun", 3: "long_gun"})
    d = ONNXRuntimeDetector(p, prefer_coreml=False)
    d.load()
    assert d.health().state == DetectorState.ERROR and "exceed" in d.health().message


def test_manifest_rejects_non_canonical_labels(tmp_path):
    p = write_manifest(tmp_path / "manifest.yaml", "x.onnx", None, "detr_logits", 32, {0: "person"})
    with pytest.raises(ManifestError, match="canonical"):
        load_manifest(p)


def test_manifest_rejects_unknown_fields(tmp_path):
    p = write_manifest(
        tmp_path / "manifest.yaml", "x.onnx", None, "detr_logits", 32, {0: "handgun"}, accuracy_claim="99%"
    )
    with pytest.raises(ManifestError):
        load_manifest(p)


def test_validated_model_requires_checksum(tmp_path):
    sha = detr_logits_model(tmp_path / "d.onnx", 32, logits=[[1.0]], pred_boxes=[[0.5, 0.5, 0.1, 0.1]])
    assert sha
    p = write_manifest(
        tmp_path / "manifest.yaml", "d.onnx", None, "detr_logits", 32, {0: "handgun"}, validation_status="validated"
    )
    d = ONNXRuntimeDetector(p, prefer_coreml=False)
    d.load()
    assert d.health().state == DetectorState.UNAVAILABLE and "sha256" in d.health().message


@pytest.mark.skipif(
    platform.system() != "Darwin" or COREML not in available_providers(),
    reason="CoreML execution provider not available on this platform",
)
def test_coreml_requested_and_reported(rtdetr):
    d = ONNXRuntimeDetector(rtdetr, prefer_coreml=True)
    d.load()
    h = d.health()
    assert h.state == DetectorState.READY, h.message
    assert h.requested_providers[0] == COREML or h.requested_providers == [CPU]  # CPU-only after fallback
    assert CPU in h.active_providers
    assert set(h.active_providers) <= set(h.available_providers)
    assert len(d.predict(FRAME)) == 2
