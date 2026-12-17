"""Tiny hand-built ONNX graphs with known outputs, used to test the runtime contract.

These are NOT detectors. Their outputs are constants chosen by the test; they let us verify
input/output validation, pre/postprocessing, class mapping and provider reporting.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import onnx
import yaml
from onnx import TensorProto, helper, numpy_helper


def _save(model: onnx.ModelProto, path: Path) -> str:
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rtdetr_postprocessed_model(path: Path, size: int, labels, norm_boxes, scores) -> str:
    """Mimics lyuwenyu/RT-DETR export: (images, orig_target_sizes) -> (labels, boxes, scores).

    boxes = norm_boxes (xyxy in [0,1]) * [w, h, w, h] from orig_target_sizes.
    """
    k = len(labels)
    nodes = [
        helper.make_node("Cast", ["orig_target_sizes"], ["sizes_f"], to=TensorProto.FLOAT),
        helper.make_node("Concat", ["sizes_f", "sizes_f"], ["wh2"], axis=1),
        helper.make_node("Unsqueeze", ["wh2", "axes1"], ["wh2u"]),
        helper.make_node("Mul", ["norm_boxes", "wh2u"], ["boxes"]),
        helper.make_node("Identity", ["const_labels"], ["labels"]),
        helper.make_node("Identity", ["const_scores"], ["scores"]),
    ]
    inits = [
        numpy_helper.from_array(np.array([1], np.int64), "axes1"),
        numpy_helper.from_array(np.asarray(norm_boxes, np.float32).reshape(1, k, 4), "norm_boxes"),
        numpy_helper.from_array(np.asarray(labels, np.int64).reshape(1, k), "const_labels"),
        numpy_helper.from_array(np.asarray(scores, np.float32).reshape(1, k), "const_scores"),
    ]
    graph = helper.make_graph(
        nodes,
        "rtdetr_stub",
        [
            helper.make_tensor_value_info("images", TensorProto.FLOAT, ["N", 3, size, size]),
            helper.make_tensor_value_info("orig_target_sizes", TensorProto.INT64, ["N", 2]),
        ],
        [
            helper.make_tensor_value_info("labels", TensorProto.INT64, [1, k]),
            helper.make_tensor_value_info("boxes", TensorProto.FLOAT, [1, k, 4]),
            helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, k]),
        ],
        inits,
    )
    return _save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)


def detr_logits_model(path: Path, size: int, logits, pred_boxes) -> str:
    """images -> (logits [1,Q,C], pred_boxes [1,Q,4] normalised cxcywh). Uses the image so it is not dead."""
    logits = np.asarray(logits, np.float32)[None]
    pred_boxes = np.asarray(pred_boxes, np.float32)[None]
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["m"], keepdims=0),
        helper.make_node("Mul", ["m", "zero"], ["z"]),
        helper.make_node("Add", ["const_logits", "z"], ["logits"]),
        helper.make_node("Add", ["const_boxes", "z"], ["pred_boxes"]),
    ]
    inits = [
        numpy_helper.from_array(np.array(0.0, np.float32), "zero"),
        numpy_helper.from_array(logits, "const_logits"),
        numpy_helper.from_array(pred_boxes, "const_boxes"),
    ]
    graph = helper.make_graph(
        nodes,
        "detr_stub",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, list(logits.shape)),
            helper.make_tensor_value_info("pred_boxes", TensorProto.FLOAT, list(pred_boxes.shape)),
        ],
        inits,
    )
    return _save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)


def write_manifest(
    path: Path, weights_name: str, sha: str | None, fmt: str, size: int, label_map: dict, **overrides
) -> Path:
    m = {
        "schema_version": 1,
        "name": "test-stub",
        "version": "0.0.1",
        "architecture": "stub (not a detector)",
        "license": "Apache-2.0",
        "weights": {"path": weights_name, "sha256": sha},
        "label_map": label_map,
        "input": {"name": "images", "height": size, "width": size, "resize": "stretch"},
        "output": {
            "format": fmt,
            "names": ["labels", "boxes", "scores"] if fmt == "rtdetr_postprocessed" else ["logits", "pred_boxes"],
        },
        "default_score_threshold": 0.5,
        "validation_status": "unvalidated",
    }
    if fmt == "rtdetr_postprocessed":
        m["input"]["orig_size_input"] = "orig_target_sizes"
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(m.get(k), dict):
            m[k].update(v)
        else:
            m[k] = v
    path.write_text(yaml.safe_dump(m, sort_keys=False))
    return path
