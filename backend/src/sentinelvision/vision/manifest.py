"""Model manifest: the contract between a trained model artifact and the runtime.

The manifest records architecture, weights reference + SHA-256, labels, input geometry,
preprocessing, output format, licence, dataset provenance and training metadata.
``load_manifest`` validates the file; ``verify_weights`` checks the checksum.
"""

from __future__ import annotations

import hashlib
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from sentinelvision.vision.types import CANONICAL_CLASSES


class ManifestError(ValueError):
    pass


class OutputFormat(StrEnum):
    # lyuwenyu/RT-DETR tools/export_onnx.py: inputs (images, orig_target_sizes) ->
    # outputs (labels [N,K], boxes [N,K,4] xyxy in original pixels, scores [N,K]).
    RTDETR_POSTPROCESSED = "rtdetr_postprocessed"
    # Raw DETR-family heads: logits [N,Q,C], pred_boxes [N,Q,4] normalised cx,cy,w,h
    # relative to the model input. Used by model/training/export_onnx.py.
    DETR_LOGITS = "detr_logits"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WeightsSpec(_Strict):
    path: str  # relative to the manifest directory
    sha256: str | None = None  # required for validated models; checked at load
    source_url: str | None = None
    size_bytes: int | None = None

    @field_validator("sha256")
    @classmethod
    def _hex(cls, v: str | None) -> str | None:
        if v is not None and (len(v) != 64 or any(c not in "0123456789abcdef" for c in v.lower())):
            raise ValueError("sha256 must be 64 hex characters")
        return v.lower() if v else v


class InputSpec(_Strict):
    name: str = "images"
    height: int = Field(gt=0, le=4096)
    width: int = Field(gt=0, le=4096)
    layout: Literal["NCHW"] = "NCHW"
    dtype: Literal["float32"] = "float32"
    color_order: Literal["RGB", "BGR"] = "RGB"
    resize: Literal["stretch", "letterbox"] = "stretch"
    letterbox_fill: int = Field(default=114, ge=0, le=255)
    scale: float = 1.0 / 255.0
    mean: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    std: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])
    orig_size_input: str | None = None  # e.g. "orig_target_sizes" (int64 [N,2] = (w, h))

    @field_validator("mean", "std")
    @classmethod
    def _three(cls, v: list[float]) -> list[float]:
        if len(v) != 3:
            raise ValueError("mean/std must have 3 values")
        return v

    @field_validator("std")
    @classmethod
    def _nonzero(cls, v: list[float]) -> list[float]:
        if any(x == 0 for x in v):
            raise ValueError("std values must be non-zero")
        return v


class OutputSpec(_Strict):
    format: OutputFormat
    names: list[str]
    score_activation: Literal["sigmoid", "softmax", "none"] = "sigmoid"
    softmax_has_background: bool = True  # last logit column is "no object" (DETR softmax variant)
    max_detections: int = Field(default=100, gt=0, le=1000)
    nms_iou: float | None = Field(default=None, gt=0, lt=1)  # RT-DETR is NMS-free; optional

    @model_validator(mode="after")
    def _names(self) -> OutputSpec:
        expected = {OutputFormat.RTDETR_POSTPROCESSED: 3, OutputFormat.DETR_LOGITS: 2}[self.format]
        if len(self.names) != expected:
            raise ValueError(f"output format {self.format.value} expects {expected} output names")
        return self


class Provenance(_Strict):
    datasets: list[dict] = Field(default_factory=list)  # name, url, version, license, ...
    notes: str | None = None


class ModelManifest(_Strict):
    schema_version: Literal[1] = 1
    name: str
    version: str
    architecture: str
    license: str
    weights: WeightsSpec
    # Model output index -> canonical class name. Indices not listed are ignored.
    label_map: dict[int, str]
    input: InputSpec
    output: OutputSpec
    default_score_threshold: float = Field(default=0.5, ge=0, le=1)
    export: dict = Field(default_factory=dict)  # exporter, opset, date, framework versions
    training: dict = Field(default_factory=dict)  # epochs, commit, hardware, ...
    provenance: Provenance = Field(default_factory=Provenance)
    validation_status: Literal["unvalidated", "validated", "smoke_test_untrained"] = "unvalidated"
    evaluation_report: str | None = None

    @field_validator("label_map")
    @classmethod
    def _labels(cls, v: dict[int, str]) -> dict[int, str]:
        if not v:
            raise ValueError("label_map must not be empty")
        for idx, name in v.items():
            if idx < 0:
                raise ValueError("label indices must be >= 0")
            if name not in CANONICAL_CLASSES:
                raise ValueError(f"label '{name}' is not a canonical class {CANONICAL_CLASSES}")
        return v

    @property
    def classes(self) -> list[str]:
        return sorted(set(self.label_map.values()))


class LoadedManifest(BaseModel):
    manifest: ModelManifest
    path: Path
    weights_path: Path


def load_manifest(path: Path) -> LoadedManifest:
    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"Model manifest not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ManifestError(f"Manifest is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ManifestError("Manifest must be a mapping")
    try:
        m = ModelManifest.model_validate(raw)
    except ValueError as exc:
        raise ManifestError(f"Invalid manifest: {exc}") from exc
    weights = (path.parent / m.weights.path).resolve()
    return LoadedManifest(manifest=m, path=path.resolve(), weights_path=weights)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify_weights(lm: LoadedManifest) -> None:
    if not lm.weights_path.is_file():
        raise ManifestError(f"Model weights not found at {lm.weights_path}")
    if lm.manifest.weights.sha256 is None:
        if lm.manifest.validation_status == "validated":
            raise ManifestError("A 'validated' model must declare weights.sha256")
        return
    actual = sha256_file(lm.weights_path)
    if actual != lm.manifest.weights.sha256:
        raise ManifestError(
            f"Model checksum mismatch: manifest {lm.manifest.weights.sha256[:12]}..., file {actual[:12]}..."
        )
