"""Export a trained RT-DETRv2 checkpoint to ONNX and write a SentinelVision model manifest.

  model/.venv-train/bin/python model/training/export_onnx.py \
      --run model/runs/exp1 --out model/weights/exp1 --name sentinelvision-rtdetrv2-r18 --version 1.0.0

Outputs ``model.onnx`` (inputs: images [1,3,S,S]; outputs: logits [1,Q,2], pred_boxes [1,Q,4]
normalised cx,cy,w,h) plus ``manifest.yaml`` (format detr_logits, sigmoid scores). The exporter
compares ONNX Runtime output with PyTorch output on random input and refuses to write a manifest
if they disagree. ``validation_status`` is always written as "unvalidated" (or
"smoke_test_untrained"); only an independent evaluation may change it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml


class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        out = self.model(pixel_values=images)
        return out.logits, out.pred_boxes


class EncoderDiag(torch.nn.Module):
    """Diagnostic graph: pre-top-k encoder class logits for every anchor (no tie-breaking involved)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model(pixel_values=images).enc_outputs_class


def topk_is_ambiguous(model, x: torch.Tensor, eps: float = 1e-5) -> tuple[bool, float]:
    """True if the encoder's query selection has (near-)ties at or above the top-k boundary."""
    with torch.no_grad():
        enc = model(pixel_values=x).enc_outputs_class[0].max(-1).values
    k = model.config.num_queries
    top = torch.sort(enc, descending=True).values[: k + 1]
    gap = float(torch.min(torch.abs(top[1:] - top[:-1])))
    return gap < eps, gap


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="training output dir (checkpoint/ + training_meta.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument(
        "--license",
        default="Apache-2.0",
        help="licence of the exported weights; must be compatible with base weights and training data",
    )
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--smoke-test", action="store_true", help="mark as smoke_test_untrained")
    ap.add_argument("--atol", type=float, default=1e-3)
    ap.add_argument("--img-size", type=int, help="override export input size (default: training img_size)")
    a = ap.parse_args(argv)

    from transformers import RTDetrV2ForObjectDetection

    meta = json.loads((a.run / "training_meta.json").read_text())
    size = int(a.img_size or meta["img_size"])
    model = RTDetrV2ForObjectDetection.from_pretrained(a.run / "checkpoint").eval()
    w = Wrapper(model).eval()
    a.out.mkdir(parents=True, exist_ok=True)
    onnx_path = a.out / "model.onnx"
    x = torch.rand(1, 3, size, size)
    with torch.no_grad():
        ref_logits, ref_boxes = w(x)
        torch.onnx.export(
            w,
            (x,),
            str(onnx_path),
            input_names=["images"],
            output_names=["logits", "pred_boxes"],
            opset_version=a.opset,
            do_constant_folding=True,
            dynamo=False,
        )
    import onnx
    import onnxruntime as ort

    onnx.checker.check_model(onnx.load(str(onnx_path)))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    o_logits, o_boxes = sess.run(["logits", "pred_boxes"], {"images": x.numpy()})
    d1 = float(np.abs(o_logits - ref_logits.numpy()).max())
    d2 = float(np.abs(o_boxes - ref_boxes.numpy()).max())
    print(f"final outputs max |ORT - torch|: logits {d1:.2e}, boxes {d2:.2e}")

    # Strict check on the pre-top-k encoder logits (exported to a temporary diagnostic graph).
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        diag_path = Path(td) / "enc.onnx"
        with torch.no_grad():
            ref_enc = EncoderDiag(model)(x)
            torch.onnx.export(
                EncoderDiag(model).eval(),
                (x,),
                str(diag_path),
                input_names=["images"],
                output_names=["enc_logits"],
                opset_version=a.opset,
                dynamo=False,
            )
        (o_enc,) = ort.InferenceSession(str(diag_path), providers=["CPUExecutionProvider"]).run(
            None, {"images": x.numpy()}
        )
    d_enc = float(np.abs(o_enc - ref_enc.numpy()).max())
    ambiguous, gap = topk_is_ambiguous(model, x)
    print(f"encoder pre-top-k logits max |ORT - torch|: {d_enc:.2e}; top-k ambiguous={ambiguous} (min gap {gap:.2e})")
    if d_enc > a.atol * 10:
        raise SystemExit(f"Encoder logits differ beyond tolerance ({d_enc}); export is not faithful")
    final_ok = d1 <= a.atol * 10 and d2 <= a.atol
    if not final_ok and not ambiguous:
        raise SystemExit(f"ONNX output differs from PyTorch beyond tolerance (logits {d1}, boxes {d2})")
    parity = "exact_within_tolerance" if final_ok else "encoder_match_final_differs_due_to_topk_ties"

    sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    import transformers

    manifest = {
        "schema_version": 1,
        "name": a.name,
        "version": a.version,
        "architecture": meta["architecture"],
        "license": a.license,
        "weights": {"path": "model.onnx", "sha256": sha, "size_bytes": onnx_path.stat().st_size},
        "label_map": id2label,
        "input": {
            "name": "images",
            "height": size,
            "width": size,
            "layout": "NCHW",
            "dtype": "float32",
            "color_order": "RGB",
            "resize": "stretch",
            "scale": 1 / 255,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
        "output": {
            "format": "detr_logits",
            "names": ["logits", "pred_boxes"],
            "score_activation": "sigmoid",
            "max_detections": 100,
        },
        "default_score_threshold": a.threshold,
        "export": {
            "exporter": "torch.onnx.export (TorchScript)",
            "opset": a.opset,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "onnx": str(onnx.__version__),
            "max_abs_diff_logits": d1,
            "max_abs_diff_boxes": d2,
            "max_abs_diff_encoder_logits": d_enc,
            "topk_ambiguous": ambiguous,
            "parity": parity,
            "exported_at": datetime.now(UTC).isoformat(),
        },
        "training": {
            k: meta[k]
            for k in ("source", "img_size", "device", "best_val_loss", "total_seconds", "finished_at", "versions")
            if k in meta
        },
        "provenance": {
            "datasets": [{"manifest": meta.get("dataset_manifest"), "sha256": meta.get("dataset_manifest_sha256")}],
            "notes": "See datasets/manifests/licenses.yaml for dataset licences.",
        },
        "validation_status": "smoke_test_untrained" if a.smoke_test else "unvalidated",
        "evaluation_report": None,
    }
    (a.out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    print(f"Wrote {onnx_path} (sha256 {sha[:16]}...) and manifest.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
