# model/

| Path | Purpose |
|---|---|
| `manifest.yaml` | Default runtime manifest (template). Points to `weights/model.onnx`, which does not exist until you train/export a model, so the app reports the detector as unavailable. |
| `labels.yaml` | Canonical classes `handgun`, `long_gun` and their definitions. |
| `weights/` | Exported models (git-ignored). |
| `requirements-train.txt` | Pinned training environment (separate from the app). |
| `training/` | `prepare_dataset.py`, `validate_dataset.py`, `make_smoke_dataset.py`, `train.py`, `export_onnx.py`, `benchmark.py`, `coco_utils.py` |
| `evaluation/` | `evaluate.py` (frames / events / sequences, optional tiling), `metrics.py`, `reports.py` |

Status: first model `guns_v1` trained locally (weights in `model/weights/guns_v1/`, git-ignored); **unvalidated and non-commercial**. See `FINAL_REPORT.md`. See `docs/model_training.md` and
`docs/model_evaluation.md`.
