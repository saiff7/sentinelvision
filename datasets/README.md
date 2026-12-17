# Datasets

Nothing in `raw/`, `annotations/` or `processed/` is committed (see `.gitignore`). No dataset is
downloaded automatically. See `docs/model_training.md` for the full workflow.

- `raw/` - source images / video frames you are authorized to use
- `annotations/` - COCO 1.0 exports (e.g. from CVAT)
- `processed/` - output of `model/training/prepare_dataset.py` (train/val/test split **by session**)
- `manifests/licenses.yaml` - licence record for every dataset (required by the validator)
