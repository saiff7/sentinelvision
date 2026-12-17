# Model training

**No trained firearm model exists in this repository.** COCO-pretrained detectors do not know the
`handgun` / `long_gun` classes; a custom model must be trained on authorized, licensed data and then
independently evaluated before any claim about detection is made.

Implementation: RT-DETRv2 from Hugging Face Transformers (`RTDetrV2ForObjectDetection`, Apache-2.0),
initialised from `PekingU/rtdetr_v2_r18vd` pinned to commit `5650961749fa93567c0d46fc7f43ea4f9e914107`.
Rationale in ENGINEERING_DECISIONS.md ED-05. Training runs in `model/.venv-train` (PyTorch 2.15.0,
MPS on Apple Silicon), never in the app environment.

```bash
scripts/setup.sh --with-training
```

## 1. Annotate

Use CVAT (or any tool exporting COCO 1.0). Draw boxes around visible handguns and long guns only.
Do not annotate people. Keep frames from the same recording in the same CVAT task / folder so the
splitter can keep sessions together.

## 2. Record licences

Fill `datasets/manifests/licenses.yaml` with **verified** facts for every source: name, source_url,
version, license, attribution, commercial_use, redistribution. The validator rejects missing or
`UNVERIFIED` fields.

## 3. Map classes and prepare

```bash
cp configs/class_map.example.yaml configs/class_map.yaml   # list every source category; null drops it
model/.venv-train/bin/python model/training/prepare_dataset.py \
  --coco datasets/annotations/<export>/annotations/instances_default.json \
  --images datasets/raw/<export>/images \
  --class-map configs/class_map.yaml --name <dataset-name> \
  --out datasets/processed/<dataset-name> --val 0.15 --test 0.15 --seed 13
```

Splits are assigned per **session** (explicit `session` field, else the image's parent folder, else
the filename prefix before the last `_`), never per frame. The script validates annotations, checks
for leakage (same session or byte-identical image across splits) and writes `dataset_manifest.json`.

## 4. Validate

```bash
model/.venv-train/bin/python model/training/validate_dataset.py --dataset datasets/processed/<dataset-name>
```

Checks: COCO structure, duplicate ids, missing/unreadable images, size mismatches, invalid boxes,
unknown or non-canonical categories, class balance, byte-identical and near-duplicate images (dHash),
split leakage, licence manifest completeness.

## 5. Train (start with a small run)

```bash
model/.venv-train/bin/python model/training/train.py \
  --dataset datasets/processed/<dataset-name> --out model/runs/exp1 \
  --pretrained PekingU/rtdetr_v2_r18vd --revision 5650961749fa93567c0d46fc7f43ea4f9e914107 \
  --epochs 2 --max-steps 20 --batch-size 4 --img-size 640
```

`--pretrained` downloads the 80.9 MB checkpoint from the Hugging Face Hub on first use. Then run the
full training (remove `--max-steps`, raise `--epochs`). Preprocessing is fixed to match the runtime:
640×640 stretch resize, RGB, ×1/255, no mean/std. Augmentation: horizontal flip, brightness/contrast.
Outputs: `model/runs/exp1/checkpoint/` (best validation loss) and `training_meta.json`.

Verified on this machine only as a smoke test: random-init RT-DETRv2-r18 on synthetic shapes,
MPS, 2 epochs × 6 steps; loss decreased (128 → 21 train). That proves the mechanics, nothing else.

## 6. Export to ONNX

```bash
model/.venv-train/bin/python model/training/export_onnx.py \
  --run model/runs/exp1 --out model/weights/exp1 --name sentinelvision-rtdetrv2-r18 --version 1.0.0 \
  --license "<licence of resulting weights>"
```

Writes `model.onnx` (inputs `images`; outputs `logits`, `pred_boxes`) and a complete `manifest.yaml`
(SHA-256, label map, preprocessing, export versions, training metadata, provenance,
`validation_status: unvalidated`). The exporter compares ONNX Runtime against PyTorch: encoder
logits must match within tolerance; final outputs must match unless tied encoder scores make the
top-k query selection ambiguous (only seen with untrained weights).

## 7. Install in the app

```bash
SV_MODEL_MANIFEST=model/weights/exp1/manifest.yaml scripts/start.sh dev
backend/.venv/bin/sentinelvision check-model --manifest model/weights/exp1/manifest.yaml
```

Docker: `SV_MODEL_DIR=../model/weights/exp1 docker compose -f deploy/docker-compose.yml up -d`.

Models exported by the upstream `lyuwenyu/RT-DETR` `tools/export_onnx.py` also work: use
`output.format: rtdetr_postprocessed`, `names: [labels, boxes, scores]`,
`input.orig_size_input: orig_target_sizes`.

## Reproducing the `guns_v1` model (public data)

Two public sources, both verified and recorded in `datasets/manifests/licenses.yaml`:

| Source | Licence | Use in guns_v1 |
|---|---|---|
| Google Open Images V7 - Handgun, Rifle, Shotgun boxes | annotations CC BY 4.0; images listed CC BY 2.0 (per-image attribution in `attribution.csv`) | train/val/test (random split by image) |
| US "Mock Attack" real-CCTV dataset (Univ. of Seville, 2020) | **CC BY-NC 4.0 - non-commercial only** | train: Cam7 + Cam5; val: one Cam5 recording; **test: all of Cam1 (unseen camera)** |

Because CCTV training data is CC BY-NC 4.0, **the guns_v1 model is non-commercial only.** For a
commercially usable model, drop the CCTV input from the merge (Open Images only) and retrain.

Low-storage fetch (streams large lists, stores only gun images downscaled; ~0.7 GB total):

```bash
backend/.venv/bin/python model/training/fetch_open_images.py --out datasets/raw/openimages_guns
backend/.venv/bin/python model/training/fetch_mock_attack.py --out datasets/raw/mock_attack --keep-all-cameras Cam1 Cam5
```

Prepare, merge, validate:

```bash
backend/.venv/bin/python model/training/prepare_dataset.py --coco datasets/raw/openimages_guns/annotations.json \
  --images datasets/raw/openimages_guns/images --name oi_guns --out datasets/processed/oi_guns --val 0.1 --test 0.1
backend/.venv/bin/python model/training/prepare_dataset.py --coco datasets/raw/mock_attack/annotations.json \
  --images datasets/raw/mock_attack/images --name cctv_mock --out datasets/processed/cctv_mock --val 0 --test 0 \
  --assign 'Cam1*=test' 'Cam5-From09-30-04To09-30-42-Guns=val'
backend/.venv/bin/python model/training/merge_datasets.py --inputs datasets/processed/oi_guns datasets/processed/cctv_mock \
  --out datasets/processed/guns_v1
backend/.venv/bin/python model/training/validate_dataset.py --dataset datasets/processed/guns_v1
```

Train (Apple M1 Max MPS, ~11 min/epoch measured at batch 8, 640 px):

```bash
HF_HOME=data/hf_cache model/.venv-train/bin/python model/training/train.py --dataset datasets/processed/guns_v1 \
  --out data/runs/guns_v1 --pretrained PekingU/rtdetr_v2_r18vd --revision 5650961749fa93567c0d46fc7f43ea4f9e914107 \
  --epochs 20 --lr-drop-epoch 15 --batch-size 8 --img-size 640 --cctv-aug --workers 4 --device mps
```

`--cctv-aug` randomly degrades photos (down/up-scaling, blur, desaturation, noise, JPEG artefacts) so
web photos look more like surveillance footage.

## Optional tiled inference for small, distant objects

`SV_TILING=2x1` (or `2x2`) additionally runs the model on overlapping crops and merges results with NMS.
It multiplies inference cost by (tiles + 1); off by default. Measure it with
`evaluate.py ... --tiling 2x1` before enabling.

## 8. Evaluate before use

See [model_evaluation.md](model_evaluation.md). Only change `validation_status` to `validated` after
an independent evaluation on authorized, representative data, and set `evaluation_report`.
