# Third-party audit

Verified 2026-12-13 from PyPI JSON metadata, npm registry metadata, installed package metadata,
GitHub API and Hugging Face Hub API. Full package inventory: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
(regenerate with `backend/.venv/bin/python scripts/third_party_licenses.py`).

## Direct application dependencies (backend/.venv)

| Package | Pinned | Licence (metadata) | Python | Apple Silicon | Notes |
|---|---|---|---|---|---|
| fastapi | 0.168.0 | MIT | ≥3.11 | pure Python | |
| uvicorn[standard] | 0.56.0 | BSD-3-Clause | ≥3.11 | wheels for uvloop/httptools | |
| pydantic / pydantic-settings | 2.14.4 / 2.16.4 | MIT | ≥3.10/3.11 | arm64 wheels | |
| sqlalchemy | 2.1.10 | MIT | ≥3.11 | | |
| alembic | 1.20.1 | MIT | ≥3.10 | | |
| numpy | 2.5.5 | BSD-3-Clause AND others | ≥3.12 | arm64 wheel | |
| opencv-python-headless | 5.1.0.95 | Apache-2.0 (+ bundled FFmpeg **LGPL-2.1**) | ≥3.6 | arm64 wheel | only OpenCV distribution in the env |
| onnxruntime | 1.32.0 | MIT (+ ThirdPartyNotices.txt) | ≥3.11 | arm64 wheel incl. CoreML EP | |
| cryptography | 51.0.1 | Apache-2.0 OR BSD-3-Clause | ≥3.9 | | Fernet |
| argon2-cffi | 25.1.0 | MIT | ≥3.8 | | Argon2id |
| pyyaml | 6.0.4 | MIT | ≥3.10 | | |
| httpx | 0.29.0 | BSD-3-Clause | ≥3.10 | | webhooks, tests |
| dev: pytest 9.2.0 (MIT), ruff 0.17.7 (MIT), onnx 1.23.2 (Apache-2.0) | | | | | onnx only builds test graphs |

## Training environment (model/.venv-train, never distributed)

| Package | Pinned | Licence | Notes |
|---|---|---|---|
| torch | 2.15.0 | BSD-3-Clause and others (metadata expression) | macOS arm64 cp312 wheel (139 MB); MPS available |
| transformers | 5.27.1 | Apache-2.0 | `RTDetrV2ForObjectDetection` present |
| scipy | 1.18.1 | BSD-3-Clause | required by the RT-DETR Hungarian matcher (found by running) |
| onnx / onnxruntime / numpy / opencv-python-headless / pyyaml | as app | | |

## Frontend (npm)

Runtime-bundled: react, react-dom, react-router, react-router-dom, scheduler, cookie,
set-cookie-parser - all MIT. Build/test tooling includes lightningcss (MPL-2.0, build-time only,
not shipped in the bundle), lru-cache (BlueOak-1.0.0, dev), mdn-data (CC0-1.0, dev).
`npm audit --omit=dev`: 0 vulnerabilities at install time.

## Container base images

| Image | Tag | Use |
|---|---|---|
| python | 3.12-slim-bookworm | backend runtime (Debian; contains GPL/LGPL system packages as usual for Debian) |
| ghcr.io/astral-sh/uv | 0.9.26 | copies the `uv` binary only (MIT OR Apache-2.0) |
| node | 24-alpine | frontend build stage only |
| nginx | 1.29-alpine | frontend serving (BSD-2-Clause) |

## Models and model code

| Item | Verified facts | Status |
|---|---|---|
| lyuwenyu/RT-DETR | Apache-2.0 (GitHub API); default branch `main` at `0e359ab8821311d31108c3956111bf261a556056` (2026-12-04); `rtdetrv2_pytorch` requirements: torch≥2.0.1, torchvision≥0.15.2, faster-coco-eval, pycocotools, onnxruntime-gpu, … | inspected, **not installed or vendored** |
| PekingU/rtdetr_v2_r18vd (HF Hub) | licence `apache-2.0` (model card metadata); commit `5650961749fa93567c0d46fc7f43ea4f9e914107`; `model.safetensors` 80,904,640 bytes; preprocessing: resize 640×640, rescale 1/255, no normalisation; `use_focal_loss: true`; 80 COCO labels | config.json (5 KB) fetched for smoke training; **weights not downloaded** |
| COCO-pretrained weights | know COCO classes only; **no handgun/long_gun knowledge**; head must be retrained | |
| SentinelVision guns_v1 | fine-tuned from PekingU/rtdetr_v2_r18vd on the datasets above | **non-commercial** (CC BY-NC 4.0 data); unvalidated |

## Datasets (downloaded 2026-12-13/14 into git-ignored folders; not redistributed)

| Dataset | Licence (verified at source) | Stored | Use |
|---|---|---|---|
| Google Open Images V7: Handgun, Rifle, Shotgun subset | annotations CC BY 4.0 (Google LLC); images listed CC BY 2.0 - all 2,540 kept images report `creativecommons.org/licenses/by/2.0/`; per-image attribution in `datasets/raw/openimages_guns/attribution.csv` | 252 MB | train/val/test |
| US Mock Attack CCTV (Salazar-Gonzalez et al., 2020), HF rev 07ced72 | **CC BY-NC 4.0** (non-commercial; contact authors for commercial use) | 453 MB (2,599 of 5,149 frames) | train (Cam7, Cam5), val (Cam5 segment), test (Cam1) |
| PekingU/rtdetr_v2_r18vd base weights, rev 5650961 | Apache-2.0 | 77 MB HF cache in data/hf_cache | initialisation |

Considered and rejected: YouTube-GDD (image rights belong to video owners), CCTV-Gun (includes UCF-Crime,
research-only). Records: `datasets/manifests/licenses.yaml`.

## Obligations and caveats

1. **FFmpeg LGPL-2.1** is bundled as dynamic libraries in the OpenCV wheel (`cv2/.dylibs` on macOS).
   Distributing the Docker image distributes these libraries: include the wheel's
   `LICENSE-3RD-PARTY.txt` and keep them dynamically linked (they are). Legal review recommended
   before commercial redistribution - this audit is technical, not legal advice.
2. Weights fine-tuned from `PekingU/rtdetr_v2_r18vd` inherit Apache-2.0 obligations from the base
   weights **and** whatever terms the training data imposes; record both in the model manifest.
3. Some datasets of firearm images found online restrict commercial use or redistribution. Verify
   every source and record it before training.
