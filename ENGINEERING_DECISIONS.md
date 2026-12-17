# Engineering decisions

Each entry: decision, why, alternatives, and how it was verified.

## ED-01 Separate Python 3.12 environments managed by uv
- **Decision:** App env `backend/.venv` (uv project + lockfile); training env `model/.venv-train`
  (uv venv + `model/requirements-train.txt`). Both use Homebrew Python 3.12.14.
- **Why:** The global interpreter is 3.14.0 and must not be modified; 3.12 is supported by every
  pinned dependency (PyPI `requires_python` checked). Training pulls PyTorch/Transformers that the
  app does not need; Docker image stays small.
- **Verified:** `uv sync` succeeded; imports and versions printed; doctor reports both envs.

## ED-02 OpenCV wheel's bundled FFmpeg instead of system ffmpeg
- **Decision:** Use `opencv-python-headless==5.1.0.95` (one OpenCV distribution in the env) and its
  bundled FFmpeg for files and RTSP. No Homebrew ffmpeg/GStreamer install.
- **Why:** `cv2.getBuildInformation()` shows FFMPEG: YES; `videoio_registry` confirms FFMPEG and
  AVFOUNDATION backends are present. Avoids a system-level install.
- **Caveat:** Bundled FFmpeg is LGPL-2.1 (see THIRD_PARTY_AUDIT.md). RTSP was only tested for
  credential handling and failure paths, not against a live stream.

## ED-03 ONNX Runtime as the only inference runtime in the app
- **Decision:** `onnxruntime==1.32.0`, provider list `[CoreML (if present on macOS), CPU]`, with CPU
  retry if CoreML session creation fails. Actual providers come from `session.get_providers()`.
- **Why:** One portable runtime for macOS and Linux Docker; CoreML EP ships in the macOS wheel
  (verified via `get_available_providers()`); no CUDA, no OpenVINO.
- **Verified:** stub-model tests on both providers; RT-DETRv2 graph benchmarked; profiling counts
  nodes per provider. Neural Engine use is not claimed.

## ED-04 Model contract = manifest + two supported output formats
- **Decision:** A strict (extra fields forbidden) YAML manifest with weights SHA-256, label map
  restricted to `handgun`/`long_gun`, input geometry/preprocessing, output format, licence,
  provenance, training metadata and `validation_status`. Formats: `rtdetr_postprocessed`
  (lyuwenyu/RT-DETR `tools/export_onnx.py`: labels/boxes/scores, inputs images + orig_target_sizes,
  verified by reading upstream commit 0e359ab) and `detr_logits` (logits + normalised cxcywh boxes).
- **Why:** The camera/event logic must not change when the model changes; a missing or mismatched
  model must yield an explicit unavailable/error state.
- **Verified:** tests for missing manifest, missing weights, checksum mismatch, wrong input
  name/size, label-index overflow, non-canonical labels, unknown fields.

## ED-05 RT-DETRv2 via Hugging Face Transformers for training
- **Decision:** Train `transformers.RTDetrV2ForObjectDetection` (5.27.1), starting from the
  authors' Apache-2.0 checkpoint `PekingU/rtdetr_v2_r18vd` pinned to Hub commit
  `5650961749fa93567c0d46fc7f43ea4f9e914107`; export with `torch.onnx.export` (opset 17).
- **Why not upstream `lyuwenyu/RT-DETR` (Apache-2.0, inspected at commit 0e359ab, 2026-12-04):**
  its training scripts are CUDA/distributed oriented and its requirements list `onnxruntime-gpu`,
  which has no macOS wheel. The Transformers implementation is pip-installable, device-agnostic
  and publishes the same architecture family. The runtime still accepts upstream exports.
- **Verified:** smoke training on MPS without `PYTORCH_ENABLE_MPS_FALLBACK`; `scipy` was found to be
  required by the Hungarian matcher (captured ImportError) and pinned (1.18.1).
- **Export parity finding:** with untrained weights, encoder top-k scores contain exact ties, so
  PyTorch and ORT select different queries and final boxes differ at 320 px. Encoder pre-top-k
  logits matched to 7.2e-07, and at 640 px final outputs matched to 4.8e-07. The exporter therefore
  checks encoder logits strictly and only tolerates final-output differences when ties are detected
  (recorded in the manifest as `parity`).

## ED-06 Threads, not asyncio, for video and inference
- **Decision:** One daemon thread per camera; one scheduler thread; a thread pool for alerts;
  asyncio only for HTTP and SSE.
- **Why:** OpenCV decode and ORT inference release the GIL; blocking `VideoCapture.read()` does not
  fit an event loop. Bounded queues (size 2, drop-oldest) cap latency; file analysis may use
  blocking puts when not real-time.
- **Verified:** queue tests; pipeline benchmark shows bounded backlog at saturation.

## ED-07 SQLite + SQLAlchemy 2 + Alembic, migrations at startup
- **Decision:** SQLite in WAL mode, `PRAGMA foreign_keys=ON`; `alembic upgrade head` on startup
  (`SV_AUTO_MIGRATE`). Tables: users, user_sessions, cameras, incidents, audit_logs, system_settings.
- **Why:** Local-first, no server. `user_sessions` added for server-side session revocation.
- **Verified:** upgrade/downgrade round trip; autogenerate diff is empty (schema drift test).

## ED-08 Authentication and CSRF
- **Decision:** Argon2id (argon2-cffi), 12-char minimum; random 256-bit session token in an
  HttpOnly, SameSite=Strict cookie scoped to `/api`, only its SHA-256 stored; absolute TTL + idle
  timeout; per-account lockout + per-IP login rate limit; unsafe methods require
  `X-Requested-With: sentinelvision`; no CORS. First admin via one-time setup (only while no users
  exist) or CLI `create-user`.
- **Verified:** tests for lockout, CSRF, forged cookie, role matrix, session rotation, setup-once.

## ED-09 Event engine rules
- Association key is (camera, category) and time only, never identity or appearance.
- Incident on N observations within a window, or one frame at/above a high threshold (kept for
  review). Same event updates the incident until `event_timeout_s` of silence. Evidence is the
  best-scoring frame and is replaced only while the incident is still NEW.

## ED-10 Notifications
- Disabled by default; never include media or direct media URLs (only an incident path that needs
  login); webhooks always HMAC-SHA256 signed with timestamp; simulated incidents excluded unless
  explicitly enabled; no emergency-service integrations.

## ED-11 Frontend stack pins
- React 19.3.1, react-router-dom 7.18.7, Vite 8.4.2, TypeScript 5.9.3, Vitest 5.1.2,
  jsdom **29.1.1** (jsdom 30/31 require Node ≥ 24.15; this machine has 24.8.0, which must not be
  upgraded). TypeScript 5.9 chosen over 7.x (native port) for a stable `tsc`.

## ED-12 Docker: CPU only, hardened
- `python:3.12-slim-bookworm` + uv 0.9.26 binary, non-root `sv` user, read-only root filesystem,
  `cap_drop: ALL`, `no-new-privileges`, data in a named volume, models and media mounted
  read-only, frontend nginx publishes on 127.0.0.1 only. CoreML is never claimed in Docker
  (verified: ORT reports CPU only inside the container).

## ED-13 Project licence
- Apache-2.0 chosen as the default for the project (compatible with all dependencies' licences).
  This is a choice the owner may change before publishing.

## ED-15 guns_v1 training data and splits
- **Decision:** Open Images V7 (Handgun/Rifle/Shotgun; CC BY 4.0 annotations, CC BY 2.0-listed images) plus
  the US Mock Attack real-CCTV dataset (CC BY-NC 4.0). Rejected: YouTube-GDD (frames of third-party YouTube
  videos; repo licence does not cover images), CCTV-Gun (mixes a research-only source).
- **Splits:** Open Images random by image (80/10/10); CCTV by camera/segment: Cam7 + Cam5 train, one Cam5
  segment val, all of Cam1 test (unseen camera). Holding out Cam5 instead would leave only 518 CCTV training
  boxes (Cam5 holds 1,513 of 2,511).
- **Storage:** large CSVs streamed and filtered; zip members fetched individually by HTTP range; images
  downscaled (800 px Open Images, 1280 px CCTV). Total ~0.7 GB.
- **Consequence:** the model is non-commercial. An Open-Images-only retrain would be commercially usable.
- **Found by running:** the CCTV labels include `Short_rifle` (797 boxes), mapped to long_gun; `Knife` dropped.

## ED-16 Tiled inference implemented but not adopted
- In-house `TiledDetector` (no SAHI dependency), off by default (`SV_TILING`). Measured on the guns_v1 test
  split: 2x1 tiling raised Cam1 event recall 0.857 -> 1.000 but lowered event precision 0.857 -> 0.769,
  lowered overall mAP50 0.561 -> 0.459 and tripled latency (32 -> 99 ms). Kept as an opt-in.

## ED-17 Checkpoint selection
- train.py selected the checkpoint by validation loss (best at epoch 5 of 20); later epochs were not saved,
  so their detection accuracy is unknown. train.py now also writes `checkpoint_last`.

## ED-14 Not adopted (yet)
- SAHI: not a dependency; an in-house tiling wrapper exists and was benchmarked (ED-16).
- ONVIF: planned as an additional source/discovery adapter.
- Redis/Celery/Kafka/Kubernetes/microservices/cloud: out of scope by design.
