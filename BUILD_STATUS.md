# BUILD_STATUS

Last updated: 2026-12-14. Keep this file current so work can resume after a context reset.

## Environment (verified by audit)

| Item | Actual |
|---|---|
| Machine | MacBook Pro, Apple M1 Max, 64 GB, macOS 15.7.3 (24G419), arm64 |
| App Python | 3.12.14 (Homebrew) in `backend/.venv`, managed by uv 0.9.26 |
| Training Python | 3.12.14 in `model/.venv-train` (separate) |
| Global Python | 3.14.0 untouched; nothing installed globally |
| Node / npm | 24.8.0 / 11.6.0 |
| Docker | 29.4.0, Compose 5.1.2; Docker Desktop linux/arm64, 10 CPU, 8 GB VM (daemon was stopped at audit; started via Docker Desktop) |
| ffmpeg / ffprobe / GStreamer CLI | not installed, **not needed** (OpenCV wheel bundles FFmpeg libraries) |
| OpenCV (app env) | 5.1.0 (opencv-python-headless 5.1.0.95); stream backends present: FFMPEG, AVFOUNDATION, CV_IMAGES, CV_MJPEG |
| ONNX Runtime | 1.32.0; providers: CoreMLExecutionProvider, AzureExecutionProvider, CPUExecutionProvider |
| PyTorch (training env) | 2.15.0; MPS built and available |
| Java | not installed, not needed |

## Phase summary

| Phase | State | Evidence |
|---|---|---|
| 0 Audit & decisions | done | this file, ENGINEERING_DECISIONS.md |
| 1 Project setup | done | `backend/pyproject.toml` + `uv.lock`, `frontend/package-lock.json` |
| 2 FastAPI, DB, migrations, auth | done | tests: auth, roles, sessions, migrations round-trip, schema-drift check |
| 3 Local MP4 ingestion & worker | done | tests: file source, sampling, EOF, missing file, snapshot |
| 4 Detector interface & mock | done | tests: mock is flagged simulated everywhere |
| 5 Event engine & incidents | done | tests: temporal confirm, single-frame high score, dedup, timeout |
| 6 Frontend & live updates | done | 15 Vitest tests; manual browser walkthrough; SSE verified natively and through nginx |
| 7 ONNX Runtime & Apple Silicon providers | done | stub-model tests (both output formats, CoreML provider); real RT-DETRv2-r18 graph loads on CPU + CoreML |
| 8 RTSP & reconnection | implemented; **not tested against a real camera/RTSP server** | tests: credential handling, unreachable host fails fast, reconnect/backoff with simulated failing source |
| 9 Notifications & evidence | done | tests: signed webhook (mock transport), email message, retention purge, integrity |
| 10 Training & dataset pipeline | done; first real model trained | guns_v1: Open Images + real CCTV, 20 epochs on MPS (2.81 h), exported with parity check |
| 11 Evaluation framework | done; guns_v1 evaluated | frame, per-dataset/camera, tiling and event-level reports in model/reports/guns_v1 |
| 12 Docker, security, docs | done | images built; stack run; SSE via nginx; non-root, read-only rootfs |

## Latest automated results (2026-12-13, `scripts/test.sh --docker`, exit 0)

- Ruff lint + format: pass (backend src/tests/alembic, model tooling, scripts)
- pytest: **121 passed** (re-run 2026-12-14 after model work) (1 warning: Starlette deprecation notice about its test client)
- Frontend: `tsc -b` pass; Vitest **15 passed**; `vite build` pass
- `docker compose config`: pass; backend and frontend images: built

## Measured benchmarks (this machine)

All model numbers use the RT-DETRv2-r18vd architecture exported to ONNX with **untrained smoke-test
weights** (speed depends on architecture, not on training). End-to-end `predict()` on a 1920×1080
frame (preprocess + inference + postprocess), 100 iterations after 10 warm-up runs.
Raw JSON: `data/benchmarks/` (git-ignored).

| Input | Provider | p50 ms | p95 ms | FPS (1 stream) | process CPU | session load |
|---|---|---|---|---|---|---|
| 640×640 | CPU | 204.3 | 215.6 | 4.84 | 499% | 0.43 s |
| 640×640 | CoreML (+CPU) | 45.3 | 53.1 | 21.81 | 149% | 11.2 s |
| 320×320 | CPU | 63.5 | 64.8 | 15.72 | 500% | 0.28 s |
| 320×320 | CoreML (+CPU) | 21.9 | 29.9 | 44.06 | 239% | 10.7 s |

CoreML coverage (ONNX Runtime's own report): 578 of 587 nodes supported, in 5 CoreML partitions;
profiling shows 5 CoreML partition executions + 9 CPU nodes per inference. Whether the Neural
Engine (vs GPU/CPU) runs those partitions is **not verified** (CoreML decides; `MLComputeUnits=ALL`).

Pipeline (shared scheduler, CoreML 640 model, synthetic 640×360 video, 2 fps sampling per stream, 10 s):

| Streams | requested inf/s | processed inf/s | dropped | backlog at end | p50 / p95 ms | CPU |
|---|---|---|---|---|---|---|
| 1 | 2 | 2.00 | 0 | 0 | 59.7 / 63.2 | 23% |
| 2 | 4 | 4.00 | 0 | 0 | 47.1 / 68.9 | 41% |
| 4 | 8 | 7.99 | 0 | 0 | 35.7 / 62.4 | 70% |
| 8 | 16 | 15.99 | 0 | 4 | 41.2 / 57.7 | 122% |
| 16 | 32 | 20.89 | 94 | 30 (bounded) | 47.7 / 54.4 | 152% |

Other measurements: Docker (CPU, linux/arm64 VM) 640 model p50 598 ms / p95 707 ms over 19 frames;
native app with CoreML, 1 stream: p50 70.0 / p95 74.8 ms; DEMO mock detector p50 0.74 ms.
CoreML session creation for the 640 model: 10.9 s cold, 2.1 s with the model cache.
Training smoke (MPS, batch 4, 320 px): ~1.7 s per 6-step epoch after warm-up.

Not measured: RTSP reconnection time against a real camera; accuracy of any firearm model (none exists).

## Trained model guns_v1 (2026-12-14) - unvalidated, non-commercial

See FINAL_REPORT.md. Held-out real CCTV camera (Cam1, 607 frames): mAP50 0.418, mAP50-95 0.192;
Open Images test: mAP50 0.777. Event-level on Cam1 (2 fps replay, 0.084 camera-hours): recall 0.857,
precision 0.857. CoreML latency p50 31.7 ms (1280x720). Tiling 2x1 evaluated and NOT adopted.

Fix (2026-12-14): the incident page could draw a replaced evidence box over the previously displayed
(older) image, because the evidence URL never changed. Incidents now carry `evidence_version`
(SHA-256 prefix); the viewer requests `?v=<version>` and draws the box only after that image loads.
Checks after the fix: ruff clean, 121 pytest passed, 16 frontend tests passed, build OK.

## Unresolved / pending

1. **guns_v1 is not validated for real use**: one held-out camera in the same building as training data,
   5 minutes of footage; false alerts per camera-hour on normal (gun-free) footage are unmeasured.
   Licence: non-commercial (CC BY-NC 4.0 training data).
2. RTSP and USB sources not exercised against real hardware or an RTSP server in this build.
3. ONVIF discovery not implemented (planned extension).
4. SAHI tiling not implemented (extension point: the `Detector` interface; benchmark before adopting).
5. Email delivery verified only by message construction; no SMTP server used in tests.
6. Evidence retention runs hourly in-process; no external scheduler.
7. HTTPS termination is left to a reverse proxy; set `SV_COOKIE_SECURE=true` behind TLS.
8. Starlette warns its TestClient will move away from httpx; no action taken (tests pass).

## Resume checklist

- `scripts/test.sh` must pass before any change is considered done.
- Demo instance data lives in `data/demo/` (git-ignored); smoke artifacts in `data/smoke/`.
