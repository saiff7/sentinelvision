# Architecture

Modular monolith: one Python process (FastAPI + worker threads) and a static React frontend.

```
 cameras (file / RTSP / USB)
        │  one CameraWorker thread each: open → read → sample (sample_fps) → reconnect w/ backoff
        ▼
 FrameQueue per camera (bounded, default 2, drop-oldest)        ──► latest frame → /api/cameras/{id}/snapshot
        │
        ▼
 InferenceScheduler (single thread, round-robin over queues)
        │  Detector.predict(frame)   ← one shared detector: ONNXRuntimeDetector | MockDetector (DEMO) | Unavailable
        ▼
 EventEngine (per camera+category, time-based; no identities)
        │  CREATE / UPDATE actions
        ▼
 IncidentSink → SQLite (incidents, audit_logs) + EvidenceStore (JPEG + SHA-256)
        │                                  │
        ├──► EventBus ──► SSE /api/events/stream ──► dashboard
        └──► AlertDispatcher (thread pool) ──► email / signed webhook (off by default)
```

## Backend modules (`backend/src/sentinelvision/`)

| Module | Responsibility |
|---|---|
| `config.py` | Settings: env `SV_*` > `.env` > `configs/default.yaml` (`server:` section) > defaults |
| `camera/sources/` | `CameraSource` interface; `FileSource` (confined to media dir), `RTSPSource`, `USBSource` |
| `camera/worker.py`, `manager.py` | worker lifecycle, status, stats, reconnection, connection test, snapshots |
| `vision/base.py`, `types.py` | `Detector` interface (`load/predict/health/close`), `Detection`, `DetectorHealth` |
| `vision/manifest.py` | model manifest schema + checksum verification |
| `vision/preprocessing.py`, `postprocessing.py` | manifest-driven tensor prep; `rtdetr_postprocessed` / `detr_logits` decoding |
| `vision/backends/` | `onnx_runtime.py`, `mock.py` (DEMO), `null.py` (unavailable) |
| `vision/scheduler.py` | shared inference loop + latency/FPS/backlog metrics |
| `events/engine.py`, `bus.py` | temporal association/dedup; thread-safe SSE fan-out |
| `services/` | `runtime.py` (wires everything), `incidents.py` (sink, transitions, retention), `settings_service.py`, `audit.py` |
| `alerts/` | payload, email (smtplib), webhook (HMAC), dispatcher |
| `storage/evidence.py` | evidence stills, path confinement, integrity |
| `auth/` | Argon2id passwords, sessions, roles, Fernet secret box |
| `api/` | routes + dependencies (auth, permissions, CSRF) |
| `db/` | ORM models, engine/session, programmatic migrations |

## Data model

`users`, `user_sessions` (token SHA-256, expiry, idle), `cameras` (URI without credentials,
encrypted username/password), `incidents` (camera snapshot name, category, state, max model score,
trigger, observation count, model name/version/backend, `is_simulated`, evidence path/hash/bbox,
review note/by), `audit_logs` (actor, action, target, details, source IP), `system_settings`
(JSON runtime settings; secrets stored as `*_enc`).

## Incident states

`NEW → ACKNOWLEDGED → VERIFIED → ESCALATED → CLOSED`, with `FALSE_POSITIVE` reachable from NEW or
ACKNOWLEDGED and `CLOSED` reachable from every open state. The server enforces the table in
`services/incidents.py::TRANSITIONS`.

## Concurrency

Threads for I/O and inference (OpenCV and ONNX Runtime release the GIL); asyncio only for HTTP/SSE.
Queues are bounded so latency cannot grow without limit; when inference is saturated, old frames
are dropped and counted (`frames_dropped`).
