# Installation

Three deployment modes are distinct:

| | Native macOS (development / small sites) | Docker CPU | Future Linux edge |
|---|---|---|---|
| Inference | ONNX Runtime CPU **+ CoreML** when available | ONNX Runtime **CPU only** | ONNX Runtime CPU (other EPs untested) |
| Measured RT-DETRv2-r18 640px p50 | 45 ms (CoreML), 204 ms (CPU) | 598 ms (Docker Desktop VM) | not measured |
| USB cameras | yes (macOS Camera permission) | no (no device passthrough configured) | possible with `--device` (untested) |

## 1. Native (macOS 15 / Apple Silicon verified; Linux expected to work, not verified)

Prerequisites: uv, a Python 3.12 interpreter uv can use (`brew install python@3.12` if missing),
Node.js ≥ 24. No global Python packages are installed.

```bash
scripts/setup.sh --fixture          # backend/.venv, frontend/node_modules, data/media/synthetic_fixture.mp4
backend/.venv/bin/python scripts/doctor.py
```

Exact commands the setup script runs:

```bash
cd backend && uv sync --frozen --python "$(command -v python3.12)"
cd frontend && npm ci --no-audit --no-fund
```

Start:

```bash
scripts/start.sh dev                # backend :8000 + Vite :5173 (open http://127.0.0.1:5173)
scripts/start.sh backend            # backend only
scripts/start.sh prod               # build frontend, serve everything from :8000
```

Backend alone, explicitly:

```bash
backend/.venv/bin/uvicorn --factory sentinelvision.main:create_app --host 127.0.0.1 --port 8000
```

Frontend alone: `cd frontend && npm run dev` (proxies `/api` to `SV_BACKEND_URL`, default http://127.0.0.1:8000).

First account: the login page offers one-time administrator setup while no users exist, or:

```bash
backend/.venv/bin/sentinelvision create-user admin --role admin
```

Training environment (optional, separate):

```bash
scripts/setup.sh --with-training
```

## 2. Docker (CPU)

```bash
docker compose -f deploy/docker-compose.yml up -d --build
```

Open http://127.0.0.1:8080. Volumes/mounts:

- `sv-data` (named volume) → `/data`: database, evidence, encryption key.
- `${SV_MODEL_DIR:-../model/weights}` → `/models` (read-only): must contain `manifest.yaml` + weights.
- `${SV_HOST_MEDIA_DIR:-../data/media}` → `/media` (read-only): videos for file cameras.

Useful variables: `SV_DETECTOR=mock` (DEMO), `SV_HTTP_PORT`, `SV_COOKIE_SECURE=true` behind TLS.
The frontend port is bound to 127.0.0.1; put a TLS reverse proxy in front for LAN access.

## 3. Future Linux edge

The same Docker images run on linux/arm64 and should build on linux/amd64. Hardware accelerators
(e.g. other ONNX Runtime execution providers) are not configured or tested; add them as optional
extras and benchmark with `model/training/benchmark.py`.

## Uninstall

Delete the repository folder. Docker: `docker compose -f deploy/docker-compose.yml down -v`
(removes the data volume - this deletes the database and evidence).
