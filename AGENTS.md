# AGENTS.md - instructions for AI coding agents (and humans)

## Ground rules
- Do not invent package names, APIs, model checkpoints, accuracy figures, camera compatibility or
  licence permissions. Verify on the official source; mark anything unverifiable as UNVERIFIED.
- Never claim a test passed unless it ran. Never present MockDetector output as real detection.
- Never commit secrets, camera credentials, footage, datasets, databases or model weights.
- Do not install packages globally; use `backend/.venv` (uv) and `model/.venv-train`.
- Out of scope: facial recognition, identity/demographic inference, person tracking, intent/action
  recognition, automatic accusations, emergency-service dispatch.

## Layout
- `backend/src/sentinelvision/` - FastAPI app. `camera/` sources+workers, `vision/` detectors +
  scheduler, `events/` engine + SSE bus, `services/` runtime wiring, incidents, settings,
  `alerts/` channels, `storage/` evidence, `auth/` passwords/sessions/roles/crypto, `api/routes/`.
- `backend/alembic/` - migrations (`alembic revision --autogenerate` from `backend/`).
- `frontend/src/` - React app (`pages/`, `components/`, `hooks/`, `api/client.ts`).
- `model/training/`, `model/evaluation/` - dataset, training, export, benchmark, evaluation tools.
- `deploy/` - Dockerfiles, nginx, Compose. `scripts/` - setup/start/test/doctor.

## Commands
- Setup: `scripts/setup.sh --fixture`
- All checks: `scripts/test.sh` (`--docker` also builds images)
- Backend only: `cd backend && .venv/bin/pytest -q && .venv/bin/ruff check src tests alembic`
- Frontend only: `cd frontend && npx tsc -b && npm test && npm run build`
- Environment report: `backend/.venv/bin/python scripts/doctor.py`

## Conventions
- Every protected route depends on `require(Permission.X)`; unsafe methods need the CSRF header.
- Anything that might contain a URL goes through `logging_config.redact()` before logging/returning.
- The camera/event code depends only on `vision.base.Detector`; new detectors implement
  `load/predict/health/close` and must never fabricate output when unavailable.
- Schema changes need an Alembic migration; `tests/integration/test_migrations.py` fails on drift.
- Keep `BUILD_STATUS.md` current.
