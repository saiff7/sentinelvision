# Development

## Layout
See [AGENTS.md](../AGENTS.md) and [architecture.md](architecture.md).

## Everyday commands
```bash
scripts/setup.sh --fixture
SV_DETECTOR=mock scripts/start.sh dev
scripts/test.sh
```

Backend only:
```bash
cd backend
.venv/bin/pytest -q                        # unit, integration, security, model tooling
.venv/bin/ruff check src tests alembic && .venv/bin/ruff format --check src tests alembic
```

Frontend only:
```bash
cd frontend && npx tsc -b && npm test && npm run build
```

## Tests that matter
- `tests/integration/test_pipeline.py` - synthetic video → scheduler → engine → incident → review (DEMO detector).
- `tests/integration/test_server_e2e.py` - real uvicorn process, SSE over TCP.
- `tests/unit/test_onnx_detector.py` - tiny hand-built ONNX graphs with known outputs; CoreML provider on macOS.
- `tests/integration/test_migrations.py` - upgrade/downgrade + model/migration drift.
- `tests/security/` - auth coverage of every protected route, secret handling.

Tests never use a physical camera, real footage or a real firearm model.

## Database changes
```bash
cd backend
SV_DATABASE_URL=sqlite:////tmp/gen.db SV_CONFIG_FILE= .venv/bin/alembic revision --autogenerate -m "describe change"
```
Review the generated file; the drift test fails until models and migrations agree.

## Adding a detector backend
Implement `vision.base.Detector` (`load`, `predict`, `health`, `close`), return `Detection`s with
`is_simulated=False` only for real inference, never raise from `load()` for a missing model (set
UNAVAILABLE), and register it in `vision/factory.py`.

## Adding a camera source
Implement `camera.sources.base.CameraSource`; raise `SourceError` (credential-free) on open failure;
set `is_live`. Wire it in `CameraManager.build_source` and the API validation.
