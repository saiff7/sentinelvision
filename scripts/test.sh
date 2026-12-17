#!/usr/bin/env bash
# Run every automated check. Usage: scripts/test.sh [--docker]
set -euo pipefail
cd "$(dirname "$0")/.."
export SV_CONFIG_FILE=""

echo "==> Ruff (lint + format check)"
( cd backend && .venv/bin/ruff check src tests alembic && .venv/bin/ruff format --check src tests alembic )
backend/.venv/bin/ruff check --config backend/pyproject.toml model/training model/evaluation scripts
backend/.venv/bin/ruff format --check --config backend/pyproject.toml model/training model/evaluation scripts

echo "==> pytest (backend, model tooling, integration, security)"
( cd backend && .venv/bin/pytest -q -p no:cacheprovider )

echo "==> Frontend: type-check, tests, production build"
( cd frontend && npx tsc -b && npm test && npm run build )

echo "==> Docker Compose configuration"
docker compose -f deploy/docker-compose.yml config --quiet && echo "compose config OK"

if [[ "${1:-}" == "--docker" ]]; then
  echo "==> Docker image build"
  docker compose -f deploy/docker-compose.yml build
fi
echo "==> All checks passed"
