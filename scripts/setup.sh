#!/usr/bin/env bash
# Set up SentinelVision for native development. Installs nothing globally:
#   - backend deps into backend/.venv (Python 3.12, via uv)
#   - frontend deps into frontend/node_modules (npm ci)
# Usage: scripts/setup.sh [--with-training] [--fixture]
set -euo pipefail
cd "$(dirname "$0")/.."

need() { command -v "$1" >/dev/null 2>&1 || { echo "ERROR: '$1' not found. $2" >&2; exit 1; }; }
need uv "Install uv (https://docs.astral.sh/uv/) e.g. 'brew install uv'."
need node "Install Node.js >= 24."
need npm "npm ships with Node.js."

PY312="$(command -v python3.12 || true)"
echo "==> Backend: uv sync (Python 3.12) -> backend/.venv"
( cd backend && uv sync --frozen ${PY312:+--python "$PY312"} )

echo "==> Frontend: npm ci -> frontend/node_modules"
( cd frontend && npm ci --no-audit --no-fund )

mkdir -p data/media data/evidence
[ -f .env ] || { cp .env.example .env; echo "==> Created .env from .env.example"; }

for arg in "$@"; do
  case "$arg" in
    --with-training)
      echo "==> Training env: model/.venv-train (separate from the app env)"
      uv venv model/.venv-train ${PY312:+--python "$PY312"}
      VIRTUAL_ENV=model/.venv-train uv pip install -r model/requirements-train.txt ;;
    --fixture)
      echo "==> Generating SYNTHETIC test video into data/media"
      backend/.venv/bin/sentinelvision generate-fixture ;;
  esac
done

echo "==> Done. Next: backend/.venv/bin/python scripts/doctor.py && scripts/start.sh dev"
