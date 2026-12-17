#!/usr/bin/env bash
# Start SentinelVision natively (macOS/Linux).
#   scripts/start.sh dev       backend on 127.0.0.1:8000 + Vite dev server on 127.0.0.1:5173
#   scripts/start.sh backend   backend only
#   scripts/start.sh frontend  Vite dev server only
#   scripts/start.sh prod      build the frontend once and serve everything from the backend on :8000
# Set SV_DETECTOR=mock for the clearly labelled DEMO mode (simulated detections).
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-dev}"
HOST="${SV_HOST:-127.0.0.1}"
PORT="${SV_PORT:-8000}"
UVICORN=(backend/.venv/bin/uvicorn --factory sentinelvision.main:create_app --host "$HOST" --port "$PORT")

case "$MODE" in
  backend) exec "${UVICORN[@]}" ;;
  frontend) cd frontend && exec npm run dev ;;
  prod)
    ( cd frontend && npm run build )
    SV_SERVE_FRONTEND_DIR="$(pwd)/frontend/dist" exec "${UVICORN[@]}" ;;
  dev)
    "${UVICORN[@]}" &
    BACK=$!
    trap 'kill $BACK 2>/dev/null || true' EXIT INT TERM
    ( cd frontend && npm run dev ) ;;
  *) echo "usage: $0 [dev|backend|frontend|prod]" >&2; exit 2 ;;
esac
