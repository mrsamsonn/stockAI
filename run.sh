#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

FRONTEND_PORT="${FRONTEND_PORT:-5173}"
BACKEND_PREFERRED="${BACKEND_PORT:-8000}"
VENV_PY="$ROOT/venv/bin/python"

if [[ ! -x "$VENV_PY" ]]; then
  echo "Missing venv. Run:"
  echo "  python3 -m venv venv"
  echo "  source venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi

ensure_npm_on_path() {
  command -v npm >/dev/null 2>&1 && return 0
  if [[ -s "${NVM_DIR:-$HOME/.nvm}/nvm.sh" ]]; then
    export NVM_DIR="${NVM_DIR:-$HOME/.nvm}"
    # shellcheck source=/dev/null
    . "$NVM_DIR/nvm.sh"
    command -v npm >/dev/null 2>&1 && return 0
  fi
  for prefix in /opt/homebrew /usr/local; do
    if [[ -x "$prefix/bin/npm" ]]; then
      export PATH="$prefix/bin:$PATH"
      return 0
    fi
  done
  return 1
}

if ! ensure_npm_on_path; then
  echo "npm not found. Install Node.js 18+."
  exit 1
fi

port_in_use() { lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }
pick_port() {
  local p="$1"
  local max=$((p + 30))
  while [[ "$p" -le "$max" ]]; do
    if ! port_in_use "$p"; then
      echo "$p"
      return 0
    fi
    p=$((p + 1))
  done
  return 1
}

if [[ ! -d "$ROOT/frontend/node_modules" ]]; then
  echo "Installing frontend dependencies..."
  (cd "$ROOT/frontend" && npm install)
fi

BACKEND_PORT="$(pick_port "$BACKEND_PREFERRED")" || { echo "No free backend port"; exit 1; }
export BACKEND_PORT
if [[ "$BACKEND_PORT" != "$BACKEND_PREFERRED" ]]; then
  echo "Port $BACKEND_PREFERRED busy; using API port $BACKEND_PORT"
fi

cleanup() {
  if [[ -n "${BACKEND_PID:-}" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
    wait "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Starting API http://127.0.0.1:${BACKEND_PORT}"
(cd "$ROOT/backend" && exec "$VENV_PY" -m uvicorn main:app --reload --host 127.0.0.1 --port "$BACKEND_PORT") &
BACKEND_PID=$!

sleep 1
for _ in $(seq 1 40); do
  if curl -sf "http://127.0.0.1:${BACKEND_PORT}/api/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.25
done

echo "Starting UI http://127.0.0.1:${FRONTEND_PORT}"
echo "Press Ctrl+C to stop."
(cd "$ROOT/frontend" && npm run dev -- --host 127.0.0.1 --port "$FRONTEND_PORT")
