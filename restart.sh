#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi

if [[ ! -x .venv/bin/uvicorn ]]; then
  .venv/bin/pip install -r requirements.txt
fi

if [[ -f .server.pid ]]; then
  OLD_PID="$(cat .server.pid || true)"
  if [[ -n "${OLD_PID}" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    kill "$OLD_PID" || true
    sleep 1
  fi
fi

EXTRA_PIDS="$(pgrep -f 'uvicorn app:app --host 127.0.0.1 --port 8000' || true)"
if [[ -n "$EXTRA_PIDS" ]]; then
  kill $EXTRA_PIDS || true
  sleep 1
fi

nohup .venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000 --reload > .server.log 2>&1 &
NEW_PID=$!
echo "$NEW_PID" > .server.pid

for _ in {1..30}; do
  if curl -fsS http://127.0.0.1:8000/api/status >/dev/null 2>&1; then
    echo "FreshOpenRAG is ready at http://127.0.0.1:8000"
    echo "PID: $NEW_PID"
    echo "Log: $ROOT_DIR/.server.log"
    exit 0
  fi
  sleep 1
done

echo "Server did not become ready. Check $ROOT_DIR/.server.log" >&2
exit 1
