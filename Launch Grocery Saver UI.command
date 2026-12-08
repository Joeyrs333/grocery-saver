#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "Pulling latest Laval (H7X) prices..."
"$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/main.py" pull || echo "Live pull skipped/partial; starting UI with cached prices."

echo "Starting Grocery Saver UI at http://127.0.0.1:8765 ..."
(sleep 1 && open "http://127.0.0.1:8765") &
exec "$ROOT_DIR/.venv/bin/python" "$ROOT_DIR/main.py" ui --port 8765
