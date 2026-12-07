#!/usr/bin/env bash
# Start the assistant: API at http://localhost:8000/api/chat, UI at http://localhost:8000
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv is not installed (https://github.com/astral-sh/uv)." >&2
  exit 1
fi

[ -d .venv ] || uv venv
uv pip install --python .venv/bin/python -q -r requirements.txt

if [ ! -f .env ]; then
  echo "Note: no .env file. Copy .env.example to .env and set FIREWORKS_API_KEY." >&2
fi
if [ ! -f app_ui/dist/index.html ]; then
  echo "Note: app_ui/dist is missing; build it with: (cd app_ui && npm install && npm run build)" >&2
fi

exec .venv/bin/uvicorn --app-dir app_backend app.api.server:app --host 127.0.0.1 --port "${PORT:-8000}"
