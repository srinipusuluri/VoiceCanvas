#!/usr/bin/env bash
# Create/refresh the Python 3.11 venv and launch the app.
set -euo pipefail
cd "$(dirname "$0")"

for t in ffmpeg ffprobe; do
  command -v "$t" >/dev/null || { echo "$t not found. Run: brew install ffmpeg"; exit 1; }
done
PY=$(command -v python3.11 || echo /opt/homebrew/bin/python3.11)
[ -x "$PY" ] || { echo "Python 3.11 required. Run: brew install python@3.11"; exit 1; }

VENV=.venv
if ! "$VENV/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 11)' 2>/dev/null; then
  rm -rf "$VENV"
  "$PY" -m venv "$VENV"
fi

REQ_SHA=$( (shasum requirements.txt 2>/dev/null || sha1sum requirements.txt) | cut -d' ' -f1)
if [ "$(cat "$VENV/.req.sha" 2>/dev/null || true)" != "$REQ_SHA" ]; then
  "$VENV/bin/pip" install -q -U pip
  "$VENV/bin/pip" install -r requirements.txt
  echo "$REQ_SHA" > "$VENV/.req.sha"
fi

# Optional MIT engine: ./run.sh --with-chatterbox (installs once into .venv-chatterbox)
if [[ "${1:-}" == "--with-chatterbox" || -x .venv-chatterbox/bin/python ]]; then
  CB=.venv-chatterbox
  [ -x "$CB/bin/python" ] || "$PY" -m venv "$CB"
  CB_SHA=$( (shasum requirements-chatterbox.txt 2>/dev/null || sha1sum requirements-chatterbox.txt) | cut -d' ' -f1)
  if [ "$(cat "$CB/.req.sha" 2>/dev/null || true)" != "$CB_SHA" ]; then
    "$CB/bin/pip" install -q -U pip
    "$CB/bin/pip" install -r requirements-chatterbox.txt
    echo "$CB_SHA" > "$CB/.req.sha"
  fi
fi

export COQUI_TOS_AGREED=1 PYTORCH_ENABLE_MPS_FALLBACK=1 GRADIO_ANALYTICS_ENABLED=False HF_HUB_DISABLE_TELEMETRY=1
exec "$VENV/bin/python" app.py
