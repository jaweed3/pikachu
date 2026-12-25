#!/usr/bin/env bash
# Fixed run entry point for all experiment nodes.
# Uses a prebuilt CUDA venv on pc-putih if present; otherwise builds from uv.lock.
set -euo pipefail
VENV="${PIKACHU_VENV:-$HOME/pikachu-shared/venv}"
if [ -x "$VENV/bin/python" ]; then
  exec "$VENV/bin/python" train.py
fi
exec uv run --locked python train.py
