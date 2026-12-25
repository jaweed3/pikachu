#!/usr/bin/env bash
# Prepare the shared CUDA venv on pc-putih (run once, outside experiment runs).
# Reuses an existing Python 3.12 + CUDA PyTorch venv so runs do not reinstall
# ~3 GB of CUDA wheels from uv.lock.
set -euo pipefail
SRC="${1:-$HOME/paper_poultry_p2/.venv}"
DST="${PIKACHU_VENV:-$HOME/pikachu-shared/venv}"
mkdir -p "$(dirname "$DST")"
if [ ! -x "$DST/bin/python" ]; then
  cp -a "$SRC" "$DST"
fi
uv pip install --python "$DST/bin/python" soundfile
"$DST/bin/python" -c "import torch, numpy, scipy, soundfile, sklearn, matplotlib; print('env OK', torch.__version__, 'cuda', torch.cuda.is_available())"
