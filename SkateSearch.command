#!/bin/bash
set -e
cd "$(dirname "$0")"
PYTHON="python3"
if [ -x .venv/bin/python ]; then
  PYTHON=.venv/bin/python
elif [ -r .local-runtime ]; then
  PYTHON="$(sed -n '1p' .local-runtime)"
  export SKATE_MODEL="$(sed -n '2p' .local-runtime)"
  export HF_HUB_OFFLINE=1
fi
export TOKENIZERS_PARALLELISM=false
if [ ! -f build/index.npz ] || [ ! -f build/docs.npy ]; then
  "$PYTHON" reproduce.py
fi
if [ "$#" -eq 0 ]; then
  exec "$PYTHON" app.py
fi
exec "$PYTHON" search.py "$@"
