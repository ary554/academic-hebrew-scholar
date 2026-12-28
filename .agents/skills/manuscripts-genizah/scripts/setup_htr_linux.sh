#!/usr/bin/env bash
# On-demand lightweight CPU-only Kraken HTR installer for Linux (Antigravity Remote Agents).
# Installs PyTorch CPU wheel (~250 MB instead of 2.5 GB CUDA) + Kraken 7.3 with pinned deps
# (`click<8.3`, `safetensors~=0.7.0`) into an isolated venv:
#   ~/.cache/academic-hebrew-scholar/htr_venv
# Pass `--with-jabert` to install `transformers` + CPU `torch` into a SEPARATE venv
# (`~/.cache/academic-hebrew-scholar/jabert_venv`) so transformers NEVER breaks Kraken's pins.
set -euo pipefail

WITH_JABERT=0
for arg in "$@"; do
  if [ "$arg" = "--with-jabert" ]; then
    WITH_JABERT=1
  fi
done

VENV_DIR="${HTR_VENV_DIR:-$HOME/.cache/academic-hebrew-scholar/htr_venv}"
JABERT_VENV_DIR="${JABERT_VENV_DIR:-$HOME/.cache/academic-hebrew-scholar/jabert_venv}"

# Prefer Python 3.12 / 3.11 / 3.10 (best wheel compatibility with PyTorch + Kraken)
PY_BIN=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    PY_BIN="$(command -v "$cand")"
    break
  fi
done
if [ -z "$PY_BIN" ]; then
  echo "ERROR: python3 not found." >&2
  exit 1
fi

if [ -x "$VENV_DIR/bin/kraken" ]; then
  echo "Kraken HTR venv already installed: $VENV_DIR/bin/kraken"
else
  echo "Creating Kraken HTR venv with $PY_BIN at $VENV_DIR..."
  mkdir -p "$(dirname "$VENV_DIR")"
  "$PY_BIN" -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade --quiet pip wheel

  echo "Installing lightweight CPU-only PyTorch (<=2.14) + Kraken 7.3 (pinned click & safetensors)..."
  "$VENV_DIR/bin/pip" install --quiet \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    "torch<=2.14" torchvision kraken==7.3 "click<8.3" "safetensors~=0.7.0" pillow numpy

  "$VENV_DIR/bin/kraken" --version
  echo "Kraken HTR ready at: $VENV_DIR/bin/kraken"
fi

if [ "$WITH_JABERT" -eq 1 ]; then
  if [ -x "$JABERT_VENV_DIR/bin/python3" ] && "$JABERT_VENV_DIR/bin/python3" -c "import transformers, torch" >/dev/null 2>&1; then
    echo "Isolated JABERT venv already installed: $JABERT_VENV_DIR/bin/python3"
  else
    echo "Creating isolated JABERT venv at $JABERT_VENV_DIR (keeps Kraken dependencies untouched)..."
    mkdir -p "$(dirname "$JABERT_VENV_DIR")"
    "$PY_BIN" -m venv "$JABERT_VENV_DIR"
    "$JABERT_VENV_DIR/bin/pip" install --upgrade --quiet pip wheel
    "$JABERT_VENV_DIR/bin/pip" install --quiet \
      --index-url https://download.pytorch.org/whl/cpu \
      --extra-index-url https://pypi.org/simple \
      torch transformers sentencepiece
    echo "Isolated JABERT ready at: $JABERT_VENV_DIR/bin/python3"
  fi
fi
