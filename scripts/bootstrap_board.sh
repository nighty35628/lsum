#!/usr/bin/env bash
# One-shot bootstrap for Orange Pi 5 Max / RK3588 Arch Linux ARM.
# Assumes: passwordless sudo, internet access, user account.
# NEVER runs `pacman -Syu` — full upgrade is known to break initramfs on the stock image.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_VERSION="3.12.7"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

echo "[1/7] Check NPU driver..."
bash "$(dirname "$0")/check_npu.sh" || true

echo "[2/7] Install system packages..."
sudo pacman -S --needed --noconfirm \
    base-devel git curl wget \
    pyenv \
    zlib bzip2 xz libffi tk openssl sqlite readline \
    libsndfile portaudio \
    || true

echo "[3/7] Install Python $PYTHON_VERSION via pyenv..."
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
if [[ ! -x "$PYENV_ROOT/versions/$PYTHON_VERSION/bin/python3.12" ]]; then
    pyenv install -s "$PYTHON_VERSION"
fi
PY312="$PYENV_ROOT/versions/$PYTHON_VERSION/bin/python3.12"

echo "[4/7] Create venv..."
cd "$REPO_DIR"
"$PY312" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip --index-url "$PIP_INDEX_URL"

echo "[5/7] Install project (stub mode, mirror=$PIP_INDEX_URL)..."
pip install -e ".[dev]" --index-url "$PIP_INDEX_URL"

echo "[6/7] Install device-specific packages (Phase 2)..."
# These wheels are aarch64 only; must be supplied by user (not on PyPI).
# pip install rknn-toolkit-lite2-*-cp312-cp312-linux_aarch64.whl
# pip install rkllm-*-cp312-cp312-linux_aarch64.whl
# pip install onnxruntime==1.16
echo "  (skipped — install manually when models + wheels arrive)"

echo "[7/7] Smoke test (stub mode)..."
python tests/golden_audio/gen_sample.py
pytest tests/unit -x
pytest tests/integration -x

echo ""
echo "Bootstrap complete. Next steps:"
echo "  - Place models into models/"
echo "  - Edit meeting_asr/config/default.yaml (switch backend: rknn/onnx/rkllm)"
echo "  - Run: meeting-asr --config meeting_asr/config/default.yaml"
