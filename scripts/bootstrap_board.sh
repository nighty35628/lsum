#!/usr/bin/env bash
# One-shot bootstrap for Orange Pi 5 Max / RK3588 Arch Linux ARM.
# Assumes: passwordless sudo, internet access, user account.
# NEVER runs `pacman -Syu` — full upgrade is known to break initramfs on the stock image.
set -euo pipefail

echo "[1/7] Check NPU driver..."
bash "$(dirname "$0")/check_npu.sh" || true

echo "[2/7] Install system packages..."
sudo pacman -S --needed --noconfirm \
    base-devel git curl wget \
    pyenv \
    libsndfile portaudio \
    || true

echo "[3/7] Install Python 3.12 via pyenv..."
if ! command -v python3.12 >/dev/null; then
    pyenv install -s 3.12.7
    pyenv global 3.12.7
fi

echo "[4/7] Create venv..."
cd "$(dirname "$0")/.."
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

echo "[5/7] Install project (stub mode)..."
pip install -e .[dev]

echo "[6/7] Install device-specific packages (Phase 2)..."
# These wheels are aarch64 only; must be supplied by user (not on PyPI).
# pip install rknn-toolkit-lite2-*-cp312-cp312-linux_aarch64.whl
# pip install rkllm-*-cp312-cp312-linux_aarch64.whl
# pip install onnxruntime==1.16
echo "  (skipped — install manually when models + wheels arrive)"

echo "[7/7] Smoke test (stub mode)..."
pytest tests/unit -x
pytest tests/integration -x

echo ""
echo "Bootstrap complete. Next steps:"
echo "  - Place models into models/"
echo "  - Edit meeting_asr/config/default.yaml (switch backend: rknn/onnx/rkllm)"
echo "  - Run: meeting-asr --config meeting_asr/config/default.yaml"
