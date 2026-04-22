#!/usr/bin/env bash
set -euo pipefail

echo "=== RKNPU driver version ==="
if [[ -r /sys/kernel/debug/rknpu/version ]]; then
    sudo cat /sys/kernel/debug/rknpu/version
else
    echo "WARN: /sys/kernel/debug/rknpu/version not readable"
fi

echo "=== Available NPU cores ==="
ls /dev/dri/*renderD* 2>/dev/null || echo "no renderD nodes"

echo "=== librknnrt.so ==="
ldconfig -p | grep -E "librknnrt|librkllmrt" || echo "not in ldconfig"

echo "=== Python ==="
command -v python3.12 >/dev/null && python3.12 --version || echo "python3.12 NOT installed (need pyenv)"
