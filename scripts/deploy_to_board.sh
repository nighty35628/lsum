#!/usr/bin/env bash
# Deploy lsum to Orange Pi 5 Max via rsync over SSH.
# Usage: BOARD=oem@192.168.1.69 bash scripts/deploy_to_board.sh
set -euo pipefail

BOARD="${BOARD:-orangepi@192.168.1.69}"
REMOTE_DIR="${REMOTE_DIR:-/home/orangepi/meeting-asr}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

sync_if_present() {
  local path="$1"
  if [[ -e "$REPO_DIR/$path" ]]; then
    rsync -avz "$REPO_DIR/$path" "$BOARD:$REMOTE_DIR/$path"
  fi
}

echo "[1/4] rsync project to $BOARD:$REMOTE_DIR ..."
rsync -avz --delete \
  --exclude='.venv' --exclude='venv' --exclude='__pycache__' --exclude='.pytest_cache' \
  --exclude='sessions' --exclude='audio' --exclude='.token' --exclude='models' \
  --exclude='.git' --exclude='.claude' --exclude='bench' --exclude='meeting_asr.egg-info' \
  "$REPO_DIR/" "$BOARD:$REMOTE_DIR/"

echo "[2/4] ensure audio/ dir on board..."
ssh "$BOARD" "mkdir -p $REMOTE_DIR/audio $REMOTE_DIR/models/sensevoice-rknn2 $REMOTE_DIR/models/qwen3-0.6b-rkllm $REMOTE_DIR/models/qwen3-1.7b-rkllm; rm -rf $REMOTE_DIR/venv"

echo "[3/4] seed a sample wav (for file-mode demo)..."
rsync -avz "$REPO_DIR/tests/golden_audio/sample_3speakers.wav" \
  "$BOARD:$REMOTE_DIR/audio/"
sync_if_present "models/sensevoice-rknn2/am.mvn"
sync_if_present "models/sensevoice-rknn2/chn_jpn_yue_eng_ko_spectok.bpe.model"
sync_if_present "models/sensevoice-rknn2/embedding.npy"
sync_if_present "models/sensevoice-rknn2/fsmn-am.mvn"
sync_if_present "models/sensevoice-rknn2/fsmn-config.yaml"
sync_if_present "models/sensevoice-rknn2/fsmnvad-offline.onnx"
sync_if_present "models/sensevoice-rknn2/sense-voice-encoder.rknn"
sync_if_present "models/qwen3-0.6b-rkllm/Qwen3-0.6B-rk3588-w8a8-opt-1-hybrid-ratio-0.5.rkllm"
sync_if_present "models/qwen3-1.7b-rkllm/Qwen3-1.7B-w8a8-rk3588.rkllm"
sync_if_present "models/campplus.onnx"

echo "[4/4] restart service..."
ssh "$BOARD" "bash $REMOTE_DIR/scripts/start.sh"

sleep 2
echo ""
echo "Done. Open http://${BOARD##*@}:8080 from any LAN browser."
echo "Tail log on board:  ssh $BOARD 'tail -f /tmp/lsum.log'"
