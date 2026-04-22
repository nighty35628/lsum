#!/usr/bin/env bash
# Deploy lsum to Orange Pi 5 Max via rsync over SSH.
# Usage: BOARD=oem@192.168.1.69 bash scripts/deploy_to_board.sh
set -euo pipefail

BOARD="${BOARD:-oem@192.168.1.69}"
REMOTE_DIR="${REMOTE_DIR:-/home/oem/meeting-asr}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "[1/4] rsync project to $BOARD:$REMOTE_DIR ..."
rsync -avz --delete \
  --exclude='.venv' --exclude='__pycache__' --exclude='.pytest_cache' \
  --exclude='sessions' --exclude='.token' --exclude='models' \
  --exclude='.git' \
  "$REPO_DIR/" "$BOARD:$REMOTE_DIR/"

echo "[2/4] ensure audio/ dir on board..."
ssh "$BOARD" "mkdir -p $REMOTE_DIR/audio"

echo "[3/4] seed a sample wav (for file-mode demo)..."
rsync -avz "$REPO_DIR/tests/golden_audio/sample_3speakers.wav" \
  "$BOARD:$REMOTE_DIR/audio/"

echo "[4/4] restart service..."
ssh "$BOARD" "pkill -f 'meeting_asr.main' || true; sleep 1; cd $REMOTE_DIR && nohup .venv/bin/python -m meeting_asr.main --config meeting_asr/config/default.yaml > /tmp/lsum.log 2>&1 &"

sleep 2
echo ""
echo "Done. Open http://${BOARD##*@}:8080 from any LAN browser."
echo "Tail log on board:  ssh $BOARD 'tail -f /tmp/lsum.log'"
