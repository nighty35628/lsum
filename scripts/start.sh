#!/usr/bin/env bash
# Start the meeting-asr service in the background on the RK board.
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
CONFIG="${CONFIG:-$ROOT_DIR/meeting_asr/config/default.yaml}"
LOG_FILE="${LOG_FILE:-/tmp/lsum.log}"
PYTHON="${PYTHON:-$ROOT_DIR/.venv/bin/python}"

pid="$(pgrep -f '[m]eeting_asr.main' || true)"
if [[ -n "$pid" ]]; then
  kill -9 $pid || true
  sleep 1
fi

cd "$ROOT_DIR"
: > "$LOG_FILE"
nohup "$PYTHON" -m meeting_asr.main --config "$CONFIG" \
  >"$LOG_FILE" 2>&1 < /dev/null &
echo "$!"
