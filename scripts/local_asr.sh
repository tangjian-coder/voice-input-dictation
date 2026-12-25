#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$REPO_DIR/logs"
mkdir -p "$LOG_DIR"

VENV="$HOME/venvs/vllm"
MODEL="${LOCAL_ASR_MODEL_DIR:-$HOME/models/Qwen3-ASR-1.7B}"
SERVED_NAME="${LOCAL_ASR_MODEL_NAME:-Qwen3-ASR-1.7B}"
HOST="127.0.0.1"
PORT="${LOCAL_ASR_PORT:-8000}"
HEALTH_URL="http://${HOST}:${PORT}/health"
PID_FILE="$LOG_DIR/local-asr.pid"
GPU_UTIL="${LOCAL_ASR_GPU_UTIL:-0.35}"

is_healthy() {
  curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1
}

start_server() {
  if is_healthy; then
    echo "already running"
    return 0
  fi
  if [ ! -x "$VENV/bin/vllm" ]; then
    echo "vllm not found at $VENV/bin/vllm" >&2
    return 1
  fi
  if [ ! -d "$MODEL" ]; then
    echo "model not found at $MODEL" >&2
    return 1
  fi
  export CPATH="$HOME/sysroot/usr/include/python3.12:$HOME/sysroot/usr/include${CPATH:+:$CPATH}"
  export VLLM_USE_FLASHINFER_SAMPLER=0
  echo $$ > "$PID_FILE"
  exec "$VENV/bin/vllm" serve "$MODEL" \
    --host "$HOST" --port "$PORT" \
    --served-model-name "$SERVED_NAME" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len 4096
}

stop_server() {
  if [ -f "$PID_FILE" ]; then
    kill "$(cat "$PID_FILE")" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  pkill -f "vllm serve $MODEL" 2>/dev/null || true
  sleep 2
  pkill -f "EngineCore.*$MODEL" 2>/dev/null || true
  echo "stopped"
}

case "${1:-start}" in
  start)
    start_server
    ;;
  stop)
    stop_server
    ;;
  status)
    if is_healthy; then
      echo "running"
      exit 0
    fi
    echo "stopped"
    exit 1
    ;;
  *)
    echo "usage: $0 {start|stop|status}" >&2
    exit 2
    ;;
esac
