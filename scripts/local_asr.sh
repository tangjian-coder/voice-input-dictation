#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$REPO_DIR/logs"
mkdir -p "$LOG_DIR"

VENV="$HOME/venvs/vllm"
MODEL="${LOCAL_ASR_MODEL_DIR:-$HOME/models/Qwen3-ASR-1.7B}"
SERVED_NAME="${LOCAL_ASR_MODEL_NAME:-Qwen3-ASR-1.7B}"
HOST="${LOCAL_ASR_HOST:-0.0.0.0}"
PORT="${LOCAL_ASR_PORT:-18000}"
case "$HOST" in
  0.0.0.0) HEALTH_HOST="127.0.0.1" ;;
  ::) HEALTH_HOST="[::1]" ;;
  *:*) HEALTH_HOST="[$HOST]" ;;
  *) HEALTH_HOST="$HOST" ;;
esac
HEALTH_URL="http://${HEALTH_HOST}:${PORT}/health"
PID_FILE="$LOG_DIR/local-asr.pid"
GPU_UTIL="${LOCAL_ASR_GPU_UTIL:-0.35}"

is_healthy() {
  curl --noproxy '*' -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1
}

pid_is_vllm() {
  local pid="$1"
  [ -n "$pid" ] || return 1
  [ -r "/proc/$pid/cmdline" ] || return 1
  tr '\0' ' ' < "/proc/$pid/cmdline" | grep -Fq "vllm serve $MODEL"
}

start_server() {
  if is_healthy; then
    echo "already running"
    return 0
  fi
  if [ -f "$PID_FILE" ] && pid_is_vllm "$(cat "$PID_FILE" 2>/dev/null || true)"; then
    echo "already starting"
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
  local pid=""
  if [ -f "$PID_FILE" ]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if pid_is_vllm "$pid"; then
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 20); do
        if ! kill -0 "$pid" 2>/dev/null; then
          break
        fi
        sleep 0.5
      done
      if kill -0 "$pid" 2>/dev/null; then
        kill -9 "$pid" 2>/dev/null || true
      fi
    fi
    rm -f "$PID_FILE"
  fi
  pkill -f "vllm serve $MODEL" 2>/dev/null || true
  sleep 1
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
    if [ -f "$PID_FILE" ] && pid_is_vllm "$(cat "$PID_FILE" 2>/dev/null || true)"; then
      echo "starting"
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
