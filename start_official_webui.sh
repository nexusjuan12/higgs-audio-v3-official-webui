#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${HIGGS_OFFICIAL_VENV:-$APP_DIR/.venv}"
MODEL_DIR="${HIGGS_OFFICIAL_MODEL_DIR:-$APP_DIR/higgs-audio-v3-tts-4b}"
ASR_MODEL_DIR="${HIGGS_OFFICIAL_ASR_MODEL_DIR:-/home/nexusjuan/models/whisper-base}"
VOICE_DIR="${HIGGS_OFFICIAL_VOICE_DIR:-$APP_DIR/voice_prompts}"
OUTPUT_DIR="${HIGGS_OFFICIAL_OUTPUT_DIR:-$APP_DIR/outputs}"
HOST="${HIGGS_OFFICIAL_HOST:-0.0.0.0}"
PORT="${HIGGS_OFFICIAL_PORT:-7862}"
DTYPE="${HIGGS_OFFICIAL_DTYPE:-auto}"
ASR_DEVICE="${HIGGS_OFFICIAL_ASR_DEVICE:-cpu}"
ASR_DTYPE="${HIGGS_OFFICIAL_ASR_DTYPE:-auto}"
LOG_FILE="${HIGGS_OFFICIAL_LOG:-$APP_DIR/official-webui.log}"
PID_FILE="${HIGGS_OFFICIAL_PID_FILE:-$APP_DIR/official-webui.pid}"
FOREGROUND="${FOREGROUND:-0}"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "Missing Python env: $VENV_DIR"
  exit 1
fi

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "Missing official model: $MODEL_DIR"
  echo "Run .venv/bin/python download_higgs_tts.py first."
  exit 1
fi

if [[ -f "$PID_FILE" ]]; then
  pid="$(cat "$PID_FILE")"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    echo "Official Higgs Audio v3 UI already running: pid=$pid"
    echo "Log: $LOG_FILE"
    exit 0
  fi
fi

mkdir -p "$OUTPUT_DIR" "$(dirname "$LOG_FILE")"
cmd=(
  "$VENV_DIR/bin/python"
  "$APP_DIR/official_webui.py"
  --model-path "$MODEL_DIR"
  --asr-model-path "$ASR_MODEL_DIR"
  --voice-dir "$VOICE_DIR"
  --output-dir "$OUTPUT_DIR"
  --server-name "$HOST"
  --server-port "$PORT"
  --dtype "$DTYPE"
  --asr-device "$ASR_DEVICE"
  --asr-dtype "$ASR_DTYPE"
)

if [[ "$FOREGROUND" == "1" ]]; then
  exec "${cmd[@]}"
fi

setsid "${cmd[@]}" > "$LOG_FILE" 2>&1 < /dev/null &
echo $! > "$PID_FILE"
echo "Started Official Higgs Audio v3 UI: pid=$(cat "$PID_FILE")"
echo "Local URL: http://$HOST:$PORT/"
echo "Log: $LOG_FILE"
