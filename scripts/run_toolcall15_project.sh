#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/orwel/dev_genius/venv/bin/python}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/runs/toolcall15_qwen35_project_$(date +%Y%m%d_%H%M%S)}"
PHASE="${PHASE:-all}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-27B}"
DEVICE="${DEVICE:-cuda:0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
CHANNELS_PER_LAYER="${CHANNELS_PER_LAYER:-8}"
MAX_EVALS="${MAX_EVALS:-16}"
OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://localhost:8000/v1}"
OPENAI_MODEL="${OPENAI_MODEL:-$MODEL_ID}"
OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
OPENAI_TIMEOUT="${OPENAI_TIMEOUT:-600}"
START_SERVER="${START_SERVER:-1}"
SERVER_START_SCRIPT="${SERVER_START_SCRIPT:-$ROOT_DIR/scripts/start_qwen35_vllm_tool_server.sh}"
SERVER_LOG="${SERVER_LOG:-$OUTPUT_DIR/harness_server.log}"
SERVER_WAIT_SECONDS="${SERVER_WAIT_SECONDS:-600}"
BUILD_DIRECT_KERNELS="${BUILD_DIRECT_KERNELS:-1}"

mkdir -p "$OUTPUT_DIR"

run_direct_phase() {
    if [[ "$BUILD_DIRECT_KERNELS" == "1" ]]; then
        "$ROOT_DIR/scripts/build_causal_conv1d_wheel.sh"
    fi
    "$PYTHON_BIN" "$ROOT_DIR/scripts/compare_qwen35_toolcall15.py" \
        --phase direct \
        --model-id "$MODEL_ID" \
        --device "$DEVICE" \
        --output-dir "$OUTPUT_DIR" \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --channels-per-layer "$CHANNELS_PER_LAYER" \
        --max-evals "$MAX_EVALS"
}

wait_for_server() {
    local deadline now
    deadline=$((SECONDS + SERVER_WAIT_SECONDS))
    until curl -fsS "$OPENAI_BASE_URL/models" >/dev/null 2>&1; do
        now=$SECONDS
        if (( now >= deadline )); then
            echo "Timed out waiting for OpenAI-compatible server at $OPENAI_BASE_URL" >&2
            exit 1
        fi
        sleep 5
    done
}

run_openai_phase() {
    local server_pid=""
    if [[ "$START_SERVER" == "1" ]]; then
        mkdir -p "$(dirname "$SERVER_LOG")"
        bash "$SERVER_START_SCRIPT" >"$SERVER_LOG" 2>&1 &
        server_pid=$!
    fi
    cleanup() {
        if [[ -n "$server_pid" ]]; then
            kill "$server_pid" 2>/dev/null || true
        fi
    }
    trap cleanup EXIT
    wait_for_server
    "$PYTHON_BIN" "$ROOT_DIR/scripts/compare_qwen35_toolcall15.py" \
        --phase openai \
        --model-id "$MODEL_ID" \
        --output-dir "$OUTPUT_DIR" \
        --openai-base-url "$OPENAI_BASE_URL" \
        --openai-model "$OPENAI_MODEL" \
        --openai-api-key "$OPENAI_API_KEY" \
        --openai-timeout "$OPENAI_TIMEOUT" \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --channels-per-layer "$CHANNELS_PER_LAYER" \
        --max-evals 0
    trap - EXIT
    cleanup
}

case "$PHASE" in
    direct)
        run_direct_phase
        ;;
    openai)
        run_openai_phase
        ;;
    all)
        run_direct_phase
        run_openai_phase
        ;;
    *)
        echo "Unsupported PHASE=$PHASE. Use direct, openai, or all." >&2
        exit 1
        ;;
esac

echo "Project output: $OUTPUT_DIR"
