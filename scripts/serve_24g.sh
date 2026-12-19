#!/usr/bin/env bash
# Foreground Linux launcher. Only terminate children that this invocation started.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd "$root"
rua=$root/.vendor/Fast-RUA
client=$root/.venv/bin/python
sam=$root/.venv-sam3/bin/python
export PYTHON_BIN=${PYTHON_BIN:-$root/.vendor/serving/envs/server/bin/python}
export MODEL_PATH=${MODEL_PATH:-$root/checkpoints/Fast-RUA-4B-SFT}
export SERVED_NAME=${SERVED_NAME:-fast-rua-4b}
checkpoint=${SAM3_CHECKPOINT_PATH:-$root/checkpoints/sam3.pt}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export HOST=127.0.0.1 PORT=18080 TP_SIZE=1 SPEC_METHOD=none ENABLE_THINKING=false
export GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.65} MAX_MODEL_LEN=${MAX_MODEL_LEN:-24576}
export MAX_NUM_SEQS=1 MAX_NUM_BATCHED_TOKENS=4096 MAX_IMAGES=8 MAX_NEW_TOKENS=2048
export TEMPERATURE=${TEMPERATURE:-0.0} TOP_P=${TOP_P:-1.0}
export HF_HUB_OFFLINE=1
unset PYTHONPATH PYTHONHOME
die() { echo "serve_24g: $*" >&2; exit 1; }

[[ "$CUDA_VISIBLE_DEVICES" != *,* ]] || die "select exactly one GPU with CUDA_VISIBLE_DEVICES"
[[ -f "$MODEL_PATH/config.json" && -s "$checkpoint" ]] || die "missing local weights; see docs/GPU.md"
for py in "$client" "$sam" "$PYTHON_BIN"; do
    [[ -x "$py" ]] || die "missing $py; run bash scripts/setup_gpu.sh"
done
"$client" - <<'PY'
import socket
for port in (18300, 18080, 48710):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError as exc:
            raise SystemExit(f"Local port {port} unavailable: {exc}")
PY

umask 077
mkdir -p runs/servers
logs=$(mktemp -d runs/servers/session.XXXXXXXX)
echo "Logs: $logs"
pids=()
cleanup() {
    trap - EXIT INT TERM
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_ready() {
    local pid=$1 url=$2 log=$3
    pids+=("$pid")
    for ((i=0; i<600; i++)); do
        kill -0 "$pid" 2>/dev/null || die "$pid exited, see $log"
        if curl --noproxy '*' --silent --fail --max-time 2 "$url" >/dev/null; then return; fi
        sleep 1
    done
    die "timed out waiting for $url, see $log"
}

# Run the upstream SAM3 server directly to avoid detaching or sharing a pre-existing daemon.
"$sam" -u "$rua/harness/services/sam3_server.py" --port 18300 \
    --checkpoint "$checkpoint" --cache-images 24 >"$logs/sam3.log" 2>&1 &
wait_ready "$!" http://127.0.0.1:18300/health "$logs/sam3.log"

bash "$rua/serving/serve_vllm.sh" --enforce-eager >"$logs/vllm.log" 2>&1 &
wait_ready "$!" http://127.0.0.1:18080/v1/models "$logs/vllm.log"

"$client" -u "$rua/serving/local_gateway.py" --host 127.0.0.1 --port 48710 \
    --model "$SERVED_NAME" --upstream http://127.0.0.1:18080/v1/chat/completions \
    --temperature "$TEMPERATURE" --top-p "$TOP_P" \
    --records-dir "$logs/gateway_records" >"$logs/gateway.log" 2>&1 &
wait_ready "$!" http://127.0.0.1:48710/health "$logs/gateway.log"

printf 'Ready. Use a second terminal for evaluation. Ctrl+C stops all three services.\n'
printf 'API_BASE=http://127.0.0.1:48710/v1 MODEL=%s SAM3_URL=http://127.0.0.1:18300\n' "$SERVED_NAME"
wait -n || true
die "a service stopped unexpectedly, inspect $logs"
