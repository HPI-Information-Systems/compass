#!/bin/bash
#SBATCH --job-name=vllm
#SBATCH --nodes=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/runs/slurm-vllm-%j.out
#
# Serves the Layer-2 model with vLLM in an enroot container and writes its URL to
# experiments/vllm_endpoint (use llm_base_url: file:experiments/vllm_endpoint).
# Submit from the repo root:
#
#   SQSH=/path/to/vllm-openai.sqsh HF_HOME=/path/to/hf sbatch scripts/serve_vllm.sbatch
#
# SQSH: `enroot import docker://vllm/vllm-openai`; the model must be in HF_HOME (offline).
# MOUNTS (src:dst,...) makes file systems visible in the container; adapt --gres.
#
# vLLM 0.25.1 froze intermittently under load with this model, so a watchdog sends a
# test request every 2 min and restarts vLLM inside the job after two failures.
set -euo pipefail

: "${SQSH:?set SQSH to the vLLM .sqsh image}"
: "${HF_HOME:?set HF_HOME to the Hugging Face cache with the model}"
MODEL="${MODEL:-Qwen/Qwen3.6-27B}"
PORT="${PORT:-8000}"
MOUNTS="${MOUNTS:-}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS---enforce-eager}"

echo "NODE: $(hostname)  JOB: ${SLURM_JOB_ID}  IMAGE: ${SQSH}  EXTRA: ${VLLM_EXTRA_ARGS}"
URL="http://$(hostname):${PORT}/v1"
ENDPOINT_FILE="${SLURM_SUBMIT_DIR}/experiments/vllm_endpoint"

# node-local storage for enroot; prefer SLURM_SCRATCH, fall back to /tmp
LOCAL=${SLURM_SCRATCH:-/tmp/$USER/job_$SLURM_JOB_ID}
export ENROOT_CACHE_PATH="$LOCAL/enroot-cache"
export ENROOT_DATA_PATH="$LOCAL/enroot-data"
export ENROOT_RUNTIME_PATH="$LOCAL/enroot-run"
mkdir -p "$ENROOT_CACHE_PATH" "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH"
cleanup() {
  rm -f "$ENDPOINT_FILE"
  [ -n "${SERVER_PID:-}" ] && kill -KILL -- -"$SERVER_PID" 2>/dev/null
  [ -n "${SLURM_SCRATCH:-}" ] || rm -rf "$LOCAL"
}
trap cleanup EXIT

export HF_HUB_OFFLINE=1
nvidia-smi

mount_args=()
if [ -n "$MOUNTS" ]; then
  IFS=',' read -ra mounts <<< "$MOUNTS"
  for m in "${mounts[@]}"; do mount_args+=(--mount "$m"); done
fi

enroot create -n "vllm_${SLURM_JOB_ID}" "$SQSH"

start_server() {
  # own process group, so a frozen server can be killed as a whole
  # shellcheck disable=SC2086
  setsid enroot start --rw "${mount_args[@]}" \
    --env HF_HOME="$HF_HOME" --env HF_HUB_OFFLINE=1 \
    "vllm_${SLURM_JOB_ID}" \
    "$MODEL" \
      --served-model-name detector-llm \
      --host 0.0.0.0 \
      --port "$PORT" \
      --tensor-parallel-size 1 \
      --max-model-len 16384 \
      --gpu-memory-utilization 0.90 \
      --language-model-only \
      --reasoning-parser qwen3 \
      $VLLM_EXTRA_ARGS &
  SERVER_PID=$!
  until curl -sf -m 10 "$URL/models" > /dev/null; do
    kill -0 "$SERVER_PID" 2>/dev/null || return 1
    sleep 20
  done
  echo "$URL" > "$ENDPOINT_FILE"
  echo "$(date '+%F %T') server ready at $URL"
}

stop_server() {
  rm -f "$ENDPOINT_FILE"
  kill -TERM -- -"$SERVER_PID" 2>/dev/null || true
  sleep 20
  kill -KILL -- -"$SERVER_PID" 2>/dev/null || true
  # wait until the GPU memory is free again
  for _ in $(seq 24); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
    sleep 5
  done
}

probe='{"model":"detector-llm","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"Say OK."}],"chat_template_kwargs":{"enable_thinking":false}}'
restarts=0
while true; do
  if ! start_server; then
    echo "$(date '+%F %T') server exited during startup"
    stop_server
    restarts=$((restarts + 1))
    [ "$restarts" -ge 20 ] && exit 1
    continue
  fi
  failures=0
  while kill -0 "$SERVER_PID" 2>/dev/null && [ "$failures" -lt 2 ]; do
    sleep 120
    if curl -sf -m 60 "$URL/chat/completions" -H 'Content-Type: application/json' -d "$probe" > /dev/null; then
      failures=0
    else
      failures=$((failures + 1))
      echo "$(date '+%F %T') watchdog: probe failed ($failures)"
    fi
  done
  restarts=$((restarts + 1))
  echo "$(date '+%F %T') watchdog: restarting vLLM (restart $restarts)"
  stop_server
  [ "$restarts" -ge 20 ] && { echo "too many restarts, giving up"; exit 1; }
done
