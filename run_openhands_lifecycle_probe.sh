#!/usr/bin/env bash
set -euo pipefail

USER_NAME="${USER:-yokyung}"
BASE_DIR="/work1/${USER_NAME}/skyrl-v0"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_openhands_lifecycle}"
LOG_DIR="${BASE_DIR}/logs/${RUN_ID}"
TMPDIR="${TMPDIR:-${BASE_DIR}/tmp}"
UV_BIN="${UV_BIN:-/home/${USER_NAME}/.local/bin/uv}"
OPENHANDS_PORT="${OPENHANDS_RUNTIME_SERVER_PORT:-3000}"
OPENHANDS_API_KEY="${OPENHANDS_API_KEY:-skyrl-lifecycle-${RUN_ID}}"

mkdir -p \
  "${LOG_DIR}" \
  "${TMPDIR}" \
  "${BASE_DIR}/cache/uv" \
  "${BASE_DIR}/cache/huggingface" \
  "${BASE_DIR}/cache/ray" \
  "${BASE_DIR}/cache/torch" \
  "${BASE_DIR}/cache/openhands-docker"

export TMPDIR
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
export UV_CACHE_DIR="${BASE_DIR}/cache/uv"
export HF_HOME="${BASE_DIR}/cache/huggingface"
export HF_HUB_CACHE="${BASE_DIR}/cache/huggingface/hub"
export TRANSFORMERS_CACHE="${BASE_DIR}/cache/huggingface/transformers"
export TORCH_HOME="${BASE_DIR}/cache/torch"
export RAY_TMPDIR="${BASE_DIR}/cache/ray"
export OPENHANDS_DOCKER_CACHE="${BASE_DIR}/cache/openhands-docker"
export ALLHANDS_API_KEY="${OPENHANDS_API_KEY}"
export OPENHANDS_API_KEY
export SANDBOX_REMOTE_RUNTIME_API_URL="http://127.0.0.1:${OPENHANDS_PORT}"
export SKYRL_RUNTIME_SERVER_TIMING_PATH="${LOG_DIR}/runtime_server_timing.jsonl"
export OPENHANDS_SERVER_MEM_LIMIT="${OPENHANDS_SERVER_MEM_LIMIT:-4g}"
export OPENHANDS_SERVER_MEMSWAP_LIMIT="${OPENHANDS_SERVER_MEMSWAP_LIMIT:-4g}"
export PYTHONUNBUFFERED="1"

PHASE_LOG="${LOG_DIR}/phase_timings.log"
SERVER_LOG="${LOG_DIR}/openhands_runtime_server.log"

available_ram_gb() {
  awk '/MemAvailable:/ { printf "%.0f", $2 / 1024 / 1024 }' /proc/meminfo
}

count_openhands_containers() {
  docker ps --format '{{.Names}}' |
    awk '/^openhands-runtime-/ { count += 1 } END { print count + 0 }'
}

PREEXISTING_OPENHANDS="$(docker ps --format '{{.Names}}' | awk '/^openhands-runtime-/ { print }')"

cleanup() {
  set +e
  if [ -n "${PROBE_PID:-}" ]; then kill "${PROBE_PID}" 2>/dev/null; fi
  if [ -n "${SERVER_PID:-}" ]; then kill "${SERVER_PID}" 2>/dev/null; fi
  for name in $(docker ps --format '{{.Names}}' | awk '/^openhands-runtime-/ { print }'); do
    if ! printf '%s\n' "${PREEXISTING_OPENHANDS}" | grep -Fxq "${name}"; then
      docker stop "${name}" >> "${LOG_DIR}/cleanup.log" 2>&1
    fi
  done
}
trap cleanup EXIT

echo "run_id=${RUN_ID}" | tee -a "${PHASE_LOG}"
echo "initial_available_ram_gb=$(available_ram_gb)" | tee -a "${PHASE_LOG}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | tee "${LOG_DIR}/initial_nvidia_smi.csv"
free -h | tee "${LOG_DIR}/initial_free.log"
docker ps | tee "${LOG_DIR}/initial_docker_ps.log"
df -h "${BASE_DIR}" | tee "${LOG_DIR}/disk_usage.log"

if [ "$(available_ram_gb)" -lt "${SKYRL_MIN_AVAILABLE_RAM_GB:-120}" ]; then
  echo "available RAM below guard" | tee -a "${PHASE_LOG}"
  exit 1
fi

if [ "$(count_openhands_containers)" -ne 0 ]; then
  echo "OpenHands runtime containers already running; refusing to start" | tee -a "${PHASE_LOG}"
  exit 1
fi

echo "starting_openhands_server=$(date --iso-8601=seconds)" | tee -a "${PHASE_LOG}"
"${UV_BIN}" run --isolated --directory . --frozen \
  python -m openhands.runtime.remote_runtime_server.main \
  --host 127.0.0.1 \
  --port "${OPENHANDS_PORT}" \
  > "${SERVER_LOG}" 2>&1 &
SERVER_PID="$!"

SERVER_READY=0
for _ in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:${OPENHANDS_PORT}/registry_prefix" -H "X-API-Key: ${OPENHANDS_API_KEY}" >/dev/null 2>&1; then
    echo "openhands_server_ready=$(date --iso-8601=seconds)" | tee -a "${PHASE_LOG}"
    SERVER_READY=1
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "OpenHands runtime server exited early" | tee -a "${PHASE_LOG}"
    exit 1
  fi
  sleep 1
done
if [ "${SERVER_READY}" -ne 1 ]; then
  echo "OpenHands runtime server did not become ready" | tee -a "${PHASE_LOG}"
  exit 1
fi

IFS=',' read -r -a IMAGE_LIST <<< "${OPENHANDS_PROBE_IMAGES:-docker.io/xingyaoww/sweb.eval.x86_64.project-monai_s_monai-4662,docker.io/xingyaoww/sweb.eval.x86_64.dask_s_dask-10441}"

echo "probe_start=$(date --iso-8601=seconds)" | tee -a "${PHASE_LOG}"
"${UV_BIN}" run --isolated --directory . --frozen \
  python tools/probe_openhands_runtime_lifecycle.py \
    --log-dir "${LOG_DIR}" \
    --api-url "http://127.0.0.1:${OPENHANDS_PORT}" \
    --api-key "${OPENHANDS_API_KEY}" \
    --interval "${OPENHANDS_PROBE_INTERVAL:-0.5}" \
    --images "${IMAGE_LIST[@]}" \
  > "${LOG_DIR}/probe.log" 2>&1 &
PROBE_PID="$!"

set +e
wait "${PROBE_PID}"
PROBE_STATUS="$?"
set -e
echo "probe_exit_status=${PROBE_STATUS}" | tee -a "${PHASE_LOG}"
echo "probe_end=$(date --iso-8601=seconds)" | tee -a "${PHASE_LOG}"
exit "${PROBE_STATUS}"
