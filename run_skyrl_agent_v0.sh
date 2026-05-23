#!/usr/bin/env bash
set -euo pipefail

USER_NAME="${USER:-yokyung}"
BASE_DIR="/work1/${USER_NAME}/skyrl-v0"
RUN_ID="${RUN_ID:-$(date +%Y%m%d)_1gpu${SKYRL_CUDA_VISIBLE_DEVICES:-0}_batch2_traj1_conc2_steps3}"
LOG_DIR="${BASE_DIR}/logs/${RUN_ID}"
TMPDIR="${TMPDIR:-${BASE_DIR}/tmp}"
UV_BIN="${UV_BIN:-/home/${USER_NAME}/.local/bin/uv}"
MODEL_PATH="${SKYRL_MODEL_PATH:-${BASE_DIR}/models/Qwen3-4B}"
DATA_PATH="${SKYRL_DATA_PATH:-${BASE_DIR}/data/SkyRL-v0-293-data}"
GPU_ID="${SKYRL_CUDA_VISIBLE_DEVICES:-0}"
OPENHANDS_PORT="${OPENHANDS_RUNTIME_SERVER_PORT:-3000}"
OPENHANDS_API_KEY="${OPENHANDS_API_KEY:-skyrl-local-${RUN_ID}}"
SKYRL_MAX_PROMPT_LENGTH="${SKYRL_MAX_PROMPT_LENGTH:-12000}"
SKYRL_MAX_RESPONSE_LENGTH="${SKYRL_MAX_RESPONSE_LENGTH:-1536}"
SKYRL_MAX_STARTING_MESSAGE_LENGTH="${SKYRL_MAX_STARTING_MESSAGE_LENGTH:-${SKYRL_MAX_PROMPT_LENGTH}}"
SKYRL_TURN_MAX_NEW_TOKENS="${SKYRL_TURN_MAX_NEW_TOKENS:-${SKYRL_MAX_RESPONSE_LENGTH}}"
SKYRL_MAX_EVENT_MESSAGE_CHARS="${SKYRL_MAX_EVENT_MESSAGE_CHARS:-8192}"
ROLLOUT_DTYPE="${SKYRL_ACTOR_MODEL_DTYPE:-bfloat16}"
if [ "${ROLLOUT_DTYPE}" = "bf16" ]; then
  ROLLOUT_DTYPE="bfloat16"
fi

mkdir -p \
  "${LOG_DIR}" \
  "${TMPDIR}" \
  "${BASE_DIR}/cache/uv" \
  "${BASE_DIR}/cache/huggingface" \
  "${BASE_DIR}/cache/ray" \
  "${BASE_DIR}/cache/torch" \
  "${BASE_DIR}/cache/openhands-docker" \
  "${BASE_DIR}/checkpoints/${RUN_ID}" \
  "${BASE_DIR}/rollouts/${RUN_ID}"

export TMPDIR
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
export UV_CACHE_DIR="${BASE_DIR}/cache/uv"
export HF_HOME="${BASE_DIR}/cache/huggingface"
export HF_HUB_CACHE="${BASE_DIR}/cache/huggingface/hub"
export TRANSFORMERS_CACHE="${BASE_DIR}/cache/huggingface/transformers"
export TORCH_HOME="${BASE_DIR}/cache/torch"
export RAY_TMPDIR="${BASE_DIR}/cache/ray"
export RAY_RUNTIME_ENV_HOOK="ray._private.runtime_env.uv_runtime_env_hook.hook"
export OPENHANDS_DOCKER_CACHE="${BASE_DIR}/cache/openhands-docker"
export ALLHANDS_API_KEY="${OPENHANDS_API_KEY}"
export OPENHANDS_API_KEY
export SANDBOX_REMOTE_RUNTIME_API_URL="http://127.0.0.1:${OPENHANDS_PORT}"
export SKYRL_AGENT_TIMING_PATH="${LOG_DIR}/agent_timing.jsonl"
export SKYRL_RUNTIME_SERVER_TIMING_PATH="${LOG_DIR}/runtime_server_timing.jsonl"
export SKYRL_DEEP_RESOURCE_TRACE_PATH="${SKYRL_DEEP_RESOURCE_TRACE_PATH:-${LOG_DIR}/deep_resource_trace.jsonl}"
export OPENHANDS_SERVER_MEM_LIMIT="${OPENHANDS_SERVER_MEM_LIMIT:-4g}"
export OPENHANDS_SERVER_MEMSWAP_LIMIT="${OPENHANDS_SERVER_MEMSWAP_LIMIT:-4g}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export SGLANG_HOST_IP="127.0.0.1"
export HOST_IP="127.0.0.1"
export WANDB_DISABLED="true"
export PYTHONUNBUFFERED="1"
export SKYRL_MAX_EVENT_MESSAGE_CHARS

TRAIN_LOG="${LOG_DIR}/train.log"
SERVER_LOG="${LOG_DIR}/openhands_runtime_server.log"
SAFETY_LOG="${LOG_DIR}/safety_watch.log"
GPU_LOG="${LOG_DIR}/gpu_util.csv"
DOCKER_STATS_LOG="${LOG_DIR}/docker_stats.csv"
MEM_BREAKDOWN_LOG="${LOG_DIR}/mem_breakdown.csv"
DISK_LOG="${LOG_DIR}/disk_usage.log"
PHASE_LOG="${LOG_DIR}/phase_timings.log"

touch "${SKYRL_AGENT_TIMING_PATH}" "${SKYRL_RUNTIME_SERVER_TIMING_PATH}"
echo "timestamp,available_ram_gb,run_ram_delta_gb,max_gpu_used_mib,openhands_containers" > "${SAFETY_LOG}"
echo "timestamp,gpu_index,memory_used_mib,memory_total_mib,utilization_gpu_pct" > "${GPU_LOG}"
echo "timestamp,name,mem_usage,cpu_pct,mem_pct" > "${DOCKER_STATS_LOG}"

if [ ! -x "${UV_BIN}" ]; then
  echo "uv not found or not executable at ${UV_BIN}" | tee -a "${PHASE_LOG}"
  exit 1
fi
if [ ! -d "${MODEL_PATH}" ]; then
  echo "model path missing: ${MODEL_PATH}" | tee -a "${PHASE_LOG}"
  exit 1
fi
if [ ! -f "${DATA_PATH}/train.parquet" ] || [ ! -f "${DATA_PATH}/validation.parquet" ]; then
  echo "dataset missing train.parquet or validation.parquet under ${DATA_PATH}" | tee -a "${PHASE_LOG}"
  exit 1
fi

available_ram_gb() {
  awk '/MemAvailable:/ { printf "%.0f", $2 / 1024 / 1024 }' /proc/meminfo
}

gpu_used_mib() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
    awk -F, -v gpus="${GPU_ID}" '
      BEGIN { split(gpus, wanted, ","); for (i in wanted) selected[wanted[i] + 0] = 1 }
      {
        idx = $1 + 0
        gsub(/ /, "", $2)
        if (idx in selected && $2 + 0 > max_used) max_used = $2 + 0
      }
      END { print max_used + 0 }
    '
}

count_new_openhands_containers() {
  docker ps --format '{{.Names}}' |
    awk '/^openhands-runtime-/ { count += 1 } END { print count + 0 }'
}

PREEXISTING_OPENHANDS="$(docker ps --format '{{.Names}}' | awk '/^openhands-runtime-/ { print }')"
INITIAL_AVAILABLE_RAM_GB="$(available_ram_gb)"

echo "run_id=${RUN_ID}" | tee -a "${PHASE_LOG}"
echo "initial_available_ram_gb=${INITIAL_AVAILABLE_RAM_GB}" | tee -a "${PHASE_LOG}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | tee "${LOG_DIR}/initial_nvidia_smi.csv"
free -h | tee "${LOG_DIR}/initial_free.log"
docker ps | tee "${LOG_DIR}/initial_docker_ps.log"
df -h "${BASE_DIR}" | tee -a "${DISK_LOG}"

if [ "${INITIAL_AVAILABLE_RAM_GB}" -lt "${SKYRL_MIN_AVAILABLE_RAM_GB:-180}" ]; then
  echo "available RAM below guard: ${INITIAL_AVAILABLE_RAM_GB} GiB" | tee -a "${PHASE_LOG}"
  exit 1
fi

GPU_USED="$(gpu_used_mib)"
if [ "${GPU_USED}" -gt 1024 ]; then
  echo "chosen GPU ${GPU_ID} is not idle enough: ${GPU_USED} MiB used" | tee -a "${PHASE_LOG}"
  exit 1
fi

if [ "$(count_new_openhands_containers)" -ne 0 ]; then
  echo "OpenHands runtime containers already running; refusing to start" | tee -a "${PHASE_LOG}"
  exit 1
fi

cleanup() {
  set +e
  if [ -n "${TRAIN_PID:-}" ]; then kill "${TRAIN_PID}" 2>/dev/null; fi
  if [ -n "${SERVER_PID:-}" ]; then kill "${SERVER_PID}" 2>/dev/null; fi
  if [ -n "${SAFETY_PID:-}" ]; then kill "${SAFETY_PID}" 2>/dev/null; fi
  if [ -n "${GPU_PID:-}" ]; then kill "${GPU_PID}" 2>/dev/null; fi
  if [ -n "${DOCKER_PID:-}" ]; then kill "${DOCKER_PID}" 2>/dev/null; fi
  if [ -n "${MEM_BREAKDOWN_PID:-}" ]; then kill "${MEM_BREAKDOWN_PID}" 2>/dev/null; fi
  if [ -n "${RESOURCE_ATTR_PID:-}" ]; then kill "${RESOURCE_ATTR_PID}" 2>/dev/null; fi
  for name in $(docker ps --format '{{.Names}}' | awk '/^openhands-runtime-/ { print }'); do
    if ! printf '%s\n' "${PREEXISTING_OPENHANDS}" | grep -Fxq "${name}"; then
      docker stop "${name}" >> "${LOG_DIR}/cleanup.log" 2>&1
    fi
  done
  rm -rf "${BASE_DIR}/checkpoints/${RUN_ID}"
  df -h "${BASE_DIR}" >> "${DISK_LOG}" 2>&1
}
trap cleanup EXIT

safety_watch() {
  while true; do
    now="$(date --iso-8601=seconds)"
    avail="$(available_ram_gb)"
    delta="$((INITIAL_AVAILABLE_RAM_GB - avail))"
    gpu_used="$(gpu_used_mib)"
    containers="$(count_new_openhands_containers)"
    echo "${now},${avail},${delta},${gpu_used},${containers}" >> "${SAFETY_LOG}"
    if [ "${avail}" -lt "${SKYRL_MIN_AVAILABLE_RAM_GB:-180}" ] ||
       [ "${delta}" -gt "${SKYRL_MAX_RUN_RAM_DELTA_GB:-120}" ] ||
       [ "${gpu_used}" -gt "${SKYRL_MAX_GPU_MEM_MIB:-110000}" ] ||
       [ "${containers}" -gt "${SKYRL_MAX_OPENHANDS_CONTAINERS:-6}" ]; then
      echo "safety guard tripped at ${now}" | tee -a "${PHASE_LOG}"
      if [ -n "${TRAIN_PID:-}" ]; then kill "${TRAIN_PID}" 2>/dev/null; fi
      break
    fi
    sleep 5
  done
}

gpu_watch() {
  while true; do
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits |
      awk -F, -v ts="$(date --iso-8601=seconds)" '{ gsub(/ /, "", $1); gsub(/ /, "", $2); gsub(/ /, "", $3); gsub(/ /, "", $4); print ts "," $1 "," $2 "," $3 "," $4 }' >> "${GPU_LOG}"
    sleep 5
  done
}

docker_stats_watch() {
  while true; do
    docker stats --no-stream --format '{{.Name}},{{.MemUsage}},{{.CPUPerc}},{{.MemPerc}}' |
      awk -v ts="$(date --iso-8601=seconds)" '{ print ts "," $0 }' >> "${DOCKER_STATS_LOG}"
    sleep 10
  done
}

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
  sleep 2
done
if [ "${SERVER_READY}" -ne 1 ]; then
  echo "OpenHands runtime server did not become ready" | tee -a "${PHASE_LOG}"
  exit 1
fi

safety_watch &
SAFETY_PID="$!"
gpu_watch &
GPU_PID="$!"
docker_stats_watch &
DOCKER_PID="$!"
python tools/sample_mem_breakdown.py "${MEM_BREAKDOWN_LOG}" "${SKYRL_MEM_BREAKDOWN_INTERVAL:-5}" > "${LOG_DIR}/mem_breakdown_sampler.log" 2>&1 &
MEM_BREAKDOWN_PID="$!"
python tools/sample_resource_attribution.py "${LOG_DIR}" "${SKYRL_RESOURCE_ATTR_INTERVAL:-5}" "${MODEL_PATH}" > "${LOG_DIR}/resource_attribution_sampler.log" 2>&1 &
RESOURCE_ATTR_PID="$!"

echo "train_start=$(date --iso-8601=seconds)" | tee -a "${PHASE_LOG}"
"${UV_BIN}" run --isolated --directory . --frozen -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="['${DATA_PATH}/train.parquet']" \
  data.val_files="['${DATA_PATH}/validation.parquet']" \
  data.train_batch_size="${SKYRL_BATCH_SIZE:-2}" \
  data.max_prompt_length="${SKYRL_MAX_PROMPT_LENGTH}" \
  data.max_response_length="${SKYRL_MAX_RESPONSE_LENGTH}" \
  data.truncation='error' \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.ppo_mini_batch_size="${SKYRL_BATCH_SIZE:-2}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
  actor_rollout_ref.actor.use_kl_loss="${SKYRL_USE_KL_LOSS:-False}" \
  actor_rollout_ref.actor.kl_loss_coef=0.0 \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.2 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${SKYRL_TP_SIZE:-1}" \
  actor_rollout_ref.rollout.name=async \
  actor_rollout_ref.rollout.dtype="${ROLLOUT_DTYPE}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${SKYRL_GPU_MEM_UTIL:-0.45}" \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.n_trajectories="${SKYRL_NUM_TRAJ:-1}" \
  actor_rollout_ref.rollout.sampling_params.temperature=0.6 \
  actor_rollout_ref.rollout.temperature=0.6 \
  actor_rollout_ref.rollout.sampling_params.top_p=0.95 \
  actor_rollout_ref.rollout.top_p=0.95 \
  actor_rollout_ref.rollout.sampling_params.top_k=20 \
  actor_rollout_ref.rollout.sampling_params.max_new_tokens="${SKYRL_TURN_MAX_NEW_TOKENS}" \
  actor_rollout_ref.rollout.sampling_params.repetition_penalty=1.5 \
  actor_rollout_ref.rollout.max_parallel_agents="${SKYRL_MAX_PARALLEL_AGENTS:-2}" \
  actor_rollout_ref.rollout.max_eval_parallel_agents="${SKYRL_MAX_EVAL_PARALLEL_AGENTS:-2}" \
  actor_rollout_ref.rollout.max_iterations="${SKYRL_MAX_ITERATIONS:-5}" \
  actor_rollout_ref.rollout.enable_memory_saver=True \
  actor_rollout_ref.rollout.qwen3_enable_thinking=False \
  actor_rollout_ref.rollout.log_messages_dir="${LOG_DIR}/messages" \
  +actor_rollout_ref.rollout.max_starting_message_length="${SKYRL_MAX_STARTING_MESSAGE_LENGTH}" \
  actor_rollout_ref.actor.masking=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  reward_model.reward_manager="swebench" \
  algorithm.use_kl_in_reward=False \
  trainer.critic_warmup=0 \
  trainer.logger="['console']" \
  trainer.project_name="skyrl-v0-characterization" \
  trainer.experiment_name="${RUN_ID}" \
  trainer.default_local_dir="${BASE_DIR}/checkpoints/${RUN_ID}" \
  trainer.resume_mode=disable \
  trainer.max_actor_ckpt_to_keep=1 \
  trainer.n_gpus_per_node="${SKYRL_N_GPUS_TRAIN:-1}" \
  trainer.nnodes=1 \
  trainer.save_freq="${SKYRL_SAVE_FREQ:--1}" \
  data.dataloader_num_workers=0 \
  actor_rollout_ref.exchange_size=500000000 \
  trainer.test_freq="${SKYRL_TEST_FREQ:--1}" \
  trainer.total_training_steps="${SKYRL_TOTAL_TRAIN_STEPS:-3}" \
  trainer.total_epochs=100 \
  > "${TRAIN_LOG}" 2>&1 &
TRAIN_PID="$!"

set +e
wait "${TRAIN_PID}"
TRAIN_STATUS="$?"
set -e
echo "train_exit_status=${TRAIN_STATUS}" | tee -a "${PHASE_LOG}"
echo "train_end=$(date --iso-8601=seconds)" | tee -a "${PHASE_LOG}"
exit "${TRAIN_STATUS}"
