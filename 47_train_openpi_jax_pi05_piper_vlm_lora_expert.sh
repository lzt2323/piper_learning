#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/test
OPENPI_DIR=${OPENPI_DIR:-${ROOT}/openpi}
REQUESTED_ENV=${OP_ENV:-${ROOT}/op}
FALLBACK_ENV=${FALLBACK_ENV:-${OPENPI_DIR}/.venv}

activate_env() {
  local env_path="$1"
  # shellcheck disable=SC1091
  source "${env_path}/bin/activate"
}

if [[ ! -x "${REQUESTED_ENV}/bin/python" ]]; then
  echo "Requested OP_ENV does not contain python: ${REQUESTED_ENV}" >&2
  exit 1
fi

activate_env "${REQUESTED_ENV}"
if ! python - <<'PY' >/dev/null 2>&1
import jax, flax, tyro, torch
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import openpi
PY
then
  if [[ -x "${FALLBACK_ENV}/bin/python" ]]; then
    echo "OP_ENV=${REQUESTED_ENV} is missing openpi training dependencies; using ${FALLBACK_ENV}" >&2
    deactivate 2>/dev/null || true
    activate_env "${FALLBACK_ENV}"
  else
    echo "OP_ENV=${REQUESTED_ENV} is missing openpi training dependencies, and fallback env was not found." >&2
    exit 1
  fi
fi

cd "${OPENPI_DIR}"

export PYTHONPATH="${OPENPI_DIR}/src:${PYTHONPATH:-}"
export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-${ROOT}/openpi_cache}
export HF_HOME=${HF_HOME:-${ROOT}/.hf_cache}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-${ROOT}/.hf_cache/datasets}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false

export WANDB_DIR=${WANDB_DIR:-${ROOT}/outputs/wandb}
export WANDB_CONFIG_DIR=${WANDB_CONFIG_DIR:-${ROOT}/outputs/wandb/config}
export WANDB_CACHE_DIR=${WANDB_CACHE_DIR:-${ROOT}/outputs/wandb/cache}
export WANDB_DATA_DIR=${WANDB_DATA_DIR:-${ROOT}/outputs/wandb/data}
export WANDB_MODE=${WANDB_MODE:-offline}
export TMPDIR=${TMPDIR:-${ROOT}/outputs/wandb/tmp}

mkdir -p \
  "${ROOT}/outputs/openpi_checkpoints" \
  "${ROOT}/outputs/openpi_assets" \
  "${ROOT}/outputs/openpi_lerobot_compat" \
  "${WANDB_DIR}" \
  "${WANDB_CONFIG_DIR}" \
  "${WANDB_CACHE_DIR}" \
  "${WANDB_DATA_DIR}" \
  "${TMPDIR}" \
  "${HF_DATASETS_CACHE}"

DATASET_ROOT=${DATASET_ROOT:-${ROOT}/dataset/feed_old_people_task_segments_csv1}
DATASET_REPO_ID=${DATASET_REPO_ID:-lzt/feed-demo}
BASE_PARAMS=${BASE_PARAMS:-${ROOT}/openpi_cache/openpi-assets/checkpoints/pi05_base/params}
TASK_NAME=${TASK_NAME:-"Feed this elderly person"}

BATCH_SIZE=${BATCH_SIZE:-16}
STEPS=${STEPS:-20000}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000}
LOG_INTERVAL=${LOG_INTERVAL:-20}
NUM_WORKERS=${NUM_WORKERS:-4}
LR=${LR:-7e-6}
DECAY_LR=${DECAY_LR:-1e-7}
WARMUP_STEPS=${WARMUP_STEPS:-1000}
DECAY_STEPS=${DECAY_STEPS:-20000}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
GRAD_CLIP_NORM=${GRAD_CLIP_NORM:-1.0}
ACTION_DIM=${ACTION_DIM:-32}
ACTION_HORIZON=${ACTION_HORIZON:-50}
MAX_TOKEN_LEN=${MAX_TOKEN_LEN:-200}
FSDP_DEVICES=${FSDP_DEVICES:-1}

RUN_NAME=${RUN_NAME:-pi05_piper_feed_vlm_lora_expert_jax_${STEPS}_bs${BATCH_SIZE}_lr${LR}}

args=(
  --dataset-root "${DATASET_ROOT}"
  --dataset-repo-id "${DATASET_REPO_ID}"
  --base-params "${BASE_PARAMS}"
  --task-name "${TASK_NAME}"
  --exp-name "${RUN_NAME}"
  --batch-size "${BATCH_SIZE}"
  --steps "${STEPS}"
  --save-interval "${SAVE_INTERVAL}"
  --log-interval "${LOG_INTERVAL}"
  --num-workers "${NUM_WORKERS}"
  --lr "${LR}"
  --decay-lr "${DECAY_LR}"
  --warmup-steps "${WARMUP_STEPS}"
  --decay-steps "${DECAY_STEPS}"
  --weight-decay "${WEIGHT_DECAY}"
  --grad-clip-norm "${GRAD_CLIP_NORM}"
  --action-dim "${ACTION_DIM}"
  --action-horizon "${ACTION_HORIZON}"
  --max-token-len "${MAX_TOKEN_LEN}"
  --fsdp-devices "${FSDP_DEVICES}"
)

if [[ "${OVERWRITE:-0}" == "1" ]]; then
  args+=(--overwrite)
fi
if [[ "${RESUME:-0}" == "1" ]]; then
  args+=(--resume)
fi
if [[ "${FORCE_NORM_STATS:-0}" == "1" ]]; then
  args+=(--force-norm-stats)
fi
if [[ -n "${MAX_NORM_FRAMES:-}" ]]; then
  args+=(--max-norm-frames "${MAX_NORM_FRAMES}")
fi
if [[ "${USE_RELATIVE_ACTIONS:-1}" == "0" ]]; then
  args+=(--absolute-actions)
fi
if [[ "${WANDB_ENABLE:-1}" == "0" ]]; then
  args+=(--no-wandb)
fi
if [[ "${PREP_ONLY:-0}" == "1" ]]; then
  args+=(--prep-only)
fi

echo "Starting openpi/JAX pi0.5 LoRA + action expert training"
echo "  env: ${VIRTUAL_ENV:-unknown}"
echo "  dataset: ${DATASET_ROOT}"
echo "  base params: ${BASE_PARAMS}"
echo "  run: ${RUN_NAME}"
echo "  batch=${BATCH_SIZE} steps=${STEPS} lr=${LR}"

python "${ROOT}/piper_learning/47_train_openpi_jax_pi05_piper_vlm_lora_expert.py" "${args[@]}" "$@"
