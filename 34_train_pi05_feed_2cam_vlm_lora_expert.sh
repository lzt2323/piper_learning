#!/usr/bin/env bash
set -euo pipefail

cd /data/test
source .venv/bin/activate

export PYTHONPATH=/data/test/lerobot/src:${PYTHONPATH:-}
export HF_HOME=/data/test/.hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_DATASETS_CACHE=/data/test/.hf_cache/datasets
export PI0_TOKENIZER_NAME=/data/test/paligemma-3b-pt-224
export TOKENIZERS_PARALLELISM=false

export WANDB_DIR=/data/test/outputs/wandb
export WANDB_CONFIG_DIR=/data/test/outputs/wandb/config
export WANDB_CACHE_DIR=/data/test/outputs/wandb/cache
export WANDB_DATA_DIR=/data/test/outputs/wandb/data
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DISABLE_SERVICE=true
export TMPDIR=/data/test/outputs/wandb/tmp

BASE_POLICY=${BASE_POLICY:-/data/test/pi05_base}
INIT_POLICY=${INIT_POLICY:-/data/test/pi05_feed_2cam_lora_init}
DATASET_ROOT=${DATASET_ROOT:-/data/test/dataset/feed_old_people_task_segments_csv1}
DATASET_REPO_ID=${DATASET_REPO_ID:-lzt/feed-demo}

# Pi0.5 is substantially heavier than pi0. Default to a memory-safe batch.
# Increase BATCH_SIZE after confirming VRAM headroom.
BATCH_SIZE=${BATCH_SIZE:-16}
STEPS=${STEPS:-20000}
SAVE_FREQ=${SAVE_FREQ:-1000}
LOG_FREQ=${LOG_FREQ:-20}
NUM_WORKERS=${NUM_WORKERS:-4}
PREFETCH_FACTOR=${PREFETCH_FACTOR:-2}
LR=${LR:-7e-6}
DECAY_LR=${DECAY_LR:-1e-7}
WARMUP_STEPS=${WARMUP_STEPS:-1000}
DECAY_STEPS=${DECAY_STEPS:-20000}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
GRAD_CLIP_NORM=${GRAD_CLIP_NORM:-1.0}
ENABLE_SUBTASK=${ENABLE_SUBTASK:-false}
SUBTASK_LOSS_WEIGHT=${SUBTASK_LOSS_WEIGHT:-1.0}
SUBTASK_TOKENIZER_MAX_LENGTH=${SUBTASK_TOKENIZER_MAX_LENGTH:-128}
SUBTASK_MAX_NEW_TOKENS=${SUBTASK_MAX_NEW_TOKENS:-32}
USE_PREDICTED_SUBTASK_FOR_ACTION=${USE_PREDICTED_SUBTASK_FOR_ACTION:-true}

LORA_R=${LORA_R:-16}
LORA_ALPHA=${LORA_ALPHA:-32}

TASK_NAME=${TASK_NAME:-"Feed this elderly person"}
RUN_NAME=${RUN_NAME:-pi05_feed_2cam_vlm_lora_expert_rel_${STEPS}_bs${BATCH_SIZE}_lr${LR}_r${LORA_R}_1}
OUTPUT_DIR=${OUTPUT_DIR:-/data/test/outputs/train/${RUN_NAME}}

export BASE_POLICY INIT_POLICY DATASET_ROOT DATASET_REPO_ID
export LR DECAY_LR WARMUP_STEPS DECAY_STEPS WEIGHT_DECAY GRAD_CLIP_NORM
export ENABLE_SUBTASK SUBTASK_LOSS_WEIGHT SUBTASK_TOKENIZER_MAX_LENGTH SUBTASK_MAX_NEW_TOKENS
export USE_PREDICTED_SUBTASK_FOR_ACTION

mkdir -p \
  /data/test/outputs/train \
  /data/test/outputs/wandb/config \
  /data/test/outputs/wandb/cache \
  /data/test/outputs/wandb/data \
  "${TMPDIR}" \
  /data/test/.hf_cache/datasets \
  "${INIT_POLICY}"

python - <<'PY'
import json
import os
from pathlib import Path

base = Path(os.environ["BASE_POLICY"])
init = Path(os.environ["INIT_POLICY"])
dataset_root = Path(os.environ["DATASET_ROOT"])

required = [
    base / "model.safetensors",
    base / "config.json",
    Path(os.environ["PI0_TOKENIZER_NAME"]) / "tokenizer.json",
    dataset_root / "meta" / "info.json",
    dataset_root / "meta" / "stats.json",
]
missing = [str(path) for path in required if not path.exists()]
if missing:
    raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

info = json.loads((dataset_root / "meta" / "info.json").read_text())
features = info["features"]
for key in ("observation.images.camera1", "observation.images.camera2", "observation.state", "action"):
    if key not in features:
        raise KeyError(f"Dataset is missing required feature: {key}")
if tuple(features["observation.images.camera1"]["shape"]) != (224, 224, 3):
    raise ValueError("camera1 must be 224x224x3 for this pi0.5 script")
if tuple(features["observation.images.camera2"]["shape"]) != (224, 224, 3):
    raise ValueError("camera2 must be 224x224x3 for this pi0.5 script")
if tuple(features["observation.state"]["shape"]) != (7,):
    raise ValueError("observation.state must be 7D")
if tuple(features["action"]["shape"]) != (7,):
    raise ValueError("action must be 7D")

for name in ("model.safetensors", "configuration.json", "README.md", "policy_preprocessor.json", "policy_postprocessor.json"):
    src = base / name
    dst = init / name
    if src.exists():
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        dst.symlink_to(src)

cfg = json.loads((base / "config.json").read_text())
cfg.update(
    {
        "type": "pi05",
        "n_obs_steps": 1,
        "input_features": {
            "observation.images.camera1": {"type": "VISUAL", "shape": [3, 224, 224]},
            "observation.images.camera2": {"type": "VISUAL", "shape": [3, 224, 224]},
            "observation.state": {"type": "STATE", "shape": [7]},
        },
        "output_features": {
            "action": {"type": "ACTION", "shape": [7]},
        },
        "device": "cuda",
        "use_amp": True,
        "push_to_hub": False,
        "dtype": "bfloat16",
        "image_resolution": [224, 224],
        "max_state_dim": 32,
        "max_action_dim": 32,
        "chunk_size": 50,
        "n_action_steps": 50,
        "use_relative_actions": True,
        "relative_exclude_joints": ["gripper"],
        "action_feature_names": features["action"].get("names"),
        "freeze_vision_encoder": True,
        "train_expert_only": False,
        "gradient_checkpointing": True,
        "compile_model": False,
        "optimizer_lr": float(os.environ["LR"]),
        "optimizer_betas": [0.9, 0.95],
        "optimizer_eps": 1e-8,
        "optimizer_weight_decay": float(os.environ["WEIGHT_DECAY"]),
        "optimizer_grad_clip_norm": float(os.environ["GRAD_CLIP_NORM"]),
        "scheduler_warmup_steps": int(os.environ["WARMUP_STEPS"]),
        "scheduler_decay_steps": int(os.environ["DECAY_STEPS"]),
        "scheduler_decay_lr": float(os.environ["DECAY_LR"]),
        "tokenizer_max_length": 200,
        "enable_subtask_prediction": os.environ["ENABLE_SUBTASK"].lower() == "true",
        "subtask_loss_weight": float(os.environ["SUBTASK_LOSS_WEIGHT"]),
        "subtask_tokenizer_max_length": int(os.environ["SUBTASK_TOKENIZER_MAX_LENGTH"]),
        "subtask_max_new_tokens": int(os.environ["SUBTASK_MAX_NEW_TOKENS"]),
        "use_predicted_subtask_for_action": os.environ["USE_PREDICTED_SUBTASK_FOR_ACTION"].lower() == "true",
    }
)
(init / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
print(f"Prepared pi0.5 2-camera init policy: {init}")
print(f"Dataset episodes={info.get('total_episodes')} frames={info.get('total_frames')} fps={info.get('fps')}")
PY

# VLM LoRA: language attention/MLP + multimodal projector. Vision tower is frozen.
# Action expert and action diffusion projection/time layers are trained fully via PEFT modules_to_save.
PEFT_TARGET_MODULES=${PEFT_TARGET_MODULES:-"model\\.paligemma_with_expert\\.paligemma\\.model\\.(language_model\\.layers\\.[0-9]+\\.(self_attn\\.(q_proj|k_proj|v_proj|o_proj)|mlp\\.(gate_proj|up_proj|down_proj))|multi_modal_projector\\.linear)$"}
FULL_TRAINING_MODULES=${FULL_TRAINING_MODULES:-"[model.paligemma_with_expert.gemma_expert,model.action_in_proj,model.action_out_proj,model.time_mlp_in,model.time_mlp_out]"}

echo "Starting pi0.5 training"
echo "  dataset: ${DATASET_ROOT}"
echo "  init policy: ${INIT_POLICY}"
echo "  output: ${OUTPUT_DIR}"
echo "  batch=${BATCH_SIZE} steps=${STEPS} lr=${LR} lora_r=${LORA_R}"

if [[ "${PREP_ONLY:-0}" == "1" ]]; then
  echo "PREP_ONLY=1 set; init policy was prepared but training was not started."
  exit 0
fi

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  echo "CUDA GPU is not visible. Run this script in an environment with NVIDIA GPU access." >&2
  exit 1
fi

lerobot-train \
  --policy.path="${INIT_POLICY}" \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --output_dir="${OUTPUT_DIR}" \
  --job_name="${RUN_NAME}" \
  --batch_size="${BATCH_SIZE}" \
  --steps="${STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --eval_freq=0 \
  --log_freq="${LOG_FREQ}" \
  --num_workers="${NUM_WORKERS}" \
  --prefetch_factor="${PREFETCH_FACTOR}" \
  --policy.device=cuda \
  --policy.use_amp=true \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.compile_model=false \
  --policy.freeze_vision_encoder=true \
  --policy.train_expert_only=false \
  --policy.use_relative_actions=true \
  --policy.optimizer_lr="${LR}" \
  --policy.optimizer_weight_decay="${WEIGHT_DECAY}" \
  --policy.optimizer_grad_clip_norm="${GRAD_CLIP_NORM}" \
  --policy.scheduler_warmup_steps="${WARMUP_STEPS}" \
  --policy.scheduler_decay_steps="${DECAY_STEPS}" \
  --policy.scheduler_decay_lr="${DECAY_LR}" \
  --policy.enable_subtask_prediction="${ENABLE_SUBTASK}" \
  --policy.subtask_loss_weight="${SUBTASK_LOSS_WEIGHT}" \
  --policy.subtask_tokenizer_max_length="${SUBTASK_TOKENIZER_MAX_LENGTH}" \
  --policy.subtask_max_new_tokens="${SUBTASK_MAX_NEW_TOKENS}" \
  --policy.use_predicted_subtask_for_action="${USE_PREDICTED_SUBTASK_FOR_ACTION}" \
  --peft.method_type=LORA \
  --peft.r="${LORA_R}" \
  --peft.lora_alpha="${LORA_ALPHA}" \
  --peft.target_modules="${PEFT_TARGET_MODULES}" \
  --peft.full_training_modules="${FULL_TRAINING_MODULES}" \
  --policy.push_to_hub=false \
  --wandb.enable=true \
  --wandb.project=piper-pi05 \
  --wandb.mode="${WANDB_MODE}" \
  --wandb.disable_artifact=true \
  "$@"
