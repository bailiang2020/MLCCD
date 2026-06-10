#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
TRAIN_ENTRY="${REPO_ROOT}/src/ours/sft.py"

DATASET_NAME="${DATASET_NAME:-pheme}"
GPU_ID="${GPU_ID:-1,2,3,4}"
MASTER_PORT="${MASTER_PORT:-6001}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"

OUR_MODEL_VERSION="${OUR_MODEL_VERSION:-v4_1_wo_accr}"
MODEL_PATH="${MODEL_PATH:-${REPO_ROOT}/models/Qwen/Qwen3-VL-8B-Instruct}"
TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-${REPO_ROOT}/data/processed/pheme/raw/train.pkl}"
VAL_DATA_PATH="${VAL_DATA_PATH:-${REPO_ROOT}/data/processed/pheme/raw/val.pkl}"
TRAIN_IMAGE_PATH="${TRAIN_IMAGE_PATH:-${REPO_ROOT}/data/raw/pheme/pheme_image/pheme_images_jpg}"
VAL_IMAGE_PATH="${VAL_IMAGE_PATH:-${TRAIN_IMAGE_PATH}}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/results/ours/Qwen/Qwen3-VL-8B-Instruct/${DATASET_NAME}}/${OUR_MODEL_VERSION}"
DS_CONFIG_PATH="${DS_CONFIG_PATH:-${REPO_ROOT}/src/ours/deepspeed/ds_config_zero2_bf16.json}"

SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-24}"
DATA_PARALLEL_SIZE="${NPROC_PER_NODE}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
CLIP_GRAD="${CLIP_GRAD:-1.0}"
LOG_INTERVAL="${LOG_INTERVAL:-10}"
NUM_WORKERS="${NUM_WORKERS:-1}"
PIN_MEMORY="${PIN_MEMORY:-true}"
PERSISTENT_WORKERS="${PERSISTENT_WORKERS:-false}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-false}"
IMAGE_SIZE="${IMAGE_SIZE:-224}"
LR="${LR:-5e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
MIXUP="${MIXUP:-false}"
LORA="${LORA:-true}"
LORA_R="${LORA_R:-256}"
LORA_ALPHA="${LORA_ALPHA:-512}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}"
LORA_PATH="${LORA_PATH:-results/baseline/Qwen/Qwen3-VL-8B-Instruct/pheme/model_best}"
OUR_MODEL_PATH="${OUR_MODEL_PATH:-src/ours/models/ours/model_"${OUR_MODEL_VERSION}".py}"
TEST_ONLY="${TEST_ONLY:-false}"

TEST_ONLY_ARG=""
if [[ "${TEST_ONLY}" == "true" ]]; then
  TEST_ONLY_ARG="--test_only 1"
fi

LORA_PATH_ARG=""
if [[ -n "${LORA_PATH}" ]]; then
  LORA_PATH_ARG="--lora_path ${LORA_PATH}"
fi

cd "${REPO_ROOT}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" \
PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
python3 -m torch.distributed.run \
  --nproc_per_node "${NPROC_PER_NODE}" \
  --nnodes "${NNODES}" \
  --node_rank "${NODE_RANK}" \
  --master_port "${MASTER_PORT}" \
  "${TRAIN_ENTRY}" \
  --model_path "${MODEL_PATH}" \
  --dataset_name "${DATASET_NAME}" \
  --train_data_path "${TRAIN_DATA_PATH}" \
  --train_image_path "${TRAIN_IMAGE_PATH}" \
  --val_data_path "${VAL_DATA_PATH}" \
  --val_image_path "${VAL_IMAGE_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --ds_config_path "${DS_CONFIG_PATH}" \
  --seed "${SEED}" \
  --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --data_parallel_size "${DATA_PARALLEL_SIZE}" \
  --log_interval "${LOG_INTERVAL}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --clip_grad "${CLIP_GRAD}" \
  --num_workers "${NUM_WORKERS}" \
  --pin_memory "${PIN_MEMORY}" \
  --persistent_workers "${PERSISTENT_WORKERS}" \
  --gradient_checkpointing "${GRADIENT_CHECKPOINTING}" \
  --image_size "${IMAGE_SIZE}" \
  --lr "${LR}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --warmup_ratio "${WARMUP_RATIO}" \
  --mixup "${MIXUP}" \
  --lora "${LORA}" \
  --lora_r "${LORA_R}" \
  --lora_alpha "${LORA_ALPHA}" \
  --lora_dropout "${LORA_DROPOUT}" \
  --lora_target_modules "${LORA_TARGET_MODULES}" \
  ${TEST_ONLY_ARG} \
  ${LORA_PATH_ARG} \
  --our_model_path "${OUR_MODEL_PATH}"

# bash scripts/Ours/pheme/train_w8B.sh
