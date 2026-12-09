#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Train the latent policy on DROID with the `laxe_policy_droid` config: Xiaomi-Robotics-1 5B
# initialisation, one latent token, the previous latent as input, 20 samples per GPU, 40,000 steps,
# a checkpoint every 2,500 steps (the paper's configuration uses 64 GPUs for a global batch of 1,280).
# Defaults to a single node using all visible GPUs; for multi-node training, run the same command on
# every node with NNODES and MASTER_ADDR set.
#
#   XR1_CKPT_DIR=... PROCESSOR_DIR=... QWEN_VL_PATH=... LATENTS_DIR=$OUT/latents DROID_ROOT=... \
#   LAXE_ACTION_STATS_DIR=$OUT/stats OUTPUT_DIR=$OUT/policy bash scripts/train_policy.sh
#
# Required environment:
#   XR1_CKPT_DIR    directory holding `model_states.pt` from XiaomiRobotics/Xiaomi-Robotics-1-5B
#                   (used as is, no conversion)
#   PROCESSOR_DIR   XR-1 processor files from XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365
#                   (processor_config.json, preprocessor_config.json, video_preprocessor_config.json,
#                   processing_mibot.py, tokenizer and chat-template files; weights are not read)
#   QWEN_VL_PATH    Qwen/Qwen3-VL-8B-Instruct (local snapshot or hub id); the DROID window recipe
#                   builds the encoder's text tokenizer from it
#   LATENTS_DIR     the DROID latents written by scripts/extract_latents.sh, with latent_index.npz
#   DROID_ROOT      DROID in LeRobot format (nvidia/Cosmos3-DROID); only `success/` is read
#   LAXE_ACTION_STATS_DIR  the normaliser statistics the codec was trained with
#   OUTPUT_DIR      run directory; config.yaml and the checkpoints (epoch=*-step=*.ckpt, last.ckpt)
#                   are written to $OUTPUT_DIR/project_laxe_policy/laxe_policy_droid/
#   MASTER_ADDR     rendezvous host, required when NNODES > 1
#
# Optional environment:
#   XR1_VLM_CONFIG  Qwen/Qwen3-VL-4B-Instruct's config.json: a directory holding it, or the hub id
#                   (default Qwen/Qwen3-VL-4B-Instruct)
#   XR1_ATTN        attention implementation of the backbone (default: flash_attention_2; packed
#                   training requires flash-attn)
#   NNODES (1), NPROC_PER_NODE (all visible GPUs), MASTER_PORT (29500), RDZV_ID (laxe_policy)
#   WANDB_MODE (offline), PYTHON (python3)
#
# Paths may be relative to the directory the script is run from. Extra arguments are appended as Hydra
# overrides of latent_policy/laxe_policy/configs/laxe_policy_droid.yaml; training runs in xr1/xr1/, so
# give paths in them as absolute paths. Re-running the command resumes from the run directory's
# last.ckpt.
#
# To build latent_index.npz when scripts/extract_latents.sh did not (single process):
#   LATENTS_DIR=... bash scripts/train_policy.sh --build-latent-index

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source-path=SCRIPTDIR source=common.sh
source "${ROOT}/scripts/common.sh"
laxe_abspath XR1_CKPT_DIR PROCESSOR_DIR LATENTS_DIR LAXE_ACTION_STATS_DIR OUTPUT_DIR WANDB_DIR
laxe_abspath_local QWEN_VL_PATH XR1_VLM_CONFIG
laxe_abspath_datasets
export XR1_DIR="${ROOT}/xr1/xr1"
export PYTHONPATH="${ROOT}/cosmos_framework:${XR1_DIR}:${ROOT}/latent_policy:${ROOT}/robolab_eval${PYTHONPATH:+:${PYTHONPATH}}"
PY="${PYTHON:-python3}"

die() { echo "train_policy: $*" >&2; exit 1; }

if [ "${1:-}" = "--build-latent-index" ]; then
  : "${LATENTS_DIR:?set LATENTS_DIR}"
  exec "${PY}" -u -m laxe_policy.latent_index "${LATENTS_DIR}"
fi

: "${XR1_CKPT_DIR:?set XR1_CKPT_DIR (directory with model_states.pt)}"
: "${PROCESSOR_DIR:?set PROCESSOR_DIR (XR-1 processor files)}"
: "${QWEN_VL_PATH:?set QWEN_VL_PATH (Qwen/Qwen3-VL-8B-Instruct)}"
: "${LATENTS_DIR:?set LATENTS_DIR (DROID latents from scripts/extract_latents.sh)}"
: "${DROID_ROOT:?set DROID_ROOT (DROID LeRobot root)}"
: "${LAXE_ACTION_STATS_DIR:?set LAXE_ACTION_STATS_DIR}"
: "${OUTPUT_DIR:?set OUTPUT_DIR}"
export QWEN_VL_PATH DROID_ROOT LAXE_ACTION_STATS_DIR

NNODES="${NNODES:-1}"
if [ -z "${NPROC_PER_NODE:-}" ]; then
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=, read -r -a visible <<< "${CUDA_VISIBLE_DEVICES}"
    NPROC_PER_NODE="${#visible[@]}"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    NPROC_PER_NODE="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
  else
    NPROC_PER_NODE=0
  fi
fi
[ "${NPROC_PER_NODE}" -ge 1 ] || die "no GPU found; set NPROC_PER_NODE"

PRETRAINED="${XR1_CKPT_DIR%/}/model_states.pt"
[ -s "${PRETRAINED}" ] || die "no model_states.pt in ${XR1_CKPT_DIR}"
[ -f "${XR1_CKPT_DIR%/}/config.json" ] \
  && die "${XR1_CKPT_DIR} holds a config.json; the recipe starts from the raw Xiaomi-Robotics-1-5B state dict"
[ -f "${PROCESSOR_DIR%/}/preprocessor_config.json" ] || die "no preprocessor_config.json in ${PROCESSOR_DIR}"
[ -s "${LATENTS_DIR%/}/latent_index.npz" ] \
  || die "no latent_index.npz in ${LATENTS_DIR}; run: LATENTS_DIR=${LATENTS_DIR} bash $0 --build-latent-index"
[ -d "${DROID_ROOT%/}/success" ] || die "${DROID_ROOT} has no success/ subdirectory"
[ -f "${XR1_DIR}/tools/train.py" ] || die "XR-1 trainer not found at ${XR1_DIR}/tools/train.py"
mkdir -p "${OUTPUT_DIR}"

WORLD=$(( NNODES * NPROC_PER_NODE ))
if [ "${WORLD}" -ne 64 ]; then
  echo "train_policy: WARNING ${WORLD} GPUs instead of 64; the global batch changes from 1,280" >&2
fi

if [ -z "${XR1_ATTN:-}" ]; then
  if "${PY}" -c 'import flash_attn' >/dev/null 2>&1; then
    XR1_ATTN=flash_attention_2
  else
    die "flash_attn is not importable; packed policy training requires flash-attn (install it with scripts/setup_env.sh, or set XR1_ATTN explicitly to override)"
  fi
fi
export XR1_ATTN
XR1_VLM_CONFIG="${XR1_VLM_CONFIG:-Qwen/Qwen3-VL-4B-Instruct}"
if [ -d "${XR1_VLM_CONFIG}" ]; then
  XR1_VLM_CONFIG="${XR1_VLM_CONFIG%/}"
  [ -f "${XR1_VLM_CONFIG}/config.json" ] || die "no config.json in ${XR1_VLM_CONFIG}"
fi
export XR1_VLM_CONFIG
# XR-1 reads the number of nodes from MLP_WORKER_NUM.
export MLP_WORKER_NUM="${NNODES}"

export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-${OUTPUT_DIR}/wandb}"
mkdir -p "${WANDB_DIR}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

OVERRIDES=(
  "data.params.latents_dir=${LATENTS_DIR%/}"
  "data.params.processor_dir=${PROCESSOR_DIR%/}"
  "model.params.pretrained=${PRETRAINED}"
  "trainer.default_root_dir=${OUTPUT_DIR%/}"
  "trainer.devices=${NPROC_PER_NODE}"
)

# Resume from the newest checkpoint of this run, as a restarted job does.
LAST="${OUTPUT_DIR%/}/project_laxe_policy/laxe_policy_droid/last.ckpt"
if [ -f "${LAST}" ]; then
  OVERRIDES+=("trainer.ckpt_path=${LAST}")
  echo "train_policy: resuming from ${LAST}"
fi

if [ "${NNODES}" -gt 1 ] || [ -n "${MASTER_ADDR:-}" ]; then
  : "${MASTER_ADDR:?set MASTER_ADDR (address of the rendezvous host) for a multi-node run}"
  RDZV=(--rdzv-backend=c10d --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT:-29500}"
        --rdzv-id="${RDZV_ID:-laxe_policy}")
else
  RDZV=(--standalone)
fi

exec torchrun --nnodes="${NNODES}" --nproc-per-node="${NPROC_PER_NODE}" "${RDZV[@]}" \
  -m laxe_policy.train "${OVERRIDES[@]}" "$@"
