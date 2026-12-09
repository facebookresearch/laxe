#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Train the LAXE codec (latent action encoder + Cosmos3-Nano decoder) with recipes/laxe_codec.toml
# (200,000 iterations; the paper's configuration uses 128 GPUs for a global batch of 2,048 clips).
# Defaults to a single node using all visible GPUs; for multi-node training, run the same command
# on every node with NNODES and MASTER_ADDR set. The default 7-stream mixture requires at least 7
# GPUs (use LAXE_SKIP_DATASETS on smaller hosts).
#
#   BASE_CHECKPOINT_PATH=... WAN_VAE_PATH=... QWEN_VL_PATH=... LAXE_ACTION_STATS_DIR=$OUT/stats \
#   IMAGINAIRE_OUTPUT_ROOT=$OUT/codec bash scripts/train_codec.sh
#
# Required environment:
#   BASE_CHECKPOINT_PATH    Cosmos3-Nano in DCP format, including its vision tower (README, "Models");
#                           optional when RESUME_FROM is set
#   WAN_VAE_PATH            Wan2.2 VAE weights (Wan2.2_VAE.pth)
#   QWEN_VL_PATH            Qwen/Qwen3-VL-8B-Instruct (local snapshot or hub id)
#   LAXE_ACTION_STATS_DIR   the fitted normaliser statistics (scripts/fit_action_stats.sh)
#   the dataset roots of the mixture (DROID_ROOT, ROBOCASA_ROOT, ...; the script names the missing
#                           ones), EGODEX_GHOST_MASK_DIR and ROBOTWIN_ARX5_URDF (README, "Datasets")
#   IMAGINAIRE_OUTPUT_ROOT  output root; checkpoints are written to
#                           $IMAGINAIRE_OUTPUT_ROOT/laxe/codec/laxe_codec/checkpoints/iter_<N>
#   MASTER_ADDR             rendezvous host, required when NNODES > 1
#
# Optional environment:
#   LAXE_SKIP_DATASETS      colon-separated datasets or buckets to leave out; the remaining weights are
#                           renormalised
#   NNODES (1), NPROC_PER_NODE (all visible GPUs), MASTER_PORT (29500), RDZV_ID (laxe_codec),
#                           SHARD_DEGREE (optional FSDP shard degree; must divide NPROC_PER_NODE;
#                           default: largest divisor of NPROC_PER_NODE up to 4 when WORLD != 128,
#                           and the global batch changes from 2,048 clips)
#   RESUME_FROM             a checkpoint iteration directory to continue from with its optimizer
#                           state (overrides BASE_CHECKPOINT_PATH; re-running the command without it
#                           resumes from the run's own latest checkpoint)
#   LAXE_INDEX_CACHE        1 (default) caches the dataset row indexes on disk, 0 turns it off
#   LAXE_INDEX_CACHE_DIR    cache directory (default ~/.cache/laxe_index_cache)
#   PYTHON (python)
#
# Paths may be relative to the directory the script is run from. Extra arguments are appended as Hydra
# overrides; training runs in cosmos_framework/, so give paths in them as absolute paths.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source-path=SCRIPTDIR source=common.sh
source "${ROOT}/scripts/common.sh"
laxe_abspath BASE_CHECKPOINT_PATH WAN_VAE_PATH LAXE_ACTION_STATS_DIR IMAGINAIRE_OUTPUT_ROOT RESUME_FROM
laxe_abspath_local QWEN_VL_PATH
laxe_abspath_datasets
if [ -n "${RESUME_FROM:-}" ]; then
  export BASE_CHECKPOINT_PATH="${RESUME_FROM}"
else
  : "${BASE_CHECKPOINT_PATH:?set BASE_CHECKPOINT_PATH (Cosmos3-Nano DCP with vision tower), or set RESUME_FROM}"
fi
: "${WAN_VAE_PATH:?set WAN_VAE_PATH}"
: "${QWEN_VL_PATH:?set QWEN_VL_PATH}"
: "${LAXE_ACTION_STATS_DIR:?set LAXE_ACTION_STATS_DIR (scripts/fit_action_stats.sh)}"
: "${IMAGINAIRE_OUTPUT_ROOT:?set IMAGINAIRE_OUTPUT_ROOT}"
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
if [ "${NPROC_PER_NODE}" -lt 1 ]; then
  echo "train_codec: no GPU found; set NPROC_PER_NODE" >&2
  exit 1
fi

export PYTHONPATH="${ROOT}/cosmos_framework${PYTHONPATH:+:${PYTHONPATH}}"
export LAXE_ACTION_STATS_DIR
PY="${PYTHON:-python}"
WORLD=$(( NNODES * NPROC_PER_NODE ))

"${PY}" - "${WORLD}" <<'PY'
import os, sys
from cosmos_framework.configs.base.experiment.action.posttrain_config.laxe_codec import (
    required_roots,
    selected_members,
)

members = selected_members()
world = int(sys.argv[1])
if world < len(members):
    sys.exit(
        f"train_codec: {world} GPU(s) is fewer than the {len(members)} dataset stream(s) "
        f"in the mixture ({', '.join(members)}). Use at least {len(members)} GPUs, or "
        "leave datasets out with LAXE_SKIP_DATASETS (for example, keep only droid on 1 GPU)."
    )
missing = {k: v for k, v in required_roots(members).items() if not os.environ.get(v)}
if missing:
    sys.exit("train_codec: set " + ", ".join(f"{v} ({k})" for k, v in missing.items()))
PY

OVERRIDES=(
  model.config.compile.enabled=true
  trainer.callbacks.wandb.enabled=false
  trainer.callbacks.norm_monitor.every_n=5000
  trainer.logging_iter=10
  trainer.callbacks.tensorboard.every_n=10
  trainer.callbacks.tensorboard.grad_norm_every_n=10
  trainer.callbacks.iter_speed.every_n=10
  trainer.callbacks.device_monitor.every_n=50
)
if [ -n "${SHARD_DEGREE:-}" ]; then
  if ! [[ "${SHARD_DEGREE}" =~ ^[1-9][0-9]*$ ]] || [ $(( NPROC_PER_NODE % SHARD_DEGREE )) -ne 0 ]; then
    echo "train_codec: SHARD_DEGREE=${SHARD_DEGREE} must be a positive divisor of NPROC_PER_NODE=${NPROC_PER_NODE}" >&2
    exit 1
  fi
  SHARD="${SHARD_DEGREE}"
  OVERRIDES+=("model.config.parallelism.data_parallel_shard_degree=${SHARD}"
              "model.config.parallelism.data_parallel_replicate_degree=$(( WORLD / SHARD ))")
elif [ "${WORLD}" -ne 128 ] || [ $(( NPROC_PER_NODE % 4 )) -ne 0 ]; then
  # Pick the largest FSDP shard degree up to 4 that divides NPROC_PER_NODE (intra-node sharding).
  SHARD=1
  for d in 4 3 2 1; do
    if [ $(( NPROC_PER_NODE % d )) -eq 0 ]; then
      SHARD="${d}"
      break
    fi
  done
  OVERRIDES+=("model.config.parallelism.data_parallel_shard_degree=${SHARD}"
              "model.config.parallelism.data_parallel_replicate_degree=$(( WORLD / SHARD ))")
fi
if [ "${WORLD}" -ne 128 ]; then
  echo "train_codec: WARNING ${WORLD} ranks instead of 128; the global batch changes from 2,048 clips" >&2
fi
if [ -n "${RESUME_FROM:-}" ]; then
  OVERRIDES+=(checkpoint.load_training_state=true "checkpoint.keys_to_skip_loading=[]"
              checkpoint.load_ema_to_reg=false "checkpoint.keys_not_to_resume=[]")
fi

if [ "${NNODES}" -gt 1 ]; then
  : "${MASTER_ADDR:?set MASTER_ADDR for a multi-node run}"
  RDZV=(--rdzv-backend=c10d --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT:-29500}" --rdzv-id="${RDZV_ID:-laxe_codec}")
else
  RDZV=(--standalone)
fi

cd "${ROOT}/cosmos_framework"
exec torchrun --nnodes="${NNODES}" --nproc-per-node="${NPROC_PER_NODE}" "${RDZV[@]}" \
  -m cosmos_framework.scripts.train --sft-toml="${ROOT}/recipes/laxe_codec.toml" -- \
  "${OVERRIDES[@]}" "$@"
