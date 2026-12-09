#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Encode every DROID training window with the codec's encoder (EMA weights), giving the latents the
# policy learns to predict, then build their index (LATENTS_DIR/latent_index.npz).
#
#   CODEC_CKPT=$OUT/codec/laxe/codec/laxe_codec/checkpoints/iter_000200000 LATENTS_DIR=$OUT/latents \
#   DROID_ROOT=... LAXE_ACTION_STATS_DIR=$OUT/stats WAN_VAE_PATH=... QWEN_VL_PATH=... \
#   bash scripts/extract_latents.sh
#
# Required environment:
#   CODEC_CKPT             codec checkpoint iteration directory (contains model/)
#   LATENTS_DIR            output directory of the extracted latents
#   DROID_ROOT             DROID in LeRobot format (nvidia/Cosmos3-DROID)
#   LAXE_ACTION_STATS_DIR  the normaliser statistics the codec was trained with
#   WAN_VAE_PATH           Wan2.2 VAE weights (Wan2.2_VAE.pth)
#   QWEN_VL_PATH           Qwen/Qwen3-VL-8B-Instruct (local snapshot or hub id)
#
# Optional environment:
#   CODEC_CONFIG       the codec run's config.yaml (its sha256 is recorded in the shard manifests)
#   NUM_SHARDS (92; must match data.params.num_shards in laxe_policy_droid.yaml),
#   STRIDE (4, spacing of window starts), FLUSH_EVERY (4000 windows per part file)
#   NPROC              processes per node, one per GPU (default: the GPUs in CUDA_VISIBLE_DEVICES,
#                      else the GPUs nvidia-smi lists)
#   NNODES (1), NODE_RANK (0), MASTER_ADDR (127.0.0.1), MASTER_PORT (29400)
#   OMP_NUM_THREADS    CPU threads per process, which decode and resize the video frames (default:
#                      the CPUs available to the script divided by NPROC, at most 16)
#   BUILD_INDEX        1 (default): node 0 builds latent_index.npz once every shard is written
#   PYTHON (python)
#
# One process per GPU: the shards are processed in rounds of NNODES x NPROC processes. On several
# nodes, run this script on every node with NNODES, NODE_RANK, MASTER_ADDR and MASTER_PORT set.
# Interrupted shards resume from their written parts. Paths may be relative to the directory the
# script is run from. Extra arguments are passed to `python -m laxe_policy.extract_latents`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source-path=SCRIPTDIR source=common.sh
source "${ROOT}/scripts/common.sh"
laxe_abspath CODEC_CKPT LATENTS_DIR LAXE_ACTION_STATS_DIR WAN_VAE_PATH CODEC_CONFIG
laxe_abspath_local QWEN_VL_PATH
laxe_abspath_datasets
: "${CODEC_CKPT:?set CODEC_CKPT to the codec iteration directory (contains model/)}"
: "${LATENTS_DIR:?set LATENTS_DIR to the output directory}"
: "${DROID_ROOT:?set DROID_ROOT to the DROID LeRobot root}"
: "${LAXE_ACTION_STATS_DIR:?set LAXE_ACTION_STATS_DIR to the statistics the codec was trained with}"
: "${WAN_VAE_PATH:?set WAN_VAE_PATH to the Wan2.2 VAE weights}"
: "${QWEN_VL_PATH:?set QWEN_VL_PATH (Qwen/Qwen3-VL-8B-Instruct)}"
export LAXE_ACTION_STATS_DIR
CODEC_CONFIG="${CODEC_CONFIG:-}"
NUM_SHARDS="${NUM_SHARDS:-92}"
STRIDE="${STRIDE:-4}"
FLUSH_EVERY="${FLUSH_EVERY:-4000}"
if [ -z "${NPROC:-}" ]; then
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=, read -r -a visible <<< "${CUDA_VISIBLE_DEVICES}"
    NPROC="${#visible[@]}"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    NPROC="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
  else
    NPROC=0
  fi
fi
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29400}"
BUILD_INDEX="${BUILD_INDEX:-1}"
PYTHON="${PYTHON:-python}"

if [ "${NPROC}" -lt 1 ]; then
  echo "no GPU found; set NPROC" >&2
  exit 1
fi

export PYTHONPATH="${ROOT}/cosmos_framework:${ROOT}/xr1/xr1:${ROOT}/latent_policy:${ROOT}/robolab_eval${PYTHONPATH:+:${PYTHONPATH}}"
# Each process decodes and resizes its windows' frames on the CPU, so it gets an equal share of the
# CPUs (one thread per process leaves extraction CPU-bound).
CPUS="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)"
# Cap OpenMP threads per process at 16 to avoid oversubscription during frame resize.
THREADS=$(( CPUS / NPROC > 1 ? CPUS / NPROC : 1 ))
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(( THREADS < 16 ? THREADS : 16 ))}"

EXTRA_ARGS=(--vae-path "${WAN_VAE_PATH}")
[ -n "${CODEC_CONFIG}" ] && EXTRA_ARGS+=(--checkpoint-config "${CODEC_CONFIG}")

WORLD=$((NNODES * NPROC))
for ((offset = 0; offset < NUM_SHARDS; offset += WORLD)); do
  echo "[extract_latents] shards ${offset}..$((offset + WORLD - 1)) of ${NUM_SHARDS}"
  torchrun \
    --nnodes="${NNODES}" --node-rank="${NODE_RANK}" --nproc-per-node="${NPROC}" \
    --master-addr="${MASTER_ADDR}" --master-port="${MASTER_PORT}" \
    -m laxe_policy.extract_latents \
    --checkpoint "${CODEC_CKPT}" \
    --dataset-root "${DROID_ROOT}" \
    --out "${LATENTS_DIR}" \
    --num-shards "${NUM_SHARDS}" \
    --shard-offset "${offset}" \
    --stride "${STRIDE}" \
    --flush-every "${FLUSH_EVERY}" \
    "${EXTRA_ARGS[@]}" "$@"
done

if [ "${BUILD_INDEX}" = "1" ] && [ "${NODE_RANK}" = "0" ]; then
  n_stats="$(find "${LATENTS_DIR}" -maxdepth 1 -name 'stats_shard*.json' | wc -l)"
  if [ "${n_stats}" -ne "${NUM_SHARDS}" ]; then
    echo "[extract_latents] ${n_stats} of ${NUM_SHARDS} shard manifests present; index not built" >&2
    exit 1
  fi
  "${PYTHON}" -m laxe_policy.latent_index "${LATENTS_DIR}"
fi
