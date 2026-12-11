#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Start the policy server for the RoboLab evaluation on one GPU: the latent policy and the codec's
# decoder (EMA weights), encoder-free by default (feeding the policy's own previous predicted latent)
# with one denoising step, guidance 1.0, decoder seed 0, 16-action chunks and 288x512 camera views.
# Set USE_ENCODER=1 (or pass --use-encoder) to re-encode the previous window with the 8B encoder.
# The server listens on 127.0.0.1 by default (pass --host to change it) over unauthenticated TCP, so
# connect only local or trusted clients.
#
#   POLICY_CKPT=... POLICY_CONFIG=... PROCESSOR_DIR=... CODEC_CKPT=... WAN_VAE_PATH=... \
#   QWEN_VL_PATH=... LAXE_ACTION_STATS_DIR=$OUT/stats bash scripts/serve_policy.sh
#
# Required environment:
#   POLICY_CKPT     latent policy checkpoint (epoch=*-step=*.ckpt of the training run)
#   POLICY_CONFIG   config.yaml written by that training run (next to its checkpoints)
#   PROCESSOR_DIR   XR-1 processor, tokenizer and chat-template files (as for training)
#   CODEC_CKPT      codec checkpoint iteration directory (DCP, contains model/), kept as
#                   <run>/checkpoints/iter_<N> next to the run's config.yaml (or set CODEC_CONFIG)
#   WAN_VAE_PATH    Wan2.2 VAE weights (Wan2.2_VAE.pth)
#   QWEN_VL_PATH    Qwen/Qwen3-VL-8B-Instruct (local snapshot or hub id), the decoder's text tokenizer
#   LAXE_ACTION_STATS_DIR  the normaliser statistics the codec was trained with
#
# Optional environment:
#   CODEC_CONFIG    the codec run's config.yaml (default: found next to CODEC_CKPT)
#   XR1_VLM_CONFIG  Qwen3-VL-4B-Instruct config directory or hub id (default Qwen/Qwen3-VL-4B-Instruct)
#   XR1_ATTN        attention implementation of the policy (default: flash_attention_2 when
#                   flash-attn is installed, else sdpa)
#   USE_ENCODER     0 (default): encoder-free (reuse the policy's own previous latent);
#                   1 / true / yes (case-insensitive): re-encode the previous window with the 8B encoder
#   PORT (8001), GPU (0), NUM_STEPS (1), GUIDANCE (1.0), SEED (0), GRIPPER_THRESHOLD (0.5),
#   PYTHON (python)
#
# Paths may be relative to the directory the script is run from. Extra arguments are passed to
# `python -m laxe_server.serve` (see its --help).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source-path=SCRIPTDIR source=common.sh
source "${ROOT}/scripts/common.sh"
laxe_abspath POLICY_CKPT POLICY_CONFIG PROCESSOR_DIR CODEC_CKPT CODEC_CONFIG WAN_VAE_PATH \
  LAXE_ACTION_STATS_DIR
laxe_abspath_local QWEN_VL_PATH XR1_VLM_CONFIG
laxe_abspath_datasets
export PYTHONPATH="$ROOT/cosmos_framework:$ROOT/xr1/xr1:$ROOT/latent_policy:$ROOT/robolab_eval${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export TORCHDYNAMO_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

: "${POLICY_CKPT:?set POLICY_CKPT}" "${POLICY_CONFIG:?set POLICY_CONFIG}" "${PROCESSOR_DIR:?set PROCESSOR_DIR}"
: "${CODEC_CKPT:?set CODEC_CKPT}" "${WAN_VAE_PATH:?set WAN_VAE_PATH}" "${QWEN_VL_PATH:?set QWEN_VL_PATH}"
: "${LAXE_ACTION_STATS_DIR:?set LAXE_ACTION_STATS_DIR}"

PY="${PYTHON:-python}"

if [ -z "${XR1_ATTN:-}" ]; then
  if "${PY}" -c 'import flash_attn' >/dev/null 2>&1; then
    XR1_ATTN=flash_attention_2
  else
    XR1_ATTN=sdpa
  fi
fi

args=(
  --port "${PORT:-8001}"
  --policy-ckpt "$POLICY_CKPT" --policy-config "$POLICY_CONFIG"
  --processor-dir "$PROCESSOR_DIR" --vlm-config "${XR1_VLM_CONFIG:-Qwen/Qwen3-VL-4B-Instruct}"
  --attn "$XR1_ATTN"
  --codec-ckpt "$CODEC_CKPT"
  --vae-path "$WAN_VAE_PATH" --stats-dir "$LAXE_ACTION_STATS_DIR"
  --num-steps "${NUM_STEPS:-1}" --guidance "${GUIDANCE:-1.0}" --seed "${SEED:-0}"
  --gripper-threshold "${GRIPPER_THRESHOLD:-0.5}"
)
case "$(printf '%s' "${USE_ENCODER:-0}" | tr '[:upper:]' '[:lower:]')" in
  1|true|yes)
    args+=(--use-encoder)
    ;;
  0|false|no|"")
    args+=(--no-use-encoder)
    ;;
  *)
    echo "serve_policy: invalid USE_ENCODER=${USE_ENCODER} (expected 0/1/false/true/no/yes)" >&2
    exit 1
    ;;
esac
if [ -n "${CODEC_CONFIG:-}" ]; then
  args+=(--codec-config "$CODEC_CONFIG")
fi
exec "${PY}" -m laxe_server.serve "${args[@]}" "$@"
