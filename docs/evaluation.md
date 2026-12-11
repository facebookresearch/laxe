<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Evaluation (RoboLab-120)

Closed-loop evaluation runs against a separate [NVIDIA RoboLab](https://github.com/NVlabs/RoboLab)
environment (commit [`7d45d74`](https://github.com/NVlabs/RoboLab/tree/7d45d74904eade3b578a8eb1f2f9f89bc3d40326))
with Isaac Sim and Isaac Lab.

## 1. Start the policy server

Runs the latent policy (step 30,000) and the frozen codec decoder (1 denoising step, 16-action
chunks) on one GPU over local unauthenticated TCP (`127.0.0.1:8001`). By default it runs
encoder-free, feeding the policy's own previous latent (set `USE_ENCODER=1` to re-encode each
window with the 8B encoder):

```bash
POLICY_CKPT=$OUT/policy/project_laxe_policy/laxe_policy_droid/epoch=<N>-step=30000.ckpt \
POLICY_CONFIG=$OUT/policy/project_laxe_policy/laxe_policy_droid/config.yaml PROCESSOR_DIR=... \
CODEC_CKPT=$OUT/codec/laxe/codec/laxe_codec/checkpoints/iter_000200000 \
LAXE_ACTION_STATS_DIR=$OUT/stats WAN_VAE_PATH=... QWEN_VL_PATH=... bash scripts/serve_policy.sh
```

## 2. Run RoboLab-120

In a second terminal with the RoboLab environment active (`SIM_DEVICE=cuda:1` places the simulator
on a second GPU), run all 120 tasks (prints overall SR, per-tier SR, and RoboLab score when done):

```bash
ROBOLAB_DIR=/path/to/RoboLab RUN_NAME=laxe bash scripts/eval_robolab.sh all
```

Pass a single task name instead of `all` to evaluate one task. To re-score a finished run later:

```bash
python robolab_eval/score_robolab.py /path/to/RoboLab/output/laxe_default_s*
```
