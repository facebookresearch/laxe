<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Training

All scripts default to 1 node using all visible GPUs and document their optional variables in their
headers. Extra CLI arguments are forwarded as Hydra overrides (use absolute paths inside overrides).
For multi-node runs, set `NNODES` and `MASTER_ADDR` on every node (plus `NODE_RANK` for
`extract_latents.sh`). Dataset row indexes are cached on disk by default (`LAXE_INDEX_CACHE=0` to
disable). `$OUT` below is any output directory.

Set the model and dataset environment variables from [Pretrained Models](models.md) and
[Datasets](datasets.md) before running the steps below.

## 1. Fit action normalizer statistics

Fits per-domain normalizer statistics once from the data (18 fitted domains; `humangen_human` has
masked zero actions):

```bash
LAXE_ACTION_STATS_DIR=$OUT/stats bash scripts/fit_action_stats.sh
```

## 2. Train the LAXE codec

Uses `recipes/laxe_codec.toml` (200,000 steps; paper uses 128 GPUs):

```bash
BASE_CHECKPOINT_PATH=$CKPT/Cosmos3-Nano-dcp-vit WAN_VAE_PATH=... QWEN_VL_PATH=... \
LAXE_ACTION_STATS_DIR=$OUT/stats IMAGINAIRE_OUTPUT_ROOT=$OUT/codec \
bash scripts/train_codec.sh
```

The full 7-stream mixture requires at least 7 GPUs. On smaller hosts or dataset subsets, leave out
datasets or buckets via `LAXE_SKIP_DATASETS` and pass the same list (plus `PIN_POOL`) to
`fit_action_stats.sh` (see `scripts/train_codec.sh` for all dataset and bucket names). For example,
for DROID only:

```bash
export LAXE_SKIP_DATASETS=robocasa365:egodex:humangen_human:bucket_robodojo:bucket_micro:bucket_small
PIN_POOL=droid LAXE_ACTION_STATS_DIR=$OUT/stats bash scripts/fit_action_stats.sh
```

Checkpoints are written to `$OUT/codec/laxe/codec/laxe_codec/checkpoints/iter_<N>/`. Re-running the
command resumes from the latest checkpoint (or set `RESUME_FROM=<iter_dir>`).

## 3. Extract DROID latents

Encodes all DROID training windows into `NUM_SHARDS=92` shards in rounds of available GPUs, then
builds `$OUT/latents/latent_index.npz`:

```bash
CODEC_CKPT=$OUT/codec/laxe/codec/laxe_codec/checkpoints/iter_000200000 LATENTS_DIR=$OUT/latents \
DROID_ROOT=... LAXE_ACTION_STATS_DIR=$OUT/stats WAN_VAE_PATH=... QWEN_VL_PATH=... \
bash scripts/extract_latents.sh
```

If you change `NUM_SHARDS`, pass `data.params.num_shards=<N>` to `train_policy.sh`.

## 4. Train the DROID latent policy

Uses `latent_policy/laxe_policy/configs/laxe_policy_droid.yaml` (Xiaomi-Robotics-1 5B
initialization, 30,000 steps; paper uses 64 GPUs):

```bash
XR1_CKPT_DIR=... PROCESSOR_DIR=... QWEN_VL_PATH=... LATENTS_DIR=$OUT/latents DROID_ROOT=... \
LAXE_ACTION_STATS_DIR=$OUT/stats OUTPUT_DIR=$OUT/policy bash scripts/train_policy.sh
```

Checkpoints and `config.yaml` are written to `$OUT/policy/project_laxe_policy/laxe_policy_droid/`;
re-running resumes from `last.ckpt`.
