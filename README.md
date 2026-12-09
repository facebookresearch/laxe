<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# LAXE: Learning a Unified Latent Action Space across Embodiments

[Project Page](https://facebookresearch.github.io/laxe/)

LAXE learns one latent action space shared by robots and humans. An encoder (Qwen3-VL-8B
architecture) maps a 17-frame video clip to one latent action token, and a decoder, the NVIDIA
Cosmos3-Nano world action model, turns a latent and the current observation into the actions of the
robot at hand. Encoder and decoder, together the LAXE codec, are trained jointly on robot and human
datasets. A latent policy (Xiaomi-Robotics-1) trained on DROID predicts latents, which the frozen
decoder turns into robot actions; it is evaluated on the RoboLab-120 benchmark.

| Directory | Contents |
|---|---|
| `cosmos_framework/` | the codec, in a modified NVIDIA Cosmos Framework |
| `latent_policy/`, `xr1/` | the latent policy, on a modified Xiaomi-Robotics-1 |
| `robolab_eval/` | the policy server, the RoboLab client and the scorer |
| `scripts/`, `recipes/` | launch scripts and the codec recipe |
| `dataset_tools/` | dataset conversion tools |

## Installation

Linux with NVIDIA GPUs, on x86-64 (for example H100) or aarch64 (for example GB200), with a driver
for CUDA 12.8 (x86-64) or 13.0 (aarch64):

```bash
conda env create -f environment.yml
conda activate laxe
bash scripts/setup_env.sh
```

`scripts/setup_env.sh` installs PyTorch 2.10 and the other dependencies, including flash-attn,
Transformer Engine and NATTEN as prebuilt wheels from NVIDIA's cosmos-dependencies index, and checks
the environment at the end. On aarch64 it builds flash-attn from source, which needs the CUDA 13.0
toolkit. To build all three from source, set `LAXE_BUILD_EXTENSIONS=1` (CUDA 12.8 toolkit on x86-64,
13.0 on aarch64). Without conda, use a Python 3.13 virtualenv and the system FFmpeg libraries (for
example `apt install ffmpeg`). The repository itself needs no installation; the scripts set
`PYTHONPATH`.

The evaluation also needs [NVIDIA RoboLab](https://github.com/NVlabs/RoboLab) with Isaac Sim and
Isaac Lab, installed separately.

## Models

None of these is included in this release.

| Model | Used for | Environment variable |
|---|---|---|
| [`nvidia/Cosmos3-Nano`](https://huggingface.co/nvidia/Cosmos3-Nano), converted to DCP (below) | codec warm start | `BASE_CHECKPOINT_PATH` |
| `Wan2.2_VAE.pth` from [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | video tokenizer | `WAN_VAE_PATH` |
| [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | text tokenizer of the codec | `QWEN_VL_PATH` |
| [`XiaomiRobotics/Xiaomi-Robotics-1-5B`](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-5B), file `model_states.pt` | policy initialisation | `XR1_CKPT_DIR` |
| the processor files of [`XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365`](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365) (below) | policy training and serving | `PROCESSOR_DIR` |
| `config.json` of [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | policy backbone configuration | `XR1_VLM_CONFIG` (default: the hub id) |

```bash
hf download XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365 --include "*.json" "*.py" "*.txt" "*.jinja" \
    --local-dir $PROCESSOR_DIR
```

Convert Cosmos3-Nano to DCP by its registered name, which includes the vision tower (this also
downloads `Wan2.2_VAE.pth` and Cosmos3-Nano's `sound_tokenizer/`). Use an absolute path for `$CKPT`:

```bash
CKPT=$PWD/checkpoints
(cd cosmos_framework && python -m cosmos_framework.scripts.convert_model_to_dcp \
    --checkpoint-path Cosmos3-Nano -o "$CKPT/Cosmos3-Nano-dcp-vit")
```

## Datasets

Each dataset has one reader. Obtain each dataset from its publisher under the publisher's terms;
licenses are quoted as the publishers state them.

| Dataset | Download | License as stated by the publisher | Expected layout (environment variable) |
|---|---|---|---|
| DROID | [`nvidia/Cosmos3-DROID`](https://huggingface.co/datasets/nvidia/Cosmos3-DROID) | OpenMDW-1.1 | the download: LeRobot v3.0 with `success/` and `failure/` (only `success/` is read) (`DROID_ROOT`) |
| RoboCasa365 | [`pepijn223/robocasa_pretrain_human300_v4`](https://huggingface.co/datasets/pepijn223/robocasa_pretrain_human300_v4) (revision `3f72c9307b4a`); publisher [RoboCasa](https://robocasa.ai) | card: "license: apache-2.0"; RoboCasa: "Assets and Datasets: CC BY 4.0" | the download, one LeRobot v3.0 root (`ROBOCASA_ROOT`) |
| EgoDex | [`griffinlabs/EgoDex-LeRobot-v3.0`](https://huggingface.co/datasets/griffinlabs/EgoDex-LeRobot-v3.0), a LeRobot conversion of Apple's [EgoDex](https://github.com/apple/ml-egodex) | Apple: "The dataset is available under CC-by-NC-ND terms"; conversion card: "cc-by-nc-nd-4.0" | the download, with `train/` and `test/` (`EGODEX_ROOT`); ghost-hand masks built from it and Apple's original files (below) (`EGODEX_GHOST_MASK_DIR`) |
| RoboDojo (sim and real) | [`RoboDojo-Benchmark/RoboDojo`](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) | card: "license: apache-2.0"; GitHub README: "Released under the MIT License" | the download, with `data/RoboDojo_ee_lerobot_v30_video/` and `data/RoboDojo_real/` (`ROBODOJO_ROOT`) |
| Human2Robot | [`dannyXSC/HumanAndRobot`](https://huggingface.co/datasets/dannyXSC/HumanAndRobot) | not stated on the dataset card | converted with `dataset_tools/human2robot_to_lerobot.py` (below) (`HUMAN2ROBOT_ROOT`) |
| RoboTwin 2.0 (clean episodes) | [`lerobot/robotwin_unified`](https://huggingface.co/datasets/lerobot/robotwin_unified); upstream [`TianxingChen/RoboTwin2.0`](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) | `lerobot/robotwin_unified`: not stated; upstream card: "license: mit" | the download (`ROBOTWIN_ROOT`), plus `embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf` from `embodiments.zip` of the upstream dataset (`ROBOTWIN_ARX5_URDF`) |
| LIBERO (5 suites) | [`nvidia/LIBERO_LeRobot_v3`](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3) | "This dataset is released under the OpenMDW1.1"; LIBERO: datasets "CC BY 4.0" | the download, with `libero_10/`, `libero_90/`, `libero_goal/`, `libero_object/`, `libero_spatial/` (`LIBERO_ROOT`) |
| HumanGen (human videos) & RoboTwin-HG | [`Robbyant-Research/HumanGen`](https://huggingface.co/datasets/Robbyant-Research/HumanGen) (Zero-WAM, arXiv:2608.26103) | card: "license: apache-2.0" | download `human_data/**`, `robotwin_data/**` and `icl_configs/*` into `$HUMANGEN_ROOT` (`latents/` is not needed by LAXE); extract `human_data/part-*.tar.zst` into `$HUMANGEN_ROOT` (`$HUMANGEN_ROOT/human_data/{agibot,interna1,oxe,robocoin,robomind,robotwin}/`); `robotwin_data/` (43 training tasks; 7 held-out excluded) and `icl_configs/` are already unpacked (`HUMANGEN_ROOT`) |
| InternData-A1, RoboCOIN, AgiBot World, RoboMIND (AgileX, TienKung, UR, Franka 3-camera, Franka 1-camera), Bridge (OXE) | the LeRobot re-exports in [`Robbyant-Research/HumanGen`](https://huggingface.co/datasets/Robbyant-Research/HumanGen); original publishers: [InternData-A1](https://huggingface.co/datasets/InternRobotics/InternData-A1), [RoboCOIN](https://huggingface.co/RoboCOIN), [AgiBot World](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta), [RoboMIND](https://huggingface.co/datasets/x-humanoid-robomind/RoboMIND), [BridgeData V2](https://rail-berkeley.github.io/bridgedata/) | HumanGen card: "license: apache-2.0". InternData-A1: "All the data and code within this repo are under CC BY-NC-SA 4.0"; RoboCOIN: "This dataset is released under the apache-2.0 license"; AgiBot World: "All the data and code within this repo are under CC BY-NC-SA 4.0"; RoboMIND card: "license: apache-2.0"; BridgeData V2: "All data is provided under the Creative Commons Attribution 4.0 International License" | the `interna1_data`, `robocoin_data`, `agibot_data`, `robomind_data` and `oxe_data` directories of HumanGen with their `part-*.tar.zst` shards extracted in place, so that `$HUMANGEN_ROOT/<name>_data/<name>_data/` holds the LeRobot datasets (`HUMANGEN_ROOT`) |

The readers expect the HumanGen re-exports and LeRobot conversions listed above. In the commands
below, `$WORK` is any scratch directory.

**Human2Robot.** Convert the HDF5 release to LeRobot v3.0 (the held-out `data/v1/cloth/eval`
episodes are skipped):

```bash
hf download dannyXSC/HumanAndRobot --repo-type dataset --local-dir $WORK/HumanAndRobot
python dataset_tools/human2robot_to_lerobot.py --src $WORK/HumanAndRobot --out $HUMAN2ROBOT_ROOT
```

**EgoDex ghost-hand masks.** The reader masks hand channels in frames where the tracker lost a hand.
The masks come from the hand-tracking confidences of Apple's original EgoDex HDF5 directory
(`$EGODEX_HDF5_DIR`; the LeRobot conversion dropped them), with a pose-based detector for episodes
that have none:

```bash
python dataset_tools/egodex_ghost_masks.py confidences --src $EGODEX_HDF5_DIR --out $WORK/egodex_conf
python dataset_tools/egodex_ghost_masks.py detect --root $EGODEX_ROOT --out $WORK/egodex_detector
PYTHONPATH=cosmos_framework python dataset_tools/egodex_ghost_masks.py build \
    --conf $WORK/egodex_conf --detector $WORK/egodex_detector --out $EGODEX_GHOST_MASK_DIR
```

## Training

Each script lists its environment variables in its header; extra arguments are passed on as Hydra
overrides or flags. Set the dataset variables of the table above. Paths may be relative, except
inside extra arguments. The scripts default to a single node using all visible GPUs; for multi-node
training, set `NNODES` and `MASTER_ADDR` on every node (the paper's configuration uses 128 GPUs for
the codec and 64 GPUs for the latent policy; latent extraction: see the header of
`scripts/extract_latents.sh`). `$OUT` below is any output directory.

**1. Normaliser statistics**, fitted once from the data (18 fitted stats files for the full
19-dataset mixture; `humangen_human` carries blank masked actions and needs no stats file). Set the
same `LAXE_SKIP_DATASETS` as for the codec; when it leaves out DROID, RoboCasa365 or RoboTwin, also
set `PIN_POOL` to the datasets you train on (for DROID alone, `PIN_POOL=droid`).

```bash
LAXE_ACTION_STATS_DIR=$OUT/stats bash scripts/fit_action_stats.sh
```

**2. Codec** (experiment `laxe_codec`, recipe `recipes/laxe_codec.toml`: 200,000 iterations, warm
start from Cosmos3-Nano). The default 7-stream mixture (19 datasets) requires at least 7 GPUs (one
rank per stream); on smaller hosts, leave datasets out with `LAXE_SKIP_DATASETS=<name>:<name>...`
(for example, a DROID-only run skips the remaining datasets and fits normaliser stats with
`PIN_POOL=droid`). The dataset names are `droid`, `robocasa365`, `egodex`, `humangen_human`,
`interna1`, `robocoin`, `agibot`, `robotwin_humangen`, `robomind_agilex`, `robomind_tienkung`,
`robomind_ur`, `robomind_franka_3rgb`, `robomind_franka_1rgb`, `oxe_bridge`, `robodojo_sim`,
`robodojo_real`, `human2robot`, `robotwin` and `libero` (or one LIBERO suite, such as `libero_10`);
bucket names (`bucket_robodojo`, `bucket_micro`, `bucket_small`) are also accepted.

```bash
BASE_CHECKPOINT_PATH=$CKPT/Cosmos3-Nano-dcp-vit WAN_VAE_PATH=... QWEN_VL_PATH=... \
LAXE_ACTION_STATS_DIR=$OUT/stats IMAGINAIRE_OUTPUT_ROOT=$OUT/codec \
bash scripts/train_codec.sh
```

Checkpoints are written to `$OUT/codec/laxe/codec/laxe_codec/checkpoints/iter_<N>/`.

**3. Latent extraction.** The codec's encoder encodes every DROID training window (experiment
`laxe_codec_extract_droid`, defaults `STRIDE=4` and `NUM_SHARDS=92`, which must match
`data.params.num_shards` in `latent_policy/laxe_policy/configs/laxe_policy_droid.yaml`); then the
script indexes the latents.

```bash
CODEC_CKPT=$OUT/codec/laxe/codec/laxe_codec/checkpoints/iter_000200000 LATENTS_DIR=$OUT/latents \
DROID_ROOT=... LAXE_ACTION_STATS_DIR=$OUT/stats WAN_VAE_PATH=... QWEN_VL_PATH=... \
bash scripts/extract_latents.sh
```

**4. Latent policy** (Hydra config `latent_policy/laxe_policy/configs/laxe_policy_droid.yaml`:
Xiaomi-Robotics-1 5B initialisation, 40,000 steps).

```bash
XR1_CKPT_DIR=... PROCESSOR_DIR=... QWEN_VL_PATH=... LATENTS_DIR=$OUT/latents DROID_ROOT=... \
LAXE_ACTION_STATS_DIR=$OUT/stats OUTPUT_DIR=$OUT/policy bash scripts/train_policy.sh
```

Checkpoints and the run's `config.yaml` are written to
`$OUT/policy/project_laxe_policy/laxe_policy_droid/`; re-running the command resumes.

## Evaluation

The policy server runs the latent policy (step 30,000; set `POLICY_CKPT_FILE` to its
`epoch=*-step=30000.ckpt` filename) and the codec's decoder (one denoising step, 16-action chunks) on
one GPU. By default it runs encoder-free, feeding the policy's own previous latent (`USE_ENCODER=1`
or `--use-encoder` re-encodes the previous window with the 8B encoder instead):

```bash
POLICY_CKPT=$OUT/policy/project_laxe_policy/laxe_policy_droid/$POLICY_CKPT_FILE \
POLICY_CONFIG=$OUT/policy/project_laxe_policy/laxe_policy_droid/config.yaml PROCESSOR_DIR=... \
CODEC_CKPT=$OUT/codec/laxe/codec/laxe_codec/checkpoints/iter_000200000 \
LAXE_ACTION_STATS_DIR=$OUT/stats WAN_VAE_PATH=... QWEN_VL_PATH=... bash scripts/serve_policy.sh
```

The server listens on `127.0.0.1` by default over unauthenticated TCP, so connect only local or
trusted clients.

Then run the 120 RoboLab tasks in the RoboLab environment (RoboLab commit
[`7d45d74`](https://github.com/NVlabs/RoboLab/tree/7d45d74904eade3b578a8eb1f2f9f89bc3d40326)).
`all` runs every task and then reports the success rate, overall and per difficulty tier, and the
RoboLab score; `score_robolab.py` re-scores a finished run.

```bash
ROBOLAB_DIR=/path/to/RoboLab RUN_NAME=laxe bash scripts/eval_robolab.sh all
python robolab_eval/score_robolab.py /path/to/RoboLab/output/laxe_default_s*
```

## Environment variables

| Variable | Meaning |
|---|---|
| `DROID_ROOT`, `ROBOCASA_ROOT`, `EGODEX_ROOT`, `ROBODOJO_ROOT`, `HUMAN2ROBOT_ROOT`, `ROBOTWIN_ROOT`, `LIBERO_ROOT`, `HUMANGEN_ROOT` | dataset roots (see "Datasets") |
| `EGODEX_GHOST_MASK_DIR`, `ROBOTWIN_ARX5_URDF` | EgoDex ghost-hand masks and the RoboTwin ARX-5 URDF |
| `LAXE_SKIP_DATASETS` | colon-separated dataset or bucket names to leave out of the codec mixture |
| `LAXE_ACTION_STATS_DIR` | the fitted normaliser statistics |
| `BASE_CHECKPOINT_PATH` | Cosmos3-Nano in DCP format, the warm start of the codec |
| `WAN_VAE_PATH` | Wan2.2 VAE weights |
| `QWEN_VL_PATH` | Qwen3-VL-8B-Instruct, the text tokenizer of the codec |
| `IMAGINAIRE_OUTPUT_ROOT` | output root of codec training |
| `LAXE_INDEX_CACHE`, `LAXE_INDEX_CACHE_DIR` | on-disk cache of dataset indexes (on by default; `LAXE_INDEX_CACHE=0` turns it off) |
| `XR1_VLM_CONFIG` | configuration of the policy backbone: a directory with Qwen3-VL-4B-Instruct's `config.json`, or the hub id (default) |
| `XR1_ATTN` | attention implementation of the policy backbone (default `flash_attention_2`) |

## License

The majority of LAXE is licensed under CC-BY-NC, however portions of the project are available under
separate license terms: NVIDIA Cosmos is licensed under the OpenMDW-1.1 license, and
Xiaomi-Robotics-1 is licensed under the Apache-2.0 license. See [LICENSE](LICENSE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md).

## Citation

A BibTeX entry will be added when the paper is publicly available.
