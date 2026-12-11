<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Datasets

Obtain each dataset from its publisher under the publisher's terms. Download Hugging Face datasets
with `hf download <repo> --repo-type dataset --local-dir $<VAR>` (pass `--revision 3f72c9307b4a`
for RoboCasa365).

| Dataset | Source | Variable | License |
|---|---|---|---|
| DROID | [`nvidia/Cosmos3-DROID`](https://huggingface.co/datasets/nvidia/Cosmos3-DROID) | `DROID_ROOT` | OpenMDW-1.1 |
| RoboCasa365 | [`pepijn223/robocasa_pretrain_human300_v4`](https://huggingface.co/datasets/pepijn223/robocasa_pretrain_human300_v4) (`3f72c9307b4a`) | `ROBOCASA_ROOT` | Apache-2.0 / CC BY 4.0 |
| EgoDex | [`griffinlabs/EgoDex-LeRobot-v3.0`](https://huggingface.co/datasets/griffinlabs/EgoDex-LeRobot-v3.0) + [Apple EgoDex](https://github.com/apple/ml-egodex) | `EGODEX_ROOT`<br>`EGODEX_GHOST_MASK_DIR` | CC BY-NC-ND 4.0 |
| RoboDojo (sim & real) | [`RoboDojo-Benchmark/RoboDojo`](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) | `ROBODOJO_ROOT` | Apache-2.0 / MIT |
| Human2Robot | [`dannyXSC/HumanAndRobot`](https://huggingface.co/datasets/dannyXSC/HumanAndRobot) | `HUMAN2ROBOT_ROOT` | See card |
| RoboTwin 2.0 | [`lerobot/robotwin_unified`](https://huggingface.co/datasets/lerobot/robotwin_unified) + [`TianxingChen/RoboTwin2.0`](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) | `ROBOTWIN_ROOT`<br>`ROBOTWIN_ARX5_URDF` | MIT (upstream) |
| LIBERO (5 suites) | [`nvidia/LIBERO_LeRobot_v3`](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3) | `LIBERO_ROOT` | OpenMDW-1.1 / CC BY 4.0 |
| HumanGen (human, RoboTwin-HG, InternData-A1, RoboCOIN, AgiBot, RoboMIND, Bridge) | [`Robbyant-Research/HumanGen`](https://huggingface.co/datasets/Robbyant-Research/HumanGen) | `HUMANGEN_ROOT` | Apache-2.0 / CC BY-NC-SA 4.0 / CC BY 4.0 |

`DROID`, `RoboCasa365`, `RoboDojo`, `LIBERO`, and the `EGODEX_ROOT` / `ROBOTWIN_ROOT` LeRobot roots
are used directly as downloaded. Four datasets require additional preparation below (`$WORK` is any
scratch directory).

## RoboTwin 2.0 URDF

Extract `embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf` from `embodiments.zip` in
[`TianxingChen/RoboTwin2.0`](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) and point
`ROBOTWIN_ARX5_URDF` to it.

## HumanGen extraction

Download [`Robbyant-Research/HumanGen`](https://huggingface.co/datasets/Robbyant-Research/HumanGen)
into `$HUMANGEN_ROOT` (`*_latents` directories are unused; `robotwin_data/` and `icl_configs/` are
already unpacked), then extract the archive shards:

```bash
for f in "$HUMANGEN_ROOT"/human_data/part-*.tar.zst; do tar --zstd -xf "$f" -C "$HUMANGEN_ROOT"; done
for d in interna1 robocoin agibot robomind oxe; do
  for f in "$HUMANGEN_ROOT/${d}_data"/part-*.tar.zst; do tar --zstd -xf "$f" -C "$HUMANGEN_ROOT/${d}_data"; done
done
```

## Human2Robot conversion

Converts the HDF5 release to LeRobot v3.0 (skipping the held-out `data/v1/cloth/eval` episodes):

```bash
hf download dannyXSC/HumanAndRobot --repo-type dataset --local-dir "$WORK/HumanAndRobot"
python dataset_tools/human2robot_to_lerobot.py --src "$WORK/HumanAndRobot" --out "$HUMAN2ROBOT_ROOT"
```

## EgoDex ghost-hand masks

Masks hand channels on frames where the tracker lost a hand, using hand-tracking confidences from
Apple's original EgoDex HDF5 directory (`$EGODEX_HDF5_DIR`):

```bash
python dataset_tools/egodex_ghost_masks.py confidences --src "$EGODEX_HDF5_DIR" --out "$WORK/egodex_conf"
python dataset_tools/egodex_ghost_masks.py detect --root "$EGODEX_ROOT" --out "$WORK/egodex_detector"
PYTHONPATH=cosmos_framework python dataset_tools/egodex_ghost_masks.py build \
    --conf "$WORK/egodex_conf" --detector "$WORK/egodex_detector" --out "$EGODEX_GHOST_MASK_DIR"
```
