<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Third-party notices

This release contains modified copies of two third-party projects. Each keeps its upstream license
file and copyright headers; our changes are listed in its `MODIFICATIONS.md`.

| Component | Version | License | Location | Upstream |
|---|---|---|---|---|
| NVIDIA Cosmos Framework | 1.2.2 (commit `a904d2d36b774a51dd06ff9ff906816b1a04f579`) | OpenMDW-1.1 | `cosmos_framework/` (`LICENSE`, `NOTICE`, `ATTRIBUTIONS.md`) | https://github.com/NVIDIA/cosmos-framework |
| Xiaomi-Robotics-1 | commit `6bc75af` | Apache-2.0 | `xr1/` (`LICENSE`) | https://github.com/XiaomiRobotics/Xiaomi-Robotics-1 |

Within these copies and our code:

- `xr1/xr1/mibot/models/VLM/qwen3vl.py` is the Hugging Face Transformers implementation of Qwen3-VL as
  shipped in Xiaomi-Robotics-1 (Apache-2.0); its notice is kept.
- `latent_policy/laxe_policy/messages.py` and `latent_policy/laxe_policy/collate.py` contain portions
  adapted from Xiaomi-Robotics-1 (Apache-2.0), marked in their headers.
- `robolab_eval/laxe_robolab_client/episode.py` and `robolab_eval/laxe_robolab_client/client.py`
  contain portions adapted from NVIDIA RoboLab (https://github.com/NVlabs/RoboLab), files
  `robolab/eval/episode.py` (`run_episode`) and `robolab/core/utils/image_utils.py`
  (`_resize_with_pad_pil`, imported directly when RoboLab is present) at commit
  `7d45d74904eade3b578a8eb1f2f9f89bc3d40326`, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES,
  licensed under the Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0; the
  license text is also in `xr1/LICENSE`). The adapted portions are marked in each file's header.
- `cosmos_framework/cosmos_framework/data/generator/action/robot_assets/ur5e_robotiq_2f85.xml` is NVIDIA's
  MuJoCo model built from MuJoCo Menagerie meshes, which are not included.
- `cosmos_framework/cosmos_framework/data/generator/action/stats_fit/bundled/robocasa365_lerobot_stats.json`
  and `robocasa365_lerobot_stats_relcond.json` are statistics derived from the RoboCasa365 dataset:
  the 1st and 99th percentiles (`q01`, `q99`, 15 numbers each) of RoboCasa365's 15 action channels
  (end-effector pose, gripper, base motion and control mode), of the robot state and of the
  commands respectively. The RoboCasa365 reader normalises with them, and
  `scripts/fit_action_stats.sh` copies them into its output. RoboCasa365 is by
  Soroush Nasiriany, Sepehr Nasiriany, Abhiram Maddukuri and Yuke Zhu ("RoboCasa365: A Large-Scale
  Simulation Framework for Training and Benchmarking Generalist Robots", ICLR 2026,
  https://robocasa.ai); the release we use is
  [`pepijn223/robocasa_pretrain_human300_v4`](https://huggingface.co/datasets/pepijn223/robocasa_pretrain_human300_v4)
  (revision `3f72c9307b4a`), whose dataset card states "license: apache-2.0"; RoboCasa states
  "Assets and Datasets: CC BY 4.0" (https://creativecommons.org/licenses/by/4.0/).

Installed separately by users and not included here:

- NVIDIA RoboLab (Apache-2.0), which installs NVIDIA Isaac Sim and Isaac Lab. This release ships
  only our RoboLab client (`robolab_eval/laxe_robolab_client/`).
- Standard Python dependencies declared by these projects and in `requirements.txt`, including
  PyTorch, Hugging Face Transformers, Diffusers, Accelerate, PEFT and LeRobot, and the CUDA
  extensions that `scripts/setup_env.sh` installs: flash-attn, NVIDIA Transformer Engine and NATTEN.

No model weights, adapters, latents, datasets, results or logs are included, and no normalizer
statistics other than the two RoboCasa365 files above.
Pretrained models, datasets (including [`Robbyant-Research/HumanGen`](https://huggingface.co/datasets/Robbyant-Research/HumanGen)
from Zero-WAM, arXiv:2608.26103, Apache-2.0; no Zero-WAM code or data is bundled) and the
RoboTwin 2.0 robot description file (URDF) referenced in `README.md` are obtained by users from
their publishers under the publishers' terms.
