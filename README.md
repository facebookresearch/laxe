<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# LAXE: Learning a Unified Latent Action Space across Embodiments

**Xinxuan Lu**<sup>1</sup>, **Zhe Wang**<sup>2,&dagger;</sup>, **Shanlin Sun**<sup>2,&dagger;</sup>, **Yuanhao Zhai**<sup>2</sup>, **Wenyi Wu**<sup>2</sup>, **Mengmeng Frost Xu**<sup>2</sup>, **Wei Liu**<sup>2</sup>, **Charless Fowlkes**<sup>1</sup>  
<sup>1</sup>University of California, Irvine &nbsp;·&nbsp; <sup>2</sup>Meta &nbsp;·&nbsp; <sup>&dagger;</sup>Project lead

<a href="https://facebookresearch.github.io/laxe/"><img src="docs/favicon.svg" alt="LAXE" width="20" height="20" align="absmiddle"> Project Page</a> &nbsp;·&nbsp; [Paper (arXiv:2612.17745)](https://arxiv.org/abs/2612.17745)

![LAXE: Learning a Unified Latent Action Space across Embodiments](docs/og-card.png)

LAXE learns one latent action space shared across robots and humans. A video encoder (Qwen3-VL-8B
architecture) maps a 17-frame clip to one latent action token, and a world action model decoder
(NVIDIA Cosmos3-Nano) maps the latent token and current observation to embodiment-specific actions.
Both are trained jointly as the **LAXE codec** on 19 robot and human datasets. A **latent policy**
(Xiaomi-Robotics-1) trained on DROID predicts latents that the frozen decoder turns into robot
actions, evaluated on RoboLab-120.

## Repository layout

| Directory | Contents |
|---|---|
| `cosmos_framework/` | LAXE codec (modified NVIDIA Cosmos Framework) |
| `latent_policy/`, `xr1/` | DROID latent policy (modified Xiaomi-Robotics-1) |
| `robolab_eval/` | Policy server, RoboLab-120 client, and scorer |
| `scripts/`, `recipes/` | Launch scripts and codec recipe |
| `dataset_tools/` | Dataset preprocessing tools (Human2Robot, EgoDex masks) |
| `docs/` | Setup, dataset, training, and evaluation guides |

## Installation

Linux with NVIDIA GPUs on x86-64 (CUDA 12.8 driver) or aarch64 (CUDA 13.0 driver):

```bash
conda env create -f environment.yml
conda activate laxe
bash scripts/setup_env.sh
```

`scripts/setup_env.sh` installs PyTorch 2.10, flash-attn, Transformer Engine, NATTEN, and the
remaining dependencies, then runs `scripts/check_env.py`. On aarch64, flash-attn is built from
source (requires the CUDA 13.0 toolkit); set `LAXE_BUILD_EXTENSIONS=1` to build all three CUDA
extensions from source. Without conda, use Python 3.13 with system FFmpeg libraries (`apt install
ffmpeg`). The repo itself needs no `pip install`; all scripts set `PYTHONPATH`.

## Guides

- **[Pretrained Models](docs/models.md)** — Hugging Face base models, XR-1 processor files, and Cosmos3-Nano DCP conversion.
- **[Datasets](docs/datasets.md)** — All 19 training datasets, licenses, RoboTwin URDF, HumanGen extraction, Human2Robot conversion, and EgoDex ghost-hand masks.
- **[Training](docs/training.md)** — Action normalizer fitting, LAXE codec training, DROID latent extraction, and DROID latent policy training.
- **[Evaluation (RoboLab-120)](docs/evaluation.md)** — Policy server (encoder-free default & `--use-encoder`) and RoboLab-120 closed-loop evaluation.

## License

The majority of LAXE is licensed under CC-BY-NC, however portions of the project are available under
separate license terms: NVIDIA Cosmos is licensed under the OpenMDW-1.1 license, and
Xiaomi-Robotics-1 is licensed under the Apache-2.0 license. See [LICENSE](LICENSE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md).

## Citation

```bibtex
@misc{lu2026laxe,
  title = {{LAXE}: Learning a Unified Latent Action Space across Embodiments},
  author = {Xinxuan Lu and Zhe Wang and Shanlin Sun and Yuanhao Zhai and Wenyi Wu and Mengmeng Xu and Wei Liu and Charless Fowlkes},
  year = {2026},
  eprint = {2612.17745},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.17745},
}
```
