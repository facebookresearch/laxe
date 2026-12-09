<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Changes to Xiaomi-Robotics-1

This directory is a copy of Xiaomi-Robotics-1 (XR-1) at upstream commit `6bc75af`
(https://github.com/XiaomiRobotics/Xiaomi-Robotics-1; Apache-2.0, see `LICENSE`). Four files are
changed; they keep their upstream copyright headers and also carry the Meta copyright line:

1. `xr1/mibot/models/VLM/qwen3vl.py`: latent readout tokens `<z_k>` for the latent policy. Their ids
   follow the action tokens; their number is `XR1_NUM_LATENT_TOKENS` (default 1, the number the
   latent policy uses), and they have their own embedding table `z_embed`.
2. `xr1/mibot/models/VLA/XR1.py`: the VLM configuration and the attention implementation can be set
   with `XR1_VLM_CONFIG` and `XR1_ATTN` (defaults unchanged: `Qwen/Qwen3-VL-4B-Instruct`,
   `flash_attention_2`); non-reentrant gradient checkpointing for the vision tower, which DDP with
   unused parameters requires; state embeddings are cast to the embedding dtype.
3. `xr1/mibot/utils/cfg_utils.py`: a `ddp` trainer strategy next to DeepSpeed.
4. `xr1/mibot/data/datamodule/base_datamodule.py`: the JSON dataset is imported when the training
   set is built, so `mibot.data` imports without `decord`.

Not included from upstream: the RoboCasa, RoboCasa365 and VLABench evaluation code and launch
scripts, evaluation logs, an image asset and the upstream test file. All other files are unchanged.
