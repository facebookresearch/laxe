<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Changes to the NVIDIA Cosmos Framework

This directory is a modified copy of the NVIDIA Cosmos Framework, based on `cosmos-framework` 1.2.2
at commit `a904d2d36b774a51dd06ff9ff906816b1a04f579` of https://github.com/NVIDIA/cosmos-framework
(2026-08-03; OpenMDW-1.1; see `cosmos_framework/LICENSE`, `NOTICE`, and `ATTRIBUTIONS.md`).

Licensing in this directory:

- **Unmodified upstream files** retain only their original upstream NVIDIA copyright and license
  headers and remain under **OpenMDW-1.1** (`cosmos_framework/LICENSE`).
- **Modified upstream files and the 7 NVIDIA-derived added files**
  (`model/generator/mot/latent_action_encoder.py`, `callbacks/action_dataloader_state.py`,
  `data/generator/action/latent_action_prompt.py`, `data/generator/action/datasets/robocasa365_lerobot_dataset.py`,
  `data/generator/action/datasets/robomind_tienkung_aligned_dataset.py`,
  `data/generator/action/datasets/robomind_ur_aligned_dataset.py`, and
  `configs/base/experiment/action/posttrain_config/laxe_codec_base.py`, which follows the structure
  and settings of NVIDIA's `action_policy_droid_nano` recipe) retain NVIDIA's copyright notice
  alongside Meta's and remain under **OpenMDW-1.1** (`cosmos_framework/LICENSE`).
- **Meta-authored added files** carry Meta's FAIR copyright header and are licensed under
  **CC BY-NC 4.0** (see the repository root `LICENSE`).

## Added

- **Latent action encoder** (`model/generator/mot/latent_action_encoder.py`): a LoRA-trained tower
  with the Qwen3-VL-8B architecture that maps a 17-frame clip to one latent action token. It runs
  inside the Cosmos3 training step (`omni_mot_model.py`, `cosmos3_vfm_network.py`, `unified_mot.py`,
  `parallelize_vfm_network.py`, `configs/base/defaults/model_config.py`); its latent fills a reserved
  slot of the decoder prompt, and encoder and decoder are trained jointly with the flow-matching loss.
- **Aligned action layout data**: the shared, embodiment-aligned action layout
  (`datasets/aligned_action.py`, `datasets/aligned_gripper.py`, `tool_frames.py`) and one reader per
  dataset of the codec mixture that emits it: DROID (with the latched binary gripper intent),
  RoboCasa365, EgoDex (with ghost-hand masks), HumanGen human videos (blank masked actions),
  RoboDojo sim and real, Human2Robot, RoboTwin 2.0, RoboTwin-HG, LIBERO, InternData-A1, RoboCOIN,
  AgiBot World, five RoboMIND sets and Bridge (`datasets/*_aligned_dataset.py` and their base
  readers); a dataset that presents several readers as one mixture entry
  (`datasets/bucket_dataset.py`); RoboTwin forward kinematics and timing (`robotwin_fk.py`,
  `robotwin_timing.py`); the action-layout record that checkpoints carry and servers check
  (`checkpoint_layout.py`); normalizer-statistics fitting (`stats_fit/`; readers load the statistics
  from `LAXE_ACTION_STATS_DIR`, which the fitter fills; the only shipped statistics are
  RoboCasa365's two fixed quantile files in `stats_fit/bundled/`, which the fitter copies into its
  output and the RoboCasa365 reader falls back to); multi-view composition (`view_composite.py`); the
  encoder prompt and its image slots (`latent_action_prompt.py`, `latent_action_slots.py`); and an
  opt-in cache of dataset row indexes (`index_cache.py`, opt-in via `LAXE_INDEX_CACHE=1`; enabled by
  default by the launch scripts).
- **Experiments** (`configs/base/experiment/action/posttrain_config/`): `laxe_codec` (codec training
  on the dataset mixture; `LAXE_SKIP_DATASETS` leaves members or buckets out),
  `laxe_codec_extract_droid` (deterministic encoder inputs for DROID latent extraction), and their
  shared base `laxe_codec_base`, registered in `configs/base/config.py`.
- **Training utilities**: a local TensorBoard logger callback (`callbacks/tensorboard_logger.py`) and
  dataloader-state checkpointing with geometry validation for the resumable action datasets
  (`callbacks/action_dataloader_state.py`).

## Modified

- Data: per-rank dataset partitioning (`data/generator/joint_dataloader.py`); sequence packing and
  M-RoPE positions for the latent slots (`data/generator/sequence_packing/`); the text tokenizer
  augmentor, which also builds the encoder prompt; processor/downloader fallback when S3 credentials
  are unset or absent (`data/generator/processors/base.py`,
  `utils/generator/reasoner/pretrained_models_downloader.py`) so local paths and public Hugging Face
  Hub IDs load directly via `AutoProcessor.from_pretrained`; action transforms (native-resolution
  video), normalization and domain ids; the upstream action readers that the aligned readers build
  on, reduced to what those readers use (with scoped rather than process-wide offline mode in
  `cosmos3_action_lerobot.py`).
- Training: LoRA and model loading (`utils/generator/{lora,model_loader}.py`); DCP checkpointing in
  `checkpoint/dcp.py` (`_warn_unconsumed_checkpoint_keys` on load and `dedup_save_to_lowest_rank=False`
  on save; strict resume and loading EMA weights into regular weights are upstream); monitoring and
  pretrained-loading callbacks; the TOML job configuration (`configs/toml_config/`);
  `scripts/train.py`.
- Model configuration: `from_json_file` in `model/generator/mot/unified_mot.py` resolves a relative
  path that does not exist from the working directory against this directory (the recipes name
  the Qwen3-VL configuration relative to it), so processes started elsewhere find it.
- `utils/checkpoint_db.py`: when `uv` or `utils/hf_cli/uv.lock` (not included) is missing, Hugging
  Face downloads use the environment's `huggingface_hub` instead of the separately locked CLI.
- `scripts/action_policy_server_robolab.py`: reduced to the checkpoint check, model loading and
  observation-to-batch conversion that the latent-policy server in `robolab_eval/` imports.
- `pyproject.toml`: the `libero` dependency group is removed.

## Removed

Top-level upstream repository files and directories not shipped here: `README.md`, `CHANGELOG.md`,
`CONTRIBUTING.md`, `RELEASE.md`, `SECURITY.md`, `packages/`, `inputs/`, `tools/`, `docs/`,
`examples/`, `docker/`, `ci/`, `tests/`, `uv.lock`, `justfile`, `Dockerfile`, `conftest.py`,
`sitecustomize.py`, `pyrefly.toml`, and hidden config/CI/agent-skill directories. Inside
`cosmos_framework/`: the upstream DROID and LIBERO recipes
(`action_policy_droid_nano`, `action_fd_droid_posttrain`, `action_policy_libero_*`); the DROID
merged, Fractal, UMI and human-hand-pose readers and
`data/generator/action/datasets/droid_lerobot_dataset_config.py`; every normalizer statistics file;
LIBERO simulation and its policy server; the serving entry point of
`scripts/action_policy_server_robolab.py` (its openpi WebSocket transport); unit tests;
`utils/hf_cli/uv.lock`; the TaylorSeer acceleration module (`model/generator/utils/taylorseer.py`,
GPL-3.0 per `NOTICE`); and the AgiBot G1 robot description
`data/generator/action/robot_assets/G1_omnipicker_calibrated.urdf`. `NOTICE` lists the Qwen3-VL
files under `model/generator/vlm/qwen3_vl/`; in this copy they are under
`model/generator/reasoner/qwen3_vl/`.

## Files

Modified upstream files (51 under `cosmos_framework/`, plus `pyproject.toml`):
`model/generator/omni_mot_model.py`,
`model/generator/mot/{cosmos3_vfm_network,unified_mot,parallelize_vfm_network}.py`,
`model/generator/algorithm/loss/flow_matching.py`, `model/generator/utils/data_and_condition.py`,
`configs/base/config.py`, `configs/base/defaults/{model_config,callbacks}.py`,
`configs/toml_config/{sft_config,toml_config_helper}.py`, `data/generator/joint_dataloader.py`,
`data/generator/processors/base.py`, `data/generator/augmentors/text_tokenizer.py`,
`data/generator/sequence_packing/{sequence,mrope,packers,types,modality}.py`,
`data/generator/action/{transforms,domain_utils,json_formatter,action_processing,action_normalization}.py`,
`data/generator/action/datasets/{__init__,action_sft_dataset,base_dataset,cosmos3_action_lerobot,droid_lerobot_dataset,libero_lerobot_dataset,robomind_franka_dataset,robomind_ur_dataset,agibotworld_beta_lerobot_dataset,bridge_orig_lerobot_dataset}.py`,
`checkpoint/dcp.py`, `scripts/{train,action_policy_server_robolab}.py`,
`utils/{callback,misc,checkpoint_db}.py`, `utils/generator/{model_loader,lora}.py`,
`utils/generator/reasoner/pretrained_models_downloader.py`,
`callbacks/{sequence_packing_padding,norm_monitor,iter_speed,device_monitor,grad_clip,mfu,ofu,load_pretrained}.py`,
and `pyproject.toml`.

Added files (`MODIFICATIONS.md`, plus 71 Python files and 2 bundled RoboCasa365 JSON files under
`cosmos_framework/`):
`model/generator/mot/latent_action_encoder.py`,
`callbacks/{action_dataloader_state,tensorboard_logger}.py`,
`configs/base/experiment/action/posttrain_config/{laxe_codec,laxe_codec_base,laxe_codec_extract_droid}.py`,
`data/generator/action/{checkpoint_layout,latent_action_prompt,latent_action_slots,index_cache,robotwin_fk,robotwin_timing,tool_frames,view_composite}.py`,
`data/generator/action/stats_fit/` (package + `bundled/robocasa365_lerobot_stats{,_relcond}.json`),
`data/generator/action/datasets/{aligned_action,aligned_gripper,bucket_dataset,droid_aligned_dataset,egodex_lerobot_dataset,egodex_aligned_dataset,egodex_ghost_mask,human2robot_aligned_dataset,humangen_human_aligned_dataset,robocasa365_lerobot_dataset,robocasa365_aligned_dataset,robotwin_lerobot_dataset,robotwin_aligned_dataset,robotwin_humangen_aligned_dataset,libero_aligned_dataset,robodojo_sim_aligned_dataset,robodojo_real_aligned_dataset,robodojo_real_quarantine,interna1_aligned_dataset,robocoin_aligned_dataset,agibot_aligned_dataset,oxe_bridge_aligned_dataset,robomind_agilex_aligned_dataset,robomind_tienkung_aligned_dataset,robomind_ur_aligned_dataset,robomind_franka_1rgb_aligned_dataset,robomind_franka_3rgb_aligned_dataset}.py`.
