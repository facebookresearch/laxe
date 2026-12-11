# Copyright (c) Meta Platforms, Inc. and affiliates.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Base experiment of the LAXE latent action codec.

``laxe_codec_base()`` builds the training recipe that ``laxe_codec`` starts from: the Cosmos3-Nano
model configuration with the latent action encoder (a 17-frame clip encoded into one latent token),
the optimizer, learning-rate schedule, trainer, checkpoint and data-loader settings. The dataset
entries are filled in by ``laxe_codec``.
"""

from __future__ import annotations

import copy

from cosmos_framework.callbacks.action_dataloader_state import (
    ActionDataLoaderStateCallback,
)
from cosmos_framework.configs.base.experiment.sft.models.nano_model_config import (
    NANO_MODEL_CONFIG,
)
from cosmos_framework.data.generator.joint_dataloader import (
    PackingDataLoader,
    RankPartitionedDataLoader,
)
from cosmos_framework.data.generator.processors.qwen3vl_processor import (
    Qwen3VLProcessor,
)
from cosmos_framework.utils.lazy_config import LazyCall as L, LazyDict


def _nano_base() -> LazyDict:
    return LazyDict(
        dict(
            defaults=[
                {"override /model": "mot_fsdp"},
                {"override /data_train": None},
                {"override /data_val": None},
                {"override /optimizer": "fusedadamw"},
                {"override /scheduler": "lambdalinear"},
                {"override /checkpoint": "local"},
                {
                    "override /callbacks": [
                        "basic",
                        "optimization",
                        "job_monitor",
                    ]
                },
                {"override /ema": "power"},
                {"override /tokenizer": "wan2pt2_tokenizer"},
                {"override /sound_tokenizer": None},
                {"override /vlm_config": None},
                {"override /ckpt_type": "dcp"},
                "_self_",
            ],
            job=dict(
                project="laxe",
                group="codec",
                name="laxe_codec",
                wandb_mode="disabled",
            ),
            model=dict(config=copy.deepcopy(NANO_MODEL_CONFIG)),
            optimizer=dict(
                betas=[0.9, 0.99],
                eps=1.0e-08,
                fused=True,
                keys_to_select=[
                    "moe_gen",
                    "time_embedder",
                    "vae2llm",
                    "llm2vae",
                    "action2llm",
                    "llm2action",
                    "action_modality_embed",
                ],
                lr=2.0e-04,
                lr_multipliers={
                    "action2llm": 5.0,
                    "llm2action": 5.0,
                    "action_modality_embed": 5.0,
                },
                optimizer_type="FusedAdam",
                weight_decay=0.05,
            ),
            scheduler=dict(
                lr_scheduler_type="LambdaLinear",
                cycle_lengths=[100],
                f_max=[0.4],
                f_min=[0.0],
                f_start=[0.0],
                verbosity_interval=0,
                warm_up_steps=[0],
            ),
            trainer=dict(
                distributed_parallelism="fsdp",
                grad_accum_iter=1,
                logging_iter=1,
                max_iter=100,
                max_val_iter=None,
                run_validation=False,
                run_validation_on_start=False,
                save_zero_checkpoint=False,
                seed=42,
                timeout_period=999999999,
                validation_iter=100,
                compile_config=dict(recompile_limit=8, use_duck_shape=False),
                cudnn=dict(benchmark=True, deterministic=False),
                ddp=dict(
                    broadcast_buffers=True,
                    find_unused_parameters=False,
                    static_graph=True,
                ),
                grad_scaler_args=dict(enabled=False),
                callbacks=dict(
                    dataloader_speed=dict(every_n=100, save_s3=False, step_size=1),
                    device_monitor=dict(
                        every_n=200,
                        log_memory_detail=True,
                        save_s3=False,
                        step_size=1,
                        upload_every_n_mul=5,
                    ),
                    grad_clip=dict(clip_norm=1.0, force_finite=True),
                    heart_beat=dict(
                        every_n=200,
                        save_s3=False,
                        step_size=1,
                        update_interval_in_minute=20,
                    ),
                    iter_speed=dict(
                        every_n=1, hit_thres=50, save_s3=False, save_s3_every_log_n=500
                    ),
                    low_precision=dict(update_iter=1),
                    manual_gc=dict(every_n=5, gc_level=1, warm_up=1),
                    param_count=dict(save_s3=False),
                    skip_nan_step=dict(max_consecutive_nan=100),
                    training_stats=dict(log_freq=100),
                ),
            ),
            checkpoint=dict(
                broadcast_via_filesystem=False,
                dcp_async_mode_enabled=False,
                enable_gcs_patch_in_boto3=False,
                keys_not_to_resume=[],
                keys_to_skip_loading=[
                    "net_ema.",
                    "action2llm",
                    "llm2action",
                    "action_modality_embed",
                    "action_pos_embed",
                ],
                load_ema_to_reg=False,
                load_path="???",
                load_training_state=False,
                only_load_scheduler_state=False,
                save_iter=100,
                strict_resume=False,
                verbose=True,
                hf_export=dict(
                    enabled=False,
                    export_every_n=1,
                    hf_repo_id=None,
                    upload_to_object_store=dict(
                        bucket="", credentials="", enabled=False
                    ),
                ),
                jit=dict(
                    device="cuda",
                    dtype="bfloat16",
                    enabled=False,
                    input_shape=None,
                    strict=True,
                ),
                load_from_object_store=dict(bucket="", credentials="", enabled=False),
                save_to_object_store=dict(bucket="", credentials="", enabled=False),
            ),
            dataloader_train=L(PackingDataLoader)(
                audio_sample_rate=48000,
                dataset_name="laxe_codec",
                max_samples_per_batch=128,
                max_sequence_length=None,
                patch_spatial=2,
                sound_latent_fps=0,
                tokenizer_spatial_compression_factor=16,
                tokenizer_temporal_compression_factor=4,
                dataloader=L(RankPartitionedDataLoader)(
                    batch_size=16,
                    in_order=False,
                    num_workers=16,
                    persistent_workers=True,
                    pin_memory=True,
                    prefetch_factor=2,
                    sampler=None,
                    datasets=dict(),
                ),
            ),
            dataloader_val=None,
            upload_reproducible_setup=False,
        ),
        flags={"allow_objects": True},
    )


def laxe_codec_base() -> LazyDict:
    """The codec recipe without dataset entries."""
    exp = _nano_base()
    model_cfg = exp["model"]["config"]
    model_cfg["max_num_tokens_after_packing"] = -1
    model_cfg["rectified_flow_training_config"]["loss_scale"] = 10.0

    dl = exp["dataloader_train"]["dataloader"]
    dl["batch_size"] = 1
    dl["num_workers"] = 8
    dl["in_order"] = True
    dl["prefetch_factor"] = 2
    exp["trainer"]["callbacks"]["dataloader_state"] = L(ActionDataLoaderStateCallback)(
        log_every_n=500,
    )
    exp["trainer"]["callbacks"]["tensorboard"] = {"grad_norm_every_n": 1}

    # Latent action encoder: a 17-frame clip (first, last and three intermediate instants of every
    # camera) encoded into one continuous latent token; LoRA on the decoder trunk.
    latent_action = {
        "enabled": True,
        "num_latent_tokens": 1,
        "null_rate": 0.0,
        "p_drop_aux_views": 0.0,
        "p_drop_mid_frames": 0.0,
        "core_max_pixels": 114688,
        "aux_max_pixels": 57344,
        "num_aux_views": 4,
        "num_mid_frames": 3,
        "omit_withheld": True,
        "packed": True,
        "per_view_drop": True,
        "per_view_keep_all": False,
        "num_frames": 17,
    }
    model_cfg["vlm_config"]["pretrained_weights"]["enable_gcs_patch_in_boto3"] = False
    model_cfg["vlm_config"]["tokenizer"] = L(Qwen3VLProcessor)(
        name="${oc.env:QWEN_VL_PATH}",
        credentials=None,
        bucket="",
    )
    model_cfg["vlm_config"]["model_instance"]["config"]["include_visual"] = True
    model_cfg["lora_enabled"] = True
    model_cfg["lora_target_modules"] = (
        "q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen,"
        "q_proj,k_proj,v_proj,o_proj"
    )
    model_cfg["lora_rank"] = 64
    model_cfg["lora_alpha"] = 128
    model_cfg["lora_keep_trainable"] = [
        "time_embedder",
        "vae2llm",
        "llm2vae",
        "action2llm",
        "llm2action",
        "action_modality_embed",
    ]

    opt = exp["optimizer"]
    opt["keys_to_select"] = list(opt["keys_to_select"]) + ["lora_", "latent_encoder"]
    opt["lr_multipliers"] = {
        "action2llm": 1.0,
        "llm2action": 1.0,
        "action_modality_embed": 1.0,
        "latent_encoder": 1.0,
        "time_embedder": 0.25,
        "vae2llm": 0.25,
        "llm2vae": 0.25,
    }
    opt["disable_weight_decay_for_1d_params"] = True
    exp["checkpoint"]["keys_to_skip_loading"] = list(
        exp["checkpoint"]["keys_to_skip_loading"]
    ) + ["latent_encoder", "lora_"]

    # 17-frame clips.
    model_cfg["latent_action"] = latent_action
    model_cfg["tokenizer"]["encode_exact_durations"] = [latent_action["num_frames"]]
    return exp
