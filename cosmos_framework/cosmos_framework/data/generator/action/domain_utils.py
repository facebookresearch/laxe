# Copyright (c) Meta Platforms, Inc. and affiliates.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Domain ID helpers for cross-embodiment action datasets."""

EMBODIMENT_TO_DOMAIN_ID: dict[str, int] = {
    "no_action": 0,
    "av": 1,
    "camera_pose": 2,
    "hand_pose": 3,
    "pusht": 4,
    "libero": 5,
    "umi": 6,
    "bridge_orig_lerobot": 7,
    "droid_lerobot": 8,
    "robomind-franka": 8,  # Both Droid and RoboMIND-Franka are using robotiq and franka
    "embodiment_b": 9,
    "robomind-franka-dual": 12,
    "robomind-ur": 13,
    "agibotworld": 15,
    "embodiment_c_gripper": 15,
    "embodiment_c_gripper_ext": 15,
    "xdof_yam": 16,
    "molmoact2_yam": 16,  # MolmoAct2 uses the same YAM 20D FK action contract
    "abc_yam": 16,  # ABC uses the same YAM 20D FK action contract
    "robocasa365_lerobot": 22,
    "fractal": 20,
    "drawanything": 21,
    "egodex": 28,
    "droid_aligned": 30,
    "robocasa365_aligned": 31,
    "human2robot_aligned": 32,
    "robotwin_aligned": 33,
    "egodex_aligned": 34,
    "libero_aligned": 35,
    "oxe_bridge_aligned": 36,
    "robodojo_sim_aligned": 37,
    "agibot_aligned": 38,
    "humangen_human_aligned": 39,
    "interna1_aligned": 40,
    "robocoin_aligned": 41,
    "robomind_agilex_aligned": 42,
    "robomind_franka_1rgb_aligned": 43,
    "robomind_franka_3rgb_aligned": 44,
    "robomind_tienkung_aligned": 45,
    "robomind_ur_aligned": 46,
    "robotwin_humangen_aligned": 47,
    "robodojo_real_aligned": 48,
}


EMBODIMENT_TO_RAW_ACTION_DIM: dict[str, int] = {
    "av": 9,
    "camera_pose": 9,
    "pusht": 2,
    "umi": 10,
    "bridge_orig_lerobot": 10,
    "robocasa365_lerobot": 15,
    "droid_lerobot": 10,
    "robomind-franka": 10,
    "robomind-franka-dual": 20,
    "robomind-ur": 10,
    "embodiment_b": 30,
    "agibotworld": 29,
    "embodiment_c_gripper": 29,
    "embodiment_c_gripper_ext": 29,
    "xdof_yam": 20,
    "molmoact2_yam": 20,
    "abc_yam": 20,
    "fractal": 10,
    "drawanything": 3,
    "egodex": 29,
    "droid_aligned": 66,
    "robocasa365_aligned": 67,
    "human2robot_aligned": 64,
    "robotwin_aligned": 62,
    "egodex_aligned": 59,
    "libero_aligned": 56,
    "oxe_bridge_aligned": 56,
    "robodojo_sim_aligned": 64,
    "agibot_aligned": 68,
    "humangen_human_aligned": 49,
    "interna1_aligned": 66,
    "robocoin_aligned": 96,
    "robomind_agilex_aligned": 62,
    "robomind_franka_1rgb_aligned": 56,
    "robomind_franka_3rgb_aligned": 56,
    "robomind_tienkung_aligned": 64,
    "robomind_ur_aligned": 55,
    "robotwin_humangen_aligned": 50,
    "robodojo_real_aligned": 76,
    # NOTE: ``libero`` (7/10/13 depending on ``rotation_space``) and ``hand_pose``
    # (variable with ``keypoint_option`` and ``rotation_format``) are absent
    # because their raw width is set per-dataset at construction time. Inference
    # in inverse_dynamics/WAM modes is not supported for these domains until
    # canonical widths are added here.
}


def get_domain_id(embodiment_type: str) -> int:
    """Get the domain ID for a given embodiment type."""
    key = embodiment_type.lower().strip()
    if key not in EMBODIMENT_TO_DOMAIN_ID:
        raise KeyError(
            f"Unknown embodiment type: {embodiment_type!r}. "
            f"Available embodiments: {sorted(EMBODIMENT_TO_DOMAIN_ID.keys())}"
        )
    return EMBODIMENT_TO_DOMAIN_ID[key]


def get_action_dim(embodiment_type: str) -> int:
    """Get the raw action dimension for a given embodiment type."""
    key = embodiment_type.lower().strip()
    if key not in EMBODIMENT_TO_RAW_ACTION_DIM:
        raise KeyError(
            f"Unknown embodiment type: {embodiment_type!r}. "
            f"Available embodiments: {sorted(EMBODIMENT_TO_RAW_ACTION_DIM.keys())}"
        )
    return EMBODIMENT_TO_RAW_ACTION_DIM[key]


def is_valid_domain_name(embodiment_type: str) -> bool:
    """Check if the given embodiment type is recognized."""
    key = embodiment_type.lower().strip()
    return key in EMBODIMENT_TO_RAW_ACTION_DIM
