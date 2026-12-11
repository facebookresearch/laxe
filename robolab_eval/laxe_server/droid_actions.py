# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""DROID actions for RoboLab in the aligned action layout: conditioning row 0 and the executed gripper.

Row 0 (66 channels, raw) for a RoboLab state:

    [10:19]  grip-centre pose (Robotiq ``base_link`` + 0.145 m, shared tool frame), DROID frame
    [19]     the last gripper command the env executed, binary (0 at reset)
    [20:48]  relative block, anchored on the episode's first observation
    [48:55]  measured joints
    [55:64]  commanded pose = the measured pose at row 0
    [64:66]  measured gripper closure on both native gripper channels
"""

from __future__ import annotations

from typing import Any

import numpy as np
from laxe_server.protocol import (
    DROID_ACTION_WIDTH,
    GRIPPER_CHANNEL,
    JOINT_SLICE,
    LAST_GRIPPER_FIELD,
)

DOMAIN = "droid_aligned"
# Rz(-90 deg), wxyz: RoboLab end-effector frame -> DROID end-effector frame.
EEF_TO_DROID_ROT = np.array([np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)])
# The level at which ch 19 row 0 binarises the last executed command (the training reader's).
GRIP_INTENT_LEVEL = 0.5
STATE_FIELDS = {
    "eef_pos": 3,
    "eef_quat": 4,
    "gripper_position": 1,
    "joint_position": 7,
    "episode_anchor_pos3": 3,
    "episode_anchor_quat_wxyz": 4,
    "episode_anchor_joint7": 7,
    LAST_GRIPPER_FIELD: 1,
}


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product ``q1 * q2`` of wxyz quaternions."""
    q1 = np.asarray(q1, dtype=np.float64).reshape(-1, 4)
    q2 = np.asarray(q2, dtype=np.float64).reshape(-1, 4)
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def droid_frame_quat(q_wxyz: np.ndarray) -> np.ndarray:
    """RoboLab ``eef_quat`` (wxyz) -> the DROID-convention quaternion (wxyz)."""
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(1, 4)
    return quat_mul_wxyz(q, EEF_TO_DROID_ROT[None, :])[0]


def robolab_tool_kwargs() -> dict[str, Any]:
    """``droid_shared_block`` tool transform for a RoboLab pose (Robotiq ``base_link`` -> grip centre)."""
    from cosmos_framework.data.generator.action.tool_frames import (
        ROBOLAB_ROBOTIQ_2F85,
        ROBOTIQ_ON_FLANGE_ROT_DEG,
    )

    return {
        "tool_offset": -ROBOLAB_ROBOTIQ_2F85.vector(),
        "tool_rot_deg": float(ROBOTIQ_ON_FLANGE_ROT_DEG),
    }


def check_layout_constants() -> None:
    """Refuse a cosmos_framework whose DROID action layout differs from the wire constants."""
    from cosmos_framework.data.generator.action.datasets.droid_aligned_dataset import (
        DROID_ACTION_DIM,
        GRIP_CHANNEL,
        NATIVE_JOINT_SLICE,
    )
    from cosmos_framework.data.generator.action.domain_utils import get_action_dim

    got = (
        int(DROID_ACTION_DIM),
        int(get_action_dim(DOMAIN)),
        (NATIVE_JOINT_SLICE.start, NATIVE_JOINT_SLICE.stop),
        int(GRIP_CHANNEL),
    )
    want = (DROID_ACTION_WIDTH, DROID_ACTION_WIDTH, tuple(JOINT_SLICE), GRIPPER_CHANNEL)
    if got != want:
        raise SystemExit(
            f"cosmos_framework's DROID action layout (width, domain width, joints, gripper) is {got}, "
            f"the server serves {want}"
        )


def read_state(state: dict[str, Any]) -> dict[str, np.ndarray]:
    """``state[k]`` as float64 vectors of the widths row 0 needs."""
    if not isinstance(state, dict):
        raise TypeError(f"state must be a dict, got {type(state).__name__}")
    out = {}
    for key, width in STATE_FIELDS.items():
        if key not in state:
            raise ValueError(f"state is missing {key!r}")
        v = np.asarray(state[key], dtype=np.float64).reshape(-1)
        if v.shape[0] != width:
            raise ValueError(
                f"state[{key!r}] has {v.shape[0]} values, expected {width}"
            )
        out[key] = v
    return out


def droid_row0(
    *,
    pos3: np.ndarray,
    quat_wxyz: np.ndarray,
    gripper: float,
    joint7: np.ndarray,
    episode_anchor: dict[str, Any],
    last_gripper_cmd: float,
) -> np.ndarray:
    """The raw DROID row 0 [66]; ``quat_wxyz`` and the anchor's quaternion are DROID-convention."""
    from cosmos_framework.data.generator.action.datasets.aligned_action import (
        REL_SLICE,
        relative_block,
        RelativeAnchor,
    )
    from cosmos_framework.data.generator.action.datasets.droid_aligned_dataset import (
        ABS_RIGHT_SLICE,
        CMD_SLICE,
        droid_shared_block,
        GRIP_CHANNEL,
        grip_channel,
        NATIVE_GRIP_CMD_SLICE,
        NATIVE_GRIP_MEAS_SLICE,
        NATIVE_JOINT_SLICE,
    )
    from cosmos_framework.data.generator.action.pose_utils import convert_rotation

    if episode_anchor is None:
        raise ValueError("row 0 needs the episode anchor (the episode's first state)")
    for key in ("pos3", "quat_wxyz", "joint7"):
        if key not in episode_anchor:
            raise ValueError(f"episode_anchor is missing {key!r}")
    if last_gripper_cmd is None:
        raise ValueError("row 0 needs the last executed gripper command (0 at reset)")
    tool = robolab_tool_kwargs()

    def align(
        p3: Any, q4: Any, grip: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pose -> (shared block [10], grip-centre position [1, 3], grip-centre quaternion wxyz [1, 4])."""
        p3 = np.asarray(p3, dtype=np.float64).reshape(1, 3)
        q4 = np.asarray(q4, dtype=np.float64).reshape(1, 4)
        euler = np.asarray(
            convert_rotation(q4, input_format="quat_wxyz", output_format="euler_xyz"),
            dtype=np.float64,
        ).reshape(1, 3)
        s10 = np.asarray(
            droid_shared_block(
                np.concatenate([p3, euler], axis=-1),
                grip_channel(float(grip), np.zeros(0, dtype=np.float64), 1),
                **tool,
            ),
            dtype=np.float64,
        ).reshape(-1)
        q_grip = np.asarray(
            convert_rotation(
                s10[3:9].reshape(1, 6), input_format="rot6d", output_format="quat_wxyz"
            ),
            dtype=np.float64,
        ).reshape(1, 4)
        return s10, s10[0:3].reshape(1, 3), q_grip

    joint7 = np.asarray(joint7, dtype=np.float64).reshape(-1)
    shared10, cur_pos, cur_quat = align(pos3, quat_wxyz, gripper)
    _, anc_pos, anc_quat = align(
        episode_anchor["pos3"], episode_anchor["quat_wxyz"], 0.0
    )
    rel = relative_block(
        1,
        quat_order="wxyz",
        anchor=RelativeAnchor(
            right_pos=anc_pos.reshape(3),
            right_quat=anc_quat.reshape(4),
            right_joint=np.asarray(episode_anchor["joint7"], dtype=np.float64).reshape(
                -1
            ),
        ),
        right_pos=cur_pos,
        right_quat=cur_quat,
        right_joint=joint7.reshape(1, -1),
    )

    row = np.zeros(DROID_ACTION_WIDTH, dtype=np.float32)
    row[ABS_RIGHT_SLICE] = shared10.astype(np.float32)
    row[GRIP_CHANNEL] = float(float(last_gripper_cmd) >= GRIP_INTENT_LEVEL)
    row[REL_SLICE] = np.asarray(rel.values, dtype=np.float32).reshape(-1)
    row[NATIVE_JOINT_SLICE] = joint7[:7]
    row[CMD_SLICE] = shared10[:9].astype(np.float32)
    row[NATIVE_GRIP_CMD_SLICE.start] = np.float32(shared10[9])
    row[NATIVE_GRIP_MEAS_SLICE.start] = np.float32(shared10[9])
    return row


def row0_and_valid(state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Raw row 0 [66] and its ``action_valid`` [1, 66], cross-checked against the training assembler."""
    from cosmos_framework.data.generator.action.datasets.droid_aligned_dataset import (
        ABS_RIGHT_SLICE,
        CMD_SLICE,
        droid_aligned_action,
        droid_shared_block,
        grip_channel,
        NATIVE_GRIP_CMD_SLICE,
        NATIVE_JOINT_SLICE,
    )
    from cosmos_framework.data.generator.action.pose_utils import convert_rotation

    s = read_state(state)
    last = float(s[LAST_GRIPPER_FIELD][0])
    q_anchor = droid_frame_quat(s["episode_anchor_quat_wxyz"])
    row = droid_row0(
        pos3=s["eef_pos"],
        quat_wxyz=droid_frame_quat(s["eef_quat"]),
        gripper=float(s["gripper_position"][0]),
        joint7=s["joint_position"],
        episode_anchor={
            "pos3": s["episode_anchor_pos3"],
            "quat_wxyz": q_anchor,
            "joint7": s["episode_anchor_joint7"],
        },
        last_gripper_cmd=last,
    )

    euler = np.asarray(
        convert_rotation(
            q_anchor.reshape(1, 4), input_format="quat_wxyz", output_format="euler_xyz"
        ),
        dtype=np.float64,
    ).reshape(1, 3)
    anchor_pose = np.asarray(
        droid_shared_block(
            np.concatenate([s["episode_anchor_pos3"].reshape(1, 3), euler], axis=-1),
            grip_channel(0.0, np.zeros(0, dtype=np.float64), 1),
            **robolab_tool_kwargs(),
        ),
        dtype=np.float64,
    ).reshape(-1)[:9]
    shared = row[ABS_RIGHT_SLICE].copy()
    shared[-1] = row[NATIVE_GRIP_CMD_SLICE.start]
    ref, valid = droid_aligned_action(
        shared_right=shared[None],
        native_joint=row[None, NATIVE_JOINT_SLICE],
        measured_joint=s["joint_position"].reshape(1, -1),
        cmd_pose=row[None, CMD_SLICE],
        anchor_pose=anchor_pose,
        anchor_joint=s["episode_anchor_joint7"],
        last_gripper_cmd=last,
    )
    gap = float(np.abs(np.asarray(ref[0], dtype=np.float64) - row).max())
    if gap > 1e-4:
        raise RuntimeError(
            f"row 0 and the training assembler droid_aligned_action disagree by {gap:.3g}"
        )
    return row, np.asarray(valid, dtype=np.float32)


def executed_gripper(actions: np.ndarray, threshold: float) -> np.ndarray:
    """``[T]`` binary closing command from the decoded gripper intent (ch 19): close iff >= ``threshold``."""
    a = np.asarray(actions)
    return (a[:, GRIPPER_CHANNEL] >= float(threshold)).astype(np.float32)
