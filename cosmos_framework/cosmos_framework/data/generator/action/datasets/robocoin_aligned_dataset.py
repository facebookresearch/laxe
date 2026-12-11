# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboCOIN in the aligned action layout, 96 channels (48 shared + 18 native ``eef_sim_pose`` + 2 raw open_scale + 14 raw joints + 14 rig extras)."""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from cosmos_framework.data.generator.action.action_normalization import (
    normalizer_stats_dir,
)
from cosmos_framework.data.generator.action.action_spec import (
    ActionSpec,
    build_action_spec,
    Joint,
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    ABS_LEFT_SLICE,
    ABS_RIGHT_SLICE,
    blank_pose_channels,
    blank_unobserved_arm,
    GripSignal,
    NATIVE_SLICE,
    REL_JOINT_DIM,
    REL_SLICE,
    relative_block,
    RelativeAnchor,
    RelativeBlock,
    shared_spec_blocks,
    SHARED_ACTION_DIM,
    action_valid,
    ACTION_BLOCK_BOUNDS,
)
from cosmos_framework.data.generator.action.datasets.aligned_gripper import (
    episode_intent,
    EpisodeIntentCache,
    intent_at,
    Rise,
    Rule,
    Threshold,
)
from cosmos_framework.data.generator.action.datasets.base_dataset import (
    ActionBaseDataset,
)
from cosmos_framework.data.generator.action.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.pose_utils import convert_rotation
from cosmos_framework.data.generator.action.tool_frames import (
    AGIBOT_OMNIPICKER,
    GripCentre,
    HouseRotation,
    PIPER,
    ROT_AGIBOT_END_LINK,
    ROT_GALAXEA_R1_LAST_LINK,
    ROT_GENIESIM_PIPER_LINK6,
    ROT_REALMAN_RM75_DH7,
    to_grip_centre_quat,
    to_house_rotation,
)
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

logger: logging.Logger = logging.getLogger(__name__)

# Bounded thread pool and read-ahead window for reading episode parquets during index construction.
_INDEX_READER_THREADS = 4
_INDEX_MAX_IN_FLIGHT = 64


MEMBER_NAME: str = "robocoin"

ALIGNED_DOMAIN_NAME: str = "robocoin_aligned"

ALIGNED_STATS_NAME: str = "robocoin_aligned_stats.json"


POSE_COLUMN_STATE: str = "eef_sim_pose_state"
POSE_COLUMN_ACTION: str = "eef_sim_pose_action"
GRIPPER_COLUMN_STATE: str = "gripper_open_scale_state"
GRIPPER_COLUMN_ACTION: str = "gripper_open_scale_action"

ARM_POSE_WIDTH: int = 6
SRC_POSE_WIDTH: int = 2 * ARM_POSE_WIDTH
_POSE_POS: slice = slice(0, 3)
_POSE_ORI: slice = slice(3, ARM_POSE_WIDTH)

SRC_ARM_A: slice = slice(0, ARM_POSE_WIDTH)
SRC_ARM_B: slice = slice(ARM_POSE_WIDTH, SRC_POSE_WIDTH)

EULER_CONVENTION: str = "euler_xyz"
QUAT_ORDER: str = "xyzw"

SIDES: tuple[str, str] = ("left", "right")

STATE_FEATURE: str = "observation.state"
ACTION_FEATURE: str = "action"


CORE_VIEW: str = "core"
LEFT_WRIST_VIEW: str = "left_wrist"
RIGHT_WRIST_VIEW: str = "right_wrist"

VIDEO_ROLES: tuple[str, str, str] = (CORE_VIEW, LEFT_WRIST_VIEW, RIGHT_WRIST_VIEW)
ALL_VIDEO_KEYS: tuple[str, str, str] = VIDEO_ROLES

AUX_ROLES: tuple[str, ...] = VIDEO_ROLES[1:]

VIEW_PHRASE: dict[str, str] = {
    CORE_VIEW: "a fixed camera above and in front of the workspace, showing both arms and the scene",
    LEFT_WRIST_VIEW: "a camera mounted on the left arm's wrist, looking out along its gripper",
    RIGHT_WRIST_VIEW: "a camera mounted on the right arm's wrist, looking out along its gripper",
}

_SINGLE_VIEWPOINT: dict[str, str] = {
    CORE_VIEW: "third_person_view",
    LEFT_WRIST_VIEW: "wrist_view",
    RIGHT_WRIST_VIEW: "wrist_view",
}

_WRIST_HIDES_SOURCE_ARM: dict[str, str] = {
    LEFT_WRIST_VIEW: "right",
    RIGHT_WRIST_VIEW: "left",
}

DEFAULT_VIEW_HW: tuple[int, int] = (288, 384)

VIEW_HW_16_9: tuple[int, int] = (288, 512)

DEFAULT_FPS: float = 10.0

_SOURCE_FPS_KEY: str = "fps"
_CHUNKS_SIZE_KEY: str = "chunks_size"
_DEFAULT_CHUNKS_SIZE: int = 1000

FPS_MISMATCH_POLICIES: tuple[str, str] = ("raise", "skip")


NATIVE_POSE_ARM_WIDTH: int = 3 + 6
NATIVE_DIM: int = 2 * NATIVE_POSE_ARM_WIDTH
NATIVE_GRIP_DIM: int = 2
NATIVE_JOINT_ARM_WIDTH: int = REL_JOINT_DIM
NATIVE_JOINT_DIM: int = 2 * NATIVE_JOINT_ARM_WIDTH
NATIVE_RIG_EXTRA_DIM: int = 14
ROBOCOIN_ACTION_DIM: int = (
    SHARED_ACTION_DIM
    + NATIVE_DIM
    + NATIVE_GRIP_DIM
    + NATIVE_JOINT_DIM
    + NATIVE_RIG_EXTRA_DIM
)
NATIVE_GRIP_LEFT: int = SHARED_ACTION_DIM + NATIVE_DIM
NATIVE_GRIP_RIGHT: int = NATIVE_GRIP_LEFT + 1
NATIVE_JOINT_LEFT: slice = slice(
    NATIVE_GRIP_RIGHT + 1, NATIVE_GRIP_RIGHT + 1 + NATIVE_JOINT_ARM_WIDTH
)
NATIVE_JOINT_RIGHT: slice = slice(
    NATIVE_JOINT_LEFT.stop, NATIVE_JOINT_LEFT.stop + NATIVE_JOINT_ARM_WIDTH
)
NATIVE_RIG_EXTRA: slice = slice(
    NATIVE_JOINT_RIGHT.stop, NATIVE_JOINT_RIGHT.stop + NATIVE_RIG_EXTRA_DIM
)

GRIP_THRESHOLD: float = 0.5
GRIP_RISE_DELTA: float = 0.10
GRIP_RISE_WINDOW_S: float = 0.5
GRIP_INIT_CLOSURE: float = 0.5
GRIP_INIT_CLOSURE_BY_COLLECTION: dict[str, float] = {"RoboCOIN_Cobot_0": 0.84}
GRIP_CHANNELS: tuple[int, int] = (ABS_LEFT_SLICE.stop - 1, ABS_RIGHT_SLICE.stop - 1)

GRIP_NEXT_FRAME_PARTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("RoboCOIN_Cobot_1", f"Cobot_Magic_{task}")
        for task in (
            "cube_reset",
            "mobile_cube",
            "mobile_cube_blackboard",
            "move_beverage",
            "move_plate",
            "move_the_ball",
            "move_the_ball_interference",
            "place_square_pyramid",
            "pour_water_bottle",
            "pushing_magnet",
        )
    }
    | {("RoboCOIN_RMC", f"RMC-AIDA-L_{task}") for task in ("fold_towel", "pour_tea")}
    | {
        ("RoboCOIN_Split_aloha", f"Split_aloha_{task}")
        for task in ("pour_rice", "wipe_the_table")
    }
    | {
        ("RoboCOIN_Tianqin_A2", f"Tianqin_A2_{task}")
        for task in ("box_storage_part", "container_storage_graphics_card")
    }
    | {
        ("RoboCOIN_alpha_bot", f"alpha_bot_2_{task}")
        for task in (
            "item_reversal",
            "move_the_table",
            "operate_the_microwave_oven",
            "press_the_button_a",
            "recover_after_touching_an_obstacle",
            "stack_building_blocks",
            "sticker",
        )
    }
)

NATIVE_LEFT_POS: slice = slice(0, 3)
NATIVE_LEFT_ROT: slice = slice(3, NATIVE_POSE_ARM_WIDTH)
NATIVE_RIGHT_POS: slice = slice(NATIVE_POSE_ARM_WIDTH, NATIVE_POSE_ARM_WIDTH + 3)
NATIVE_RIGHT_ROT: slice = slice(NATIVE_POSE_ARM_WIDTH + 3, NATIVE_DIM)

_NATIVE_ARM: dict[str, tuple[slice, ...]] = {
    "left": (
        slice(
            SHARED_ACTION_DIM + NATIVE_LEFT_POS.start, SHARED_ACTION_DIM + NATIVE_LEFT_ROT.stop
        ),
        slice(NATIVE_GRIP_LEFT, NATIVE_GRIP_LEFT + 1),
        NATIVE_JOINT_LEFT,
    ),
    "right": (
        slice(
            SHARED_ACTION_DIM + NATIVE_RIGHT_POS.start,
            SHARED_ACTION_DIM + NATIVE_RIGHT_ROT.stop,
        ),
        slice(NATIVE_GRIP_RIGHT, NATIVE_GRIP_RIGHT + 1),
        NATIVE_JOINT_RIGHT,
    ),
}


@dataclass(frozen=True)
class RobocoinCollection:
    """One RoboCOIN collection and its per-collection conversion settings."""

    key: str
    swap_arms: bool = False
    has_gripper: bool = True
    binary_command: bool = False
    non_arm_joints: tuple[int, ...] = ()
    grip_centre: GripCentre | None = None
    house_rotation: HouseRotation | None = None

    @property
    def left_source(self) -> slice:
        """Which half of the SOURCE pose row is physically the left arm."""
        return SRC_ARM_B if self.swap_arms else SRC_ARM_A

    @property
    def right_source(self) -> slice:
        return SRC_ARM_A if self.swap_arms else SRC_ARM_B

    def source_side(self, side: str) -> str:
        """The label the SOURCE uses for the arm that is physically ``side``."""
        if side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}; got {side!r}")
        if not self.swap_arms:
            return side
        return "right" if side == "left" else "left"

    def source_column(self, side: str) -> int:
        """Column of ``gripper_open_scale_*`` holding the arm that is physically ``side``."""
        return SIDES.index(self.source_side(side))


def _collections() -> tuple[RobocoinCollection, ...]:
    """The eleven collections."""
    return (
        RobocoinCollection("RoboCOIN_AIRBOT", has_gripper=False),
        RobocoinCollection(
            "RoboCOIN_AgiBot",
            grip_centre=AGIBOT_OMNIPICKER,
            house_rotation=ROT_AGIBOT_END_LINK,
            binary_command=True,
        ),
        RobocoinCollection(
            "RoboCOIN_Cobot_0",
            grip_centre=PIPER,
            house_rotation=ROT_GENIESIM_PIPER_LINK6,
        ),
        RobocoinCollection(
            "RoboCOIN_Cobot_1",
            grip_centre=PIPER,
            house_rotation=ROT_GENIESIM_PIPER_LINK6,
        ),
        RobocoinCollection(
            "RoboCOIN_Cobot_2",
            grip_centre=PIPER,
            house_rotation=ROT_GENIESIM_PIPER_LINK6,
        ),
        RobocoinCollection("RoboCOIN_R1_0", house_rotation=ROT_GALAXEA_R1_LAST_LINK),
        RobocoinCollection(
            "RoboCOIN_R1_1",
            non_arm_joints=(7,),
            binary_command=True,
            house_rotation=ROT_GALAXEA_R1_LAST_LINK,
        ),
        RobocoinCollection("RoboCOIN_RMC", house_rotation=ROT_REALMAN_RM75_DH7),
        RobocoinCollection(
            "RoboCOIN_Split_aloha",
            grip_centre=PIPER,
            house_rotation=ROT_GENIESIM_PIPER_LINK6,
        ),
        RobocoinCollection("RoboCOIN_Tianqin_A2", swap_arms=True),
        RobocoinCollection("RoboCOIN_alpha_bot"),
    )


def collections() -> dict[str, RobocoinCollection]:
    """``key -> RobocoinCollection`` for all eleven."""
    return {c.key: c for c in _collections()}


def collection_for(key: str) -> RobocoinCollection:
    """Look up a collection, raising on an unknown key."""
    table = collections()
    if key not in table:
        raise KeyError(
            f"unknown RoboCOIN collection {key!r}; known keys are {sorted(table)}. Add a row to "
            "`_collections` with its measured `swap_arms` and `has_gripper` rather than letting it "
            "inherit a default."
        )
    return table[key]


@dataclass(frozen=True)
class RigExtra:
    """One rig-extra native slot: a column of ``observation.state`` / ``action`` read by NAME."""

    name: str
    side: str | None = None
    state_only: bool = False

    def column(self, collection: RobocoinCollection) -> str:
        return (
            self.name
            if self.side is None
            else self.name.format(side=collection.source_side(self.side))
        )


def _rig_extra_table() -> dict[str, tuple[RigExtra | None, ...]]:
    """``collection -> 14 slots`` (None = unused)."""

    def hand(side: str) -> tuple[RigExtra, ...]:
        return tuple(
            RigExtra(f"{{side}}_hand_joint_{i}_rad", side) for i in range(1, 8)
        )

    def eef(side: str) -> tuple[RigExtra, ...]:
        return tuple(
            RigExtra(f"{{side}}_eef_{q}", side)
            for q in ("pos_x_m", "pos_y_m", "pos_z_m")
            + ("rot_euler_x_rad", "rot_euler_y_rad", "rot_euler_z_rad")
        )

    raw_grip = (
        RigExtra("{side}_gripper_open", "left"),
        RigExtra("{side}_gripper_open", "right"),
    )
    gripper_only = (None,) * 12 + raw_grip
    published_pose = eef("left") + eef("right") + raw_grip
    base_pose = tuple(
        RigExtra(n, state_only=True)
        for n in ("robot_pos_x_m", "robot_pos_y_m", "robot_pos_z_m")
        + ("robot_quat_x", "robot_quat_y", "robot_quat_z", "robot_quat_w")
    )
    body = tuple(
        RigExtra(n)
        for n in ("waist_yaw_rad", "waist_pitch_rad", "head_yaw_rad", "head_pitch_rad")
    )
    return {
        "RoboCOIN_AIRBOT": hand("left") + hand("right"),
        "RoboCOIN_AgiBot": body + base_pose + (None,) + raw_grip,
        "RoboCOIN_Cobot_0": gripper_only,
        "RoboCOIN_Cobot_1": published_pose,
        "RoboCOIN_Cobot_2": gripper_only,
        "RoboCOIN_R1_0": gripper_only,
        "RoboCOIN_R1_1": gripper_only,
        "RoboCOIN_RMC": published_pose,
        "RoboCOIN_Split_aloha": published_pose,
        "RoboCOIN_Tianqin_A2": (RigExtra("robot_joint_3_rad"),)
        + (None,) * 11
        + raw_grip,
        "RoboCOIN_alpha_bot": published_pose,
    }


def rig_extra_specs(collection: RobocoinCollection) -> tuple[RigExtra | None, ...]:
    """The collection's 14 rig-extra slots, in order."""
    specs = _rig_extra_table()[collection.key]
    if len(specs) != NATIVE_RIG_EXTRA_DIM:
        raise AssertionError(
            f"{collection.key}: {len(specs)} rig-extra slots, not {NATIVE_RIG_EXTRA_DIM}"
        )
    return specs


def rig_extra_indices(
    collection: RobocoinCollection, state_names: list[str], action_names: list[str]
) -> tuple[list[int], list[int], list[bool]]:
    """Per slot: the state column, the action column, and whether rows 1..T read the STATE instead."""
    state_idx: list[int] = []
    action_idx: list[int] = []
    from_state: list[bool] = []
    for spec in rig_extra_specs(collection):
        name = None if spec is None else spec.column(collection)
        si = state_names.index(name) if name is not None and name in state_names else -1
        if name is not None and not spec.state_only and name in action_names:
            state_idx.append(si)
            action_idx.append(action_names.index(name))
            from_state.append(False)
        else:
            state_idx.append(si)
            action_idx.append(-1)
            from_state.append(si >= 0)
    return state_idx, action_idx, from_state


def gather_columns(arr: np.ndarray, idx: Sequence[int]) -> np.ndarray:
    """``arr[:, idx]`` with ``-1`` read as a column of zeros."""
    out = np.zeros((arr.shape[0], len(idx)), dtype=arr.dtype)
    for k, i in enumerate(idx):
        if i >= 0:
            out[:, k] = arr[:, i]
    return out


def rig_extra_side_slices(
    collection: RobocoinCollection, side: str
) -> tuple[slice, ...]:
    """The rig-extra channels (absolute indices) that belong to the physical arm ``side``."""
    return tuple(
        slice(NATIVE_RIG_EXTRA.start + k, NATIVE_RIG_EXTRA.start + k + 1)
        for k, spec in enumerate(rig_extra_specs(collection))
        if spec is not None and spec.side == side
    )


JOINT_ABS_LIMIT_RAD: float = 2.0 * float(np.pi)
JOINT_SPEED_LIMIT_RADPS: float = 12.0
HOLD_MIN_STEPS: int = 2
HOLD_RELEASE_LIMIT_RADPS: float = 3.0


def hold_jump(joints: np.ndarray, fps: float) -> bool:
    """``[F, J]`` one arm's joints at ``fps`` -> does an exact hold end in a step faster than the limit."""
    q = np.asarray(joints, dtype=np.float64)
    if q.shape[0] < HOLD_MIN_STEPS + 2:
        return False
    step = np.abs(np.diff(q, axis=0)).max(axis=1)
    held = np.concatenate([[False], step == 0.0, [False]]).astype(np.int8)
    starts = np.flatnonzero(np.diff(held) == 1)
    ends = np.flatnonzero(np.diff(held) == -1)
    limit = HOLD_RELEASE_LIMIT_RADPS / float(fps)
    return any(
        end - start >= HOLD_MIN_STEPS and end < step.size and step[end] > limit
        for start, end in zip(starts.tolist(), ends.tolist())
    )


def joint_guard(joints: np.ndarray, fps: float) -> str | None:
    """``[F, J]`` one arm's joints at the part's SOURCE ``fps`` -> the drop reason, or None."""
    q = np.asarray(joints, dtype=np.float64)
    if q.size == 0:
        return None
    if not np.isfinite(q).all() or float(np.abs(q).max()) > JOINT_ABS_LIMIT_RAD:
        return "joint_out_of_range"
    if q.shape[0] > 1 and float(
        np.abs(np.diff(q, axis=0)).max()
    ) > JOINT_SPEED_LIMIT_RADPS / float(fps):
        return "joint_jump"
    if hold_jump(q, fps):
        return "joint_hold_jump"
    return None


def joint_indices(
    names: list[str], source_side: str, exclude: Sequence[int] = ()
) -> list[int]:
    """Indices of ``{source_side}_arm_joint_<i>_rad`` inside a ``names`` list, ordered by ``<i>``."""
    prefix = f"{source_side}_arm_joint_"
    keys = [n for n in names if n.startswith(prefix) and n.endswith("_rad")]
    if not keys:
        raise ValueError(
            f"no {prefix}*_rad channels in the supplied names list; the relative joint block would "
            "be silently blank"
        )
    numbered = {int(n[len(prefix) : -len("_rad")]): n for n in keys}
    absent = [i for i in exclude if i not in numbered]
    if absent:
        raise ValueError(
            f"{[f'{prefix}{i}_rad' for i in absent]} listed as non-arm joints, but the schema has "
            f"only {sorted(numbered)}; re-measure the collection before changing the exclusion"
        )
    return [names.index(numbered[i]) for i in sorted(numbered) if i not in exclude]


def non_arm_joint_indices(
    names: list[str], source_side: str, exclude: Sequence[int]
) -> list[int]:
    """Indices of the EXCLUDED ``{source_side}_arm_joint_<i>_rad`` (``non_arm_joints``), ordered by ``<i>``."""
    prefix = f"{source_side}_arm_joint_"
    return [names.index(f"{prefix}{i}_rad") for i in sorted(exclude)]


@dataclass(frozen=True)
class RobocoinWindow:
    """One window's source streams, ROW-ALIGNED and still in SOURCE arm labelling."""

    pose: np.ndarray
    joint_a: np.ndarray
    joint_b: np.ndarray
    open_scale: np.ndarray | None = None
    extra_a: np.ndarray | None = None
    extra_b: np.ndarray | None = None
    rig_extra: np.ndarray | None = None
    rig_extra_valid: np.ndarray | None = None

    def rows(self) -> int:
        return int(np.asarray(self.pose).shape[0])


@dataclass(frozen=True)
class RobocoinArms:
    """The same window after the per-collection relabelling, in PHYSICAL left/right order."""

    left_pose: np.ndarray
    right_pose: np.ndarray
    left_joint: np.ndarray
    right_joint: np.ndarray
    left_open_scale: np.ndarray | None
    right_open_scale: np.ndarray | None
    left_extra: np.ndarray | None = None
    right_extra: np.ndarray | None = None


def physical_arms(
    window: RobocoinWindow, collection: RobocoinCollection
) -> RobocoinArms:
    """Resolve a source-labelled window into physical left/right -- THE ONE PLACE THE SWAP HAPPENS."""
    pose = np.asarray(window.pose, dtype=np.float64)
    n_rows = window.rows()
    if pose.shape != (n_rows, SRC_POSE_WIDTH):
        raise ValueError(f"pose must be [T, {SRC_POSE_WIDTH}]; got {pose.shape}")

    joints = {"left": window.joint_a, "right": window.joint_b}
    extras = {"left": window.extra_a, "right": window.extra_b}
    resolved: dict[str, np.ndarray] = {}
    resolved_extra: dict[str, np.ndarray] = {}
    for side in SIDES:
        arr = np.asarray(joints[collection.source_side(side)], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != n_rows or arr.shape[1] < 1:
            raise ValueError(f"{side}_joint must be [{n_rows}, J>=1]; got {arr.shape}")
        resolved[side] = arr
        extra = extras[collection.source_side(side)]
        extra = (
            np.zeros((n_rows, 0))
            if extra is None
            else np.asarray(extra, dtype=np.float64).reshape(n_rows, -1)
        )
        resolved_extra[side] = extra

    scales: dict[str, np.ndarray | None] = {"left": None, "right": None}
    if collection.has_gripper:
        if window.open_scale is None:
            raise ValueError(
                f"{collection.key} publishes {GRIPPER_COLUMN_STATE} but the window carries no "
                "open_scale; the gripper channel would be silently written 0.0 (= fully open) "
                "while its validity said the channel was filled."
            )
        scale = np.asarray(window.open_scale, dtype=np.float64)
        if scale.shape != (n_rows, len(SIDES)):
            raise ValueError(f"open_scale must be [{n_rows}, 2]; got {scale.shape}")
        for side in SIDES:
            scales[side] = scale[:, collection.source_column(side)]
    elif window.open_scale is not None:
        raise ValueError(
            f"{collection.key} has no gripper column but the window supplies open_scale; one of "
            "the two is describing a different collection."
        )

    return RobocoinArms(
        left_pose=pose[:, collection.left_source],
        right_pose=pose[:, collection.right_source],
        left_joint=resolved["left"],
        right_joint=resolved["right"],
        left_open_scale=scales["left"],
        right_open_scale=scales["right"],
        left_extra=resolved_extra["left"],
        right_extra=resolved_extra["right"],
    )


def robocoin_aligned_components() -> list[Any]:
    """RoboCOIN's 96 aligned-layout channels as ``ActionSpec`` components -- the ``ALIGNED_COMPONENTS`` value."""
    return [
        *shared_spec_blocks(),
        Joint(n=3, label="native_eefpos", prefix="left"),
        Joint(n=6, label="native_eefrot", prefix="left"),
        Joint(n=3, label="native_eefpos", prefix="right"),
        Joint(n=6, label="native_eefrot", prefix="right"),
        GripSignal("native_gripper", prefix="left"),
        GripSignal("native_gripper", prefix="right"),
        Joint(n=NATIVE_JOINT_ARM_WIDTH, label="native_arm_joint", prefix="left"),
        Joint(n=NATIVE_JOINT_ARM_WIDTH, label="native_arm_joint", prefix="right"),
        Joint(n=NATIVE_RIG_EXTRA_DIM, label="native_rig_extra"),
    ]


def robocoin_action_spec() -> ActionSpec:
    return build_action_spec(*robocoin_aligned_components())


def robocoin_stats_path() -> Path:
    """This member's own aligned-layout stats file."""
    return normalizer_stats_dir() / ALIGNED_STATS_NAME


def grip_closure(open_scale: Any) -> np.ndarray:
    """``gripper_open_scale`` -> closure in ``[0, 1]``, 0 = open, 1 = closed."""
    scale = np.asarray(open_scale, dtype=np.float64).reshape(-1)
    return 1.0 - np.clip(scale, 0.0, 1.0)


def robocoin_grip_rule(collection: RobocoinCollection, source_fps: float) -> Rule:
    """The intent rule for ``collection`` at its part's SOURCE rate (the window is in seconds)."""
    if collection.binary_command:
        return Threshold(GRIP_THRESHOLD)
    window = max(1, int(round(GRIP_RISE_WINDOW_S * float(source_fps))))
    return Rise(delta=GRIP_RISE_DELTA, window=window)


def robocoin_grip_action_lag(collection: RobocoinCollection, subdataset: str) -> int:
    """1 when ``gripper_open_scale_action[t]`` is the command issued at frame t -- a command column (``binary_command``) or the measured state at t+1 (:data:`GRIP_NEXT_FRAME_PARTS`); 0 when it is the measured state at t itself."""
    if (
        collection.binary_command
        or (collection.key, subdataset) in GRIP_NEXT_FRAME_PARTS
    ):
        return 1
    return 0


def measured_grip_lag(open_action: Any, open_state: Any) -> int | None:
    """Which frame of the measured column ONE episode's action column copies: 0, 1, or None."""
    act = np.asarray(open_action, dtype=np.float64)
    st = np.asarray(open_state, dtype=np.float64)
    if act.shape != st.shape or act.shape[0] < 3:
        return None
    if np.ptp(act, axis=0).max() == 0.0 and np.ptp(st, axis=0).max() == 0.0:
        return None
    if np.array_equal(act, st):
        return 0
    if np.array_equal(act[:-1], st[1:]):
        return 1
    err = []
    for lag in (0, 1):
        x, y = act[: act.shape[0] - lag], st[lag:]
        moving = (np.diff(x, axis=0) != 0).any(axis=1) | (np.diff(y, axis=0) != 0).any(
            axis=1
        )
        if not moving.any():
            return None
        err.append(float(np.abs(x[1:][moving] - y[1:][moving]).mean()))
    return None if err[0] == err[1] else int(np.argmin(err))


def robocoin_episode_grip_intent(
    open_action: np.ndarray,
    open_state0: np.ndarray,
    collection: RobocoinCollection,
    source_fps: float,
    *,
    action_lag: int,
) -> tuple[np.ndarray, np.ndarray]:
    """``([L', 2] int8 intent, [2] init)`` for ONE episode, PHYSICAL left then right."""
    if action_lag not in (0, 1):
        raise ValueError(f"action_lag must be 0 or 1, got {action_lag!r}")
    rule = robocoin_grip_rule(collection, source_fps)
    act = np.asarray(open_action, dtype=np.float64)
    st0 = np.asarray(open_state0, dtype=np.float64).reshape(-1)
    out, init = [], []
    for side in SIDES:
        col = collection.source_column(side)
        closure0 = float(grip_closure(st0[col])[0])
        x = grip_closure(act[1 - action_lag :, col])
        if collection.binary_command:
            init.append(closure0 >= GRIP_INIT_CLOSURE)
            out.append(episode_intent(x, rule, init=init[-1]))
            continue
        opened = episode_intent(x, rule, init=False, x_prev=closure0)
        shut = episode_intent(x, rule, init=True, x_prev=closure0)
        agree = np.flatnonzero(opened == shut)
        first_close = agree.size > 0 and bool(opened[agree[0]] == 1)
        init.append((not first_close) and closure0 >= robocoin_init_closure(collection))
        out.append(shut if init[-1] else opened)
    return np.stack(out, axis=1), np.asarray(init, dtype=bool)


def robocoin_init_closure(collection: RobocoinCollection) -> float:
    """The frame-0 measured closure at or above which a rig starts CLOSED (no close as first event)."""
    return GRIP_INIT_CLOSURE_BY_COLLECTION.get(collection.key, GRIP_INIT_CLOSURE)


def robocoin_intent_frames(f0: int, stride: int, chunk_length: int) -> list[int]:
    """The episode-relative frames a window's ch 9/19 rows read: ``f0 - 1``, then ``f0 + k*stride - 1``."""
    return [int(f0) - 1] + [
        int(f0) + k * int(stride) - 1 for k in range(1, int(chunk_length) + 1)
    ]


def abs_arm_block(pose: Any, closure: Any | None) -> np.ndarray:
    """``[T,6]`` pos+euler and ``[T]`` closure -> ``[T,10]`` = ``pos(3) + rot6d(6) + gripper(1)``."""
    pose_arr = np.asarray(pose, dtype=np.float64)
    if pose_arr.ndim != 2 or pose_arr.shape[1] != ARM_POSE_WIDTH:
        raise ValueError(f"pose must be (T, {ARM_POSE_WIDTH}); got {pose_arr.shape}")
    n_rows = pose_arr.shape[0]

    rot6d = np.asarray(
        convert_rotation(pose_arr[:, _POSE_ORI], EULER_CONVENTION, "rot6d"),
        dtype=np.float64,
    )
    if closure is None:
        grip = np.zeros(n_rows, dtype=np.float64)
    else:
        grip = np.asarray(closure, dtype=np.float64).reshape(-1)
        if grip.shape[0] != n_rows:
            raise ValueError(
                f"closure has {grip.shape[0]} rows, pose has {n_rows}; the gripper channel would be "
                "broadcast against a different number of frames"
            )
    block = np.concatenate([pose_arr[:, _POSE_POS], rot6d, grip[:, None]], axis=1)
    width = ABS_LEFT_SLICE.stop - ABS_LEFT_SLICE.start
    if block.shape[1] != width:
        raise ValueError(
            f"assembled {block.shape[1]} absolute channels but the per-arm block is {width} wide"
        )
    return block


def pose_quat_xyzw(pose: Any) -> np.ndarray:
    """``[T,6]`` pos+euler -> ``[T,4]`` quaternion in :data:`QUAT_ORDER`."""
    pose_arr = np.asarray(pose, dtype=np.float64)
    if pose_arr.ndim != 2 or pose_arr.shape[1] != ARM_POSE_WIDTH:
        raise ValueError(f"pose must be (T, {ARM_POSE_WIDTH}); got {pose_arr.shape}")
    return np.asarray(
        convert_rotation(
            pose_arr[:, _POSE_ORI], EULER_CONVENTION, f"quat_{QUAT_ORDER}"
        ),
        dtype=np.float64,
    )


def grip_centre_arms(
    arms: RobocoinArms, collection: RobocoinCollection
) -> RobocoinArms:
    """``arms`` with each pose moved to the rig's house tool frame."""
    moved = {}
    for side in SIDES:
        pose = np.array(getattr(arms, f"{side}_pose"), dtype=np.float64, copy=True)
        if collection.grip_centre is not None:
            pose[:, _POSE_POS] = to_grip_centre_quat(
                pose[:, _POSE_POS],
                pose_quat_xyzw(pose),
                collection.grip_centre,
                QUAT_ORDER,
            )
        house = collection.house_rotation
        if house is not None and not np.array_equal(house.array(), np.eye(3)):
            rot = Rotation.from_euler("xyz", pose[:, _POSE_ORI]).as_matrix()
            pose[:, _POSE_ORI] = Rotation.from_matrix(
                to_house_rotation(rot, house)
            ).as_euler("xyz")
        moved[f"{side}_pose"] = pose
    return replace(arms, **moved)


def robocoin_anchor(
    frame0: RobocoinWindow, collection: RobocoinCollection
) -> RelativeAnchor:
    """The episode's frame-0 anchor, from a one-row window of the episode's first frame."""
    if frame0.rows() != 1:
        raise ValueError(
            f"the anchor window must have exactly 1 row (the episode's frame 0); got "
            f"{frame0.rows()}"
        )
    arms = grip_centre_arms(physical_arms(frame0, collection), collection)
    return RelativeAnchor(
        left_pos=arms.left_pose[0, _POSE_POS],
        left_quat=pose_quat_xyzw(arms.left_pose)[0],
        right_pos=arms.right_pose[0, _POSE_POS],
        right_quat=pose_quat_xyzw(arms.right_pose)[0],
        left_joint=arms.left_joint[0],
        right_joint=arms.right_joint[0],
    )


def robocoin_relative_block(
    arms: RobocoinArms, anchor: RelativeAnchor
) -> RelativeBlock:
    """Channels ``[20:48]``, anchored on the episode's first aligned pose."""
    n_rows = int(arms.left_pose.shape[0])
    return relative_block(
        n_rows,
        quat_order=QUAT_ORDER,
        anchor=anchor,
        left_pos=arms.left_pose[:, _POSE_POS],
        left_quat=pose_quat_xyzw(arms.left_pose),
        right_pos=arms.right_pose[:, _POSE_POS],
        right_quat=pose_quat_xyzw(arms.right_pose),
        left_joint=arms.left_joint,
        right_joint=arms.right_joint,
    )


def native_rot6d(pose: Any) -> np.ndarray:
    """``[T, 6]`` pos+euler -> ``[T, 6]`` rot6d of the STORED rotation (first two matrix columns)."""
    return convert_rotation(
        np.asarray(pose, dtype=np.float64)[:, _POSE_ORI], EULER_CONVENTION, "rot6d"
    )


def robocoin_native_block(arms: RobocoinArms) -> np.ndarray:
    """``[T, 18]`` -- the ``eef_sim_pose`` row in physical arm order."""
    out = np.zeros((int(arms.left_pose.shape[0]), NATIVE_DIM), dtype=np.float64)
    for pose, pos_slice, rot_slice in (
        (arms.left_pose, NATIVE_LEFT_POS, NATIVE_LEFT_ROT),
        (arms.right_pose, NATIVE_RIGHT_POS, NATIVE_RIGHT_ROT),
    ):
        pose_arr = np.asarray(pose, dtype=np.float64)
        out[:, pos_slice] = pose_arr[:, _POSE_POS]
        out[:, rot_slice] = native_rot6d(pose_arr)
    return out


def robocoin_native_joints(arms: RobocoinArms) -> tuple[np.ndarray, np.ndarray]:
    """``([T, 14], [T, 14] valid)``: per PHYSICAL arm its raw joints, the arm joints then the ``non_arm_joints`` (R1_1's joint 7), each in joint-number order; unfilled slots 0.0 and masked."""
    n_rows = int(arms.left_joint.shape[0])
    values = np.zeros((n_rows, NATIVE_JOINT_DIM), dtype=np.float64)
    valid = np.zeros((n_rows, NATIVE_JOINT_DIM), dtype=np.float32)
    for k, side in enumerate(SIDES):
        extra = getattr(arms, f"{side}_extra")
        joint = np.concatenate(
            [
                np.asarray(getattr(arms, f"{side}_joint"), dtype=np.float64),
                np.zeros((n_rows, 0))
                if extra is None
                else np.asarray(extra, np.float64),
            ],
            axis=1,
        )
        if joint.shape[1] > NATIVE_JOINT_ARM_WIDTH:
            raise ValueError(
                f"{side}: {joint.shape[1]} raw arm joints do not fit the "
                f"{NATIVE_JOINT_ARM_WIDTH} native slots"
            )
        lo = k * NATIVE_JOINT_ARM_WIDTH
        values[:, lo : lo + joint.shape[1]] = joint
        valid[:, lo : lo + joint.shape[1]] = 1.0
    return values, valid


def blank_gripper_validity(valid: np.ndarray) -> np.ndarray:
    """Clear BOTH gripper channels of an ``action_valid`` built by ``action_valid``."""
    out = np.array(valid, dtype=np.float32, copy=True)
    for label in ("left_gripper", "right_gripper"):
        lo, hi = ACTION_BLOCK_BOUNDS[label]
        out[:, lo:hi] = 0.0
    return out


def robocoin_aligned_action(
    window: RobocoinWindow,
    *,
    anchor: RelativeAnchor,
    collection: RobocoinCollection,
    grip_intent: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One window -> ``([T, 96] values, [T, 96] action_valid)``, both float32."""
    raw_arms = physical_arms(window, collection)
    arms = grip_centre_arms(raw_arms, collection)
    n_rows = window.rows()

    values = np.zeros((n_rows, ROBOCOIN_ACTION_DIM), dtype=np.float32)
    closure = {
        "left": (
            None if arms.left_open_scale is None else grip_closure(arms.left_open_scale)
        ),
        "right": (
            None
            if arms.right_open_scale is None
            else grip_closure(arms.right_open_scale)
        ),
    }
    values[:, ABS_LEFT_SLICE] = abs_arm_block(arms.left_pose, closure["left"])
    values[:, ABS_RIGHT_SLICE] = abs_arm_block(arms.right_pose, closure["right"])
    if collection.has_gripper:
        intent = (
            (values[:, list(GRIP_CHANNELS)] >= GRIP_INIT_CLOSURE).astype(np.float32)
            if grip_intent is None
            else np.asarray(grip_intent, dtype=np.float32).reshape(n_rows, 2)
        )
        values[:, list(GRIP_CHANNELS)] = intent
        values[:, NATIVE_GRIP_LEFT] = np.asarray(arms.left_open_scale, dtype=np.float32)
        values[:, NATIVE_GRIP_RIGHT] = np.asarray(
            arms.right_open_scale, dtype=np.float32
        )

    rel = robocoin_relative_block(arms, anchor)
    if rel.left_joint_overflow is not None or rel.right_joint_overflow is not None:
        raise ValueError(
            "relative_block returned joint overflow, so a RoboCOIN arm now has more than "
            f"{REL_JOINT_DIM} joints and the surplus must be appended natively. The "
            "widest arm measured across all 11 collections is 7."
        )
    values[:, REL_SLICE] = rel.values
    values[:, NATIVE_SLICE.start : NATIVE_SLICE.start + NATIVE_DIM] = (
        robocoin_native_block(raw_arms)
    )
    joints, joints_valid = robocoin_native_joints(raw_arms)
    values[:, NATIVE_JOINT_LEFT.start : NATIVE_JOINT_RIGHT.stop] = joints
    rig_valid = np.zeros(NATIVE_RIG_EXTRA_DIM, dtype=np.float32)
    if window.rig_extra is not None:
        rig_valid = np.asarray(
            np.ones(NATIVE_RIG_EXTRA_DIM)
            if window.rig_extra_valid is None
            else window.rig_extra_valid,
            dtype=np.float32,
        ).reshape(NATIVE_RIG_EXTRA_DIM)
        values[:, NATIVE_RIG_EXTRA] = np.asarray(
            window.rig_extra, dtype=np.float32
        ).reshape(n_rows, NATIVE_RIG_EXTRA_DIM) * (rig_valid > 0)

    native_valid = np.ones(
        (
            n_rows,
            NATIVE_DIM + NATIVE_GRIP_DIM + NATIVE_JOINT_DIM + NATIVE_RIG_EXTRA_DIM,
        ),
        dtype=np.float32,
    )
    if not collection.has_gripper:
        native_valid[:, NATIVE_DIM : NATIVE_DIM + NATIVE_GRIP_DIM] = 0.0
    joint_lo = NATIVE_DIM + NATIVE_GRIP_DIM
    native_valid[:, joint_lo : joint_lo + NATIVE_JOINT_DIM] = joints_valid
    native_valid[:, joint_lo + NATIVE_JOINT_DIM :] = rig_valid
    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=True,
        abs_right=True,
        native_valid=native_valid,
    )
    if not collection.has_gripper:
        valid = blank_gripper_validity(valid)
    blank = (("pos",) if collection.grip_centre is None else ()) + (
        ("rot",) if collection.house_rotation is None else ()
    )
    if blank:
        values, valid = blank_pose_channels(values, valid, sides=SIDES, parts=blank)
    if valid.shape != values.shape:
        raise ValueError(
            f"action_valid {valid.shape} does not match the action {values.shape}; flow_matching "
            "broadcasts rather than raising on some shape mismatches."
        )
    return values, valid


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """``meta/episodes.jsonl`` / ``meta/tasks.jsonl`` -- this corpus uses the LeRobot v2.1 format."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def resolve_video_keys(info: Mapping[str, Any]) -> dict[str, str]:
    """``{role: this part's own feature name}`` for the three cameras."""
    features = info.get("features", {})
    video = sorted(
        key for key, spec in features.items() if spec.get("dtype") == "video"
    )
    picked = {
        CORE_VIEW: [key for key in video if "wrist" not in key],
        LEFT_WRIST_VIEW: [key for key in video if "wrist" in key and "left" in key],
        RIGHT_WRIST_VIEW: [key for key in video if "wrist" in key and "right" in key],
    }
    ambiguous = {role: keys for role, keys in picked.items() if len(keys) != 1}
    if ambiguous or len(video) != len(VIDEO_ROLES):
        raise ValueError(
            f"expected exactly {len(VIDEO_ROLES)} video features resolving to one core and two "
            f"wrists; got {video} -> {picked}. Add the new spelling to `resolve_video_keys` rather "
            "than letting a role bind to the wrong camera."
        )
    return {role: keys[0] for role, keys in picked.items()}


def shard_dirs(root: Path) -> list[Path]:
    """Every ``robocoin_data``-shaped directory under ``root``, in a stable order."""
    shards: list[Path] = []
    if (root / "robocoin_data").is_dir():
        shards.append(root / "robocoin_data")
    shards += sorted(
        child / "robocoin_data"
        for child in (root.iterdir() if root.is_dir() else [])
        if (child / "robocoin_data").is_dir()
    )
    if not shards and next(root.glob("*/*/meta/info.json"), None) is not None:
        shards.append(root)
    return shards


def discover_parts(
    root: Path,
    *,
    collections_filter: Sequence[str] | None = None,
    parts: Sequence[str] | None = None,
) -> dict[tuple[str, str], list[Path]]:
    """``(collection, subdataset) -> every shard copy of it``, meta-bearing copy first."""
    if (root / "meta" / "info.json").is_file():
        if collections_filter or parts:
            raise ValueError(
                f"{root} is a single subdataset directory; `collections`/`parts` cannot select "
                "within it"
            )
        return {(root.parent.name, root.name): [root]}
    found: dict[tuple[str, str], list[Path]] = {}
    for shard in shard_dirs(root):
        for collection in sorted(p for p in shard.iterdir() if p.is_dir()):
            for task in sorted(p for p in collection.iterdir() if p.is_dir()):
                found.setdefault((collection.name, task.name), []).append(task)
    found = {
        key: sorted(copies, key=lambda p: not (p / "meta" / "info.json").is_file())
        for key, copies in found.items()
        if any((p / "meta" / "info.json").is_file() for p in copies)
    }
    if collections_filter is not None:
        wanted = set(collections_filter)
        found = {key: copies for key, copies in found.items() if key[0] in wanted}
    if parts is not None:
        wanted = set(parts)
        found = {key: copies for key, copies in found.items() if key[1] in wanted}
    if not found:
        raise FileNotFoundError(
            f"{root} holds no RoboCOIN subdataset (a directory with its own meta/info.json) "
            "matching the requested collections/parts"
        )
    return dict(sorted(found.items()))


def source_core_hw(info: dict[str, Any]) -> tuple[int, int] | None:
    """``(H, W)`` of this part's CORE camera, from its own ``info.json``, or ``None``."""
    from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
        feature_hw,
    )

    try:
        keys = resolve_video_keys(info)
    except ValueError:
        return None
    feat = (info.get("features") or {}).get(keys.get("core", ""), {})
    shape = feat.get("shape") or []
    vinfo = feat.get("info") or {}
    if len(shape) >= 2:
        return feature_hw(shape)
    if "video.height" in vinfo and "video.width" in vinfo:
        return int(vinfo["video.height"]), int(vinfo["video.width"])
    return None


def _aux_aspect_for(info: dict[str, Any]) -> float:
    """The canonical aspect shared by this part's SIDE cameras."""
    from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
        aspect_of_cameras,
    )

    try:
        keys = resolve_video_keys(info)
    except ValueError:
        return 4 / 3
    aux = [v for k, v in keys.items() if k != "core"]
    return aspect_of_cameras(info, aux, where="robocoin part")


def render_hw_for(info: dict[str, Any]) -> tuple[int, int]:
    """The render size for ONE part, chosen to preserve that part's own aspect ratio."""
    from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
        label_for,
        PANEL_HW,
        snap_aspect,
    )

    hw = source_core_hw(info)
    if hw is None:
        return DEFAULT_VIEW_HW
    src_h, src_w = hw
    if src_h <= 0:
        return DEFAULT_VIEW_HW
    try:
        return PANEL_HW[label_for(snap_aspect(src_h, src_w))]
    except ValueError:
        return DEFAULT_VIEW_HW


@dataclass
class RobocoinPart:
    """One subdataset directory, loaded: its arrays, its cameras, its fps and its collection."""

    path: Path
    shards: list[Path]
    collection: RobocoinCollection
    info: dict[str, Any]
    video_keys: dict[str, str]
    source_fps: float
    frame_stride: int
    has_video: bool
    view_hw: tuple[int, int]
    aux_aspect: float
    pose_state: np.ndarray
    pose_action: np.ndarray
    joint_state_a: np.ndarray
    joint_state_b: np.ndarray
    joint_action_a: np.ndarray
    joint_action_b: np.ndarray
    open_state: np.ndarray | None
    open_action: np.ndarray | None
    row_task: np.ndarray
    ep_index: np.ndarray
    ep_start: np.ndarray
    ep_count: np.ndarray
    extra_state_a: np.ndarray | None = None
    extra_state_b: np.ndarray | None = None
    extra_action_a: np.ndarray | None = None
    extra_action_b: np.ndarray | None = None
    rig_extra_state: np.ndarray | None = None
    rig_extra_action: np.ndarray | None = None
    rig_extra_valid: np.ndarray | None = None
    captions: list[list[str]] = field(default_factory=list)

    def anchor_window(self, ep_slot: int) -> RobocoinWindow:
        """A ONE-ROW window at the EPISODE's frame 0 -- what :func:`robocoin_anchor` requires."""
        row = slice(int(self.ep_start[ep_slot]), int(self.ep_start[ep_slot]) + 1)
        return RobocoinWindow(
            pose=self.pose_state[row],
            joint_a=self.joint_state_a[row],
            joint_b=self.joint_state_b[row],
            open_scale=None if self.open_state is None else self.open_state[row],
            extra_a=None if self.extra_state_a is None else self.extra_state_a[row],
            extra_b=None if self.extra_state_b is None else self.extra_state_b[row],
            rig_extra=None
            if self.rig_extra_state is None
            else self.rig_extra_state[row],
            rig_extra_valid=self.rig_extra_valid,
        )

    def case_b_window(self, row0: int, chunk_length: int) -> RobocoinWindow:
        """``[chunk_length + 1, ...]``: row 0 the measured state, rows 1.. the commands."""
        stride = self.frame_stride
        rows = [row0 + i * stride for i in range(chunk_length + 1)]
        head, tail = rows[:1], rows[1:]

        def stack(state: np.ndarray, action: np.ndarray) -> np.ndarray:
            return np.concatenate([state[head], action[tail]], axis=0)

        return RobocoinWindow(
            pose=stack(self.pose_state, self.pose_action),
            joint_a=stack(self.joint_state_a, self.joint_action_a),
            joint_b=stack(self.joint_state_b, self.joint_action_b),
            open_scale=(
                None
                if self.open_state is None
                else stack(self.open_state, self.open_action)
            ),
            extra_a=(
                None
                if self.extra_state_a is None
                else stack(self.extra_state_a, self.extra_action_a)
            ),
            extra_b=(
                None
                if self.extra_state_b is None
                else stack(self.extra_state_b, self.extra_action_b)
            ),
            rig_extra=(
                None
                if self.rig_extra_state is None
                else stack(self.rig_extra_state, self.rig_extra_action)
            ),
            rig_extra_valid=self.rig_extra_valid,
        )

    def relative_path(self, template: str, ep_slot: int, **extra: Any) -> str:
        """``data_path`` / ``video_path`` for one episode slot."""
        local = int(self.ep_index[ep_slot])
        chunk = local // int(self.info.get(_CHUNKS_SIZE_KEY, _DEFAULT_CHUNKS_SIZE))
        return template.format(
            episode_chunk=chunk,
            chunk_index=chunk,
            episode_index=local,
            file_index=chunk,
            **extra,
        )

    def video_path(self, ep_slot: int, role: str) -> Path:
        """The first shard copy that actually holds this episode's mp4 for ``role``."""
        rel = self.relative_path(
            str(self.info["video_path"]), ep_slot, video_key=self.video_keys[role]
        )
        return next(
            (shard / rel for shard in self.shards if (shard / rel).is_file()),
            self.shards[0] / rel,
        )


class RobocoinAlignedDataset(ActionBaseDataset):
    """RoboCOIN windows: a 96-D aligned action plus one to three camera views."""

    _emit_action_valid: bool = True

    SLOTS_ARE_DECODER_TILES: bool = True

    INDEX_CODE_VERSION: str = "5"

    def __init__(
        self,
        root: str,
        *,
        fps: float = DEFAULT_FPS,
        chunk_length: int = 16,
        mode: str = "wam",
        pose_convention: str = "backward_framewise",
        tolerance_s: float = 1e-3,
        action_normalization: str | None = "block_affine",
        sample_stride: int = 1,
        view_hw: tuple[int, int] | None = None,
        view_policy: str = "single_or_all",
        p_single_view: float = 0.5,
        match_encoder_views: bool = True,
        mask_unobserved_arm: bool = True,
        min_episode_length: int = 0,
        collections_filter: Sequence[str] | None = None,
        parts: Sequence[str] | None = None,
        require_video: bool = True,
        on_fps_mismatch: str = "raise",
        action_stats_path: str | None = None,
        latent_action: dict | None = None,
    ) -> None:
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            VIEW_POLICIES,
        )

        Dataset.__init__(self)
        if pose_convention != "backward_framewise":
            raise NotImplementedError(
                f"{type(self).__name__} only supports backward_framewise pose deltas."
            )
        if view_policy not in VIEW_POLICIES:
            raise ValueError(
                f"view_policy must be one of {VIEW_POLICIES}, got {view_policy!r}"
            )
        if on_fps_mismatch not in FPS_MISMATCH_POLICIES:
            raise ValueError(
                f"on_fps_mismatch must be one of {FPS_MISMATCH_POLICIES}, got "
                f"{on_fps_mismatch!r}"
            )
        if view_policy == "single_core_or_all" and VIDEO_ROLES[0] != CORE_VIEW:
            raise AssertionError(
                f"view_policy='single_core_or_all' pins camera index 0, but VIDEO_ROLES[0] is "
                f"{VIDEO_ROLES[0]!r}, not CORE_VIEW {CORE_VIEW!r}."
            )
        self._view_hw_override: tuple[int, int] | None = (
            (int(view_hw[0]), int(view_hw[1])) if view_hw is not None else None
        )
        self._view_policy = view_policy
        self._p_single_view = float(p_single_view)
        self._match_encoder_views = bool(match_encoder_views)
        self._mask_unobserved_arm = bool(mask_unobserved_arm)
        self._require_video = bool(require_video)
        self._on_fps_mismatch = on_fps_mismatch
        self._latent_action = latent_action
        self._init_base_fields(
            root=root,
            fps=fps,
            chunk_length=chunk_length,
            mode=mode,
            tolerance_s=tolerance_s,
            action_normalization=action_normalization,
            sample_stride=sample_stride,
        )
        self._stats_file = (
            Path(action_stats_path) if action_stats_path else robocoin_stats_path()
        )
        if action_normalization is not None and not self._stats_file.is_file():
            raise FileNotFoundError(
                f"{self._stats_file} not found. Fit it with "
                "`python -m cosmos_framework.data.generator.action.stats_fit`, or pass action_normalization=None to "
                "train on raw channels deliberately."
            )
        self._build_index(collections_filter, parts, min_episode_length)
        self._check_grip_lags()
        self._check_latent_action_cfg()

    def _check_latent_action_cfg(self) -> None:
        """Everything about the latent-action config that can be decided before the first sample."""
        cfg = self._latent_action
        if cfg is None:
            return
        want_aux = 2 * len(AUX_ROLES)
        n_aux = int(cfg.get("num_aux_views", 0) or 0)
        if n_aux != want_aux:
            raise ValueError(
                f"latent_action.num_aux_views={n_aux}, but {MEMBER_NAME} always has exactly "
                f"{len(AUX_ROLES)} auxiliary cameras (`resolve_video_keys` refuses a part that "
                f"does not resolve to one core plus two wrists), so the only coherent value is "
                f"{want_aux}. This dataset does not READ the number -- it derives its own from "
                "AUX_ROLES -- but `text_tokenizer` still sizes the per-camera `present` keys from "
                "it, so a wrong value here mispairs cameras to prompt channels with no error."
            )
        if self._view_policy == "uniform_cardinality":
            raise ValueError(
                f"{MEMBER_NAME}: view_policy='uniform_cardinality' cannot feed the latent action encoder. "
                "It draws strict subsets (2 of 3 cameras), which have no canonical decoder tiling "
                "-- the panel would land in slot 1 and the prompt would reserve a tile's tokens "
                "for it. Use 'single_or_all', 'single_core_or_all' or 'all'."
            )
        if self._match_encoder_views and n_aux and not cfg.get("per_view_drop"):
            raise ValueError(
                f"{MEMBER_NAME}: match_encoder_views=True needs latent_action.per_view_drop=True. "
                "The prompt schema groups every auxiliary camera into ONE channel otherwise, so it "
                "renders all the aux views or none while the pixels follow the per-camera draw -- "
                "a run/image count mismatch that only surfaces in the encoder's forward."
            )
        if self.SLOTS_ARE_DECODER_TILES and not cfg.get("frame_hw"):
            raise ValueError(
                f"{MEMBER_NAME}: latent_action.frame_hw is unset. This dataset ships per-sample "
                "`encoder_slot_tiles`, so its value is not used, but the key must be present or "
                "`text_tokenizer` skips the interval view-sizing block and resizes by the "
                "`*_max_pixels` path instead."
            )
        cfg_frames = cfg.get("num_frames")
        if cfg_frames is not None and int(cfg_frames) != self._chunk_length + 1:
            raise ValueError(
                f"latent_action.num_frames={int(cfg_frames)} but chunk_length="
                f"{self._chunk_length} yields {self._chunk_length + 1} observation frames. "
                "Nothing else cross-checks these two, and they disagree only inside the first "
                "forward."
            )

    def _init_base_fields(
        self,
        *,
        root: str,
        fps: float,
        chunk_length: int,
        mode: str,
        tolerance_s: float,
        action_normalization: str | None,
        sample_stride: int,
    ) -> None:
        """Every attribute ``ActionBaseDataset.__init__`` sets, set here instead."""
        self._fps = float(fps)
        self._dt = 1.0 / self._fps
        self._chunk_length = int(chunk_length)
        self._sample_stride = int(sample_stride)
        if self._sample_stride < 1:
            raise ValueError(f"sample_stride must be >= 1, got {self._sample_stride}")
        if self._chunk_length < 1:
            raise ValueError(f"chunk_length must be >= 1, got {self._chunk_length}")
        self._mode = mode
        self._pose_convention = "backward_framewise"
        self._tolerance_s = float(tolerance_s)
        self._viewpoint = "concat_view"
        self._domain_name = ALIGNED_DOMAIN_NAME
        self._domain_id = get_domain_id(ALIGNED_DOMAIN_NAME)
        self._action_normalization = action_normalization
        self._norm_stats: dict[str, torch.Tensor] | None = None
        self._root = Path(root)
        self._info: dict[str, Any] = {}
        self._episodes: dict[int, dict[str, Any]] = {}
        self._tasks: dict[int, str] = {}
        self._rows_cache: list[dict[str, Any]] | None = None

    def _frame_stride_for(self, part_path: Path, source_fps: float) -> int | None:
        """``source_fps / self._fps`` as a positive integer, or None under ``skip``."""
        if not source_fps:
            raise ValueError(
                f"{part_path}: meta/info.json declares no fps, so no frame stride can be derived"
            )
        ratio = source_fps / self._fps
        stride = int(round(ratio))
        if stride >= 1 and abs(ratio - stride) <= 1e-6:
            return stride
        if self._on_fps_mismatch == "skip":
            return None
        raise ValueError(
            f"fps={self._fps} but {part_path}/meta/info.json records {source_fps}, and "
            f"{source_fps}/{self._fps} = {ratio:.6f} is not a positive integer. RoboCOIN publishes "
            "BOTH 30 and 50 fps (5,670 and 432 episodes), so 10 is the only rate covering the whole "
            "corpus. Pass fps=10.0, restrict the parts with "
            "`collections=`, or pass on_fps_mismatch='skip' to drop this part deliberately."
        )

    def _load_part(
        self, key: tuple[str, str], shards: list[Path], min_episode_length: int
    ) -> RobocoinPart | None:
        """Read one subdataset into flat, episode-contiguous arrays, across its shard copies."""
        import pyarrow.parquet as pq  # noqa: PLC0415 -- heavy, and only needed at construction

        path = shards[0]
        info = json.loads((path / "meta" / "info.json").read_text())
        stride = self._frame_stride_for(path, float(info.get(_SOURCE_FPS_KEY, 0.0)))
        if stride is None:
            self._dropped["fps"] += 1
            return None
        collection = collection_for(key[0])
        features = info["features"]
        idx = {
            feature: tuple(
                joint_indices(
                    features[feature]["names"],
                    side,
                    exclude=collection.non_arm_joints,
                )
                for side in SIDES
            )
            for feature in (STATE_FEATURE, ACTION_FEATURE)
        }
        extra_idx = {
            feature: tuple(
                non_arm_joint_indices(
                    features[feature]["names"], side, collection.non_arm_joints
                )
                for side in SIDES
            )
            for feature in (STATE_FEATURE, ACTION_FEATURE)
        }
        rig_state_idx, rig_action_idx, rig_from_state = rig_extra_indices(
            collection,
            list(features[STATE_FEATURE]["names"]),
            list(features[ACTION_FEATURE]["names"]),
        )
        rig_idx = {
            STATE_FEATURE: rig_state_idx,
            ACTION_FEATURE: rig_action_idx,
            "from_state": rig_from_state,
        }
        columns = [
            POSE_COLUMN_STATE,
            POSE_COLUMN_ACTION,
            STATE_FEATURE,
            ACTION_FEATURE,
            "task_index",
        ]
        if collection.has_gripper:
            columns += [GRIPPER_COLUMN_STATE, GRIPPER_COLUMN_ACTION]
        acc: dict[str, list[np.ndarray]] = {key: [] for key in _PART_ARRAYS}
        ep_index: list[int] = []
        ep_count: list[int] = []
        captions: list[list[str]] = []
        chunks_size = int(info.get(_CHUNKS_SIZE_KEY, _DEFAULT_CHUNKS_SIZE))
        remap = self._remap_tasks(path)
        floor = max(min_episode_length, self._chunk_length * stride + 1)

        _eps = list(read_jsonl(path / "meta" / "episodes.jsonl"))

        def _locate_and_read(episode):
            local = int(episode["episode_index"])
            rel = str(info["data_path"]).format(
                episode_chunk=local // chunks_size, episode_index=local
            )
            parquet = next(
                (shard / rel for shard in shards if (shard / rel).is_file()), None
            )
            if parquet is None:
                return episode, local, None
            return episode, local, pq.read_table(parquet, columns=columns)

        def _read_in_order():
            if _INDEX_READER_THREADS <= 1 or len(_eps) <= 1:
                for ep in _eps:
                    yield _locate_and_read(ep)
                return
            from collections import deque  # noqa: PLC0415
            from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

            it = iter(_eps)
            end = object()
            in_flight: deque = deque()
            with ThreadPoolExecutor(max_workers=_INDEX_READER_THREADS) as _pool:
                for _ in range(_INDEX_MAX_IN_FLIGHT):
                    ep = next(it, end)
                    if ep is end:
                        break
                    in_flight.append(_pool.submit(_locate_and_read, ep))
                try:
                    while in_flight:
                        fut = in_flight.popleft()
                        result = fut.result()
                        nxt = next(it, end)
                        if nxt is not end:
                            in_flight.append(_pool.submit(_locate_and_read, nxt))
                        yield result
                finally:
                    for fut in in_flight:
                        fut.cancel()

        for episode, local, table in _read_in_order():
            if table is None:
                self._dropped["episode_no_parquet"] += 1
                continue
            if table.num_rows < floor:
                self._dropped["episode_too_short"] += 1
                continue
            dropped = self._append_episode(
                acc,
                table,
                idx,
                collection,
                remap,
                float(info[_SOURCE_FPS_KEY]),
                extra_idx,
                rig_idx,
            )
            if dropped is not None:
                self._dropped[dropped] += 1
                continue
            ep_index.append(local)
            ep_count.append(int(table.num_rows))
            captions.append([str(t) for t in (episode.get("tasks") or [])])
        if not ep_count:
            self._dropped["too_short"] += 1
            return None
        counts = np.asarray(ep_count, dtype=np.int64)
        arrays = {
            key: (np.concatenate(acc[key], axis=0) if acc[key] else None)
            for key in _PART_ARRAYS
        }
        return RobocoinPart(
            path=path,
            shards=list(shards),
            collection=collection,
            info=info,
            video_keys=resolve_video_keys(info),
            aux_aspect=_aux_aspect_for(info),
            source_fps=float(info[_SOURCE_FPS_KEY]),
            frame_stride=stride,
            view_hw=render_hw_for(info),
            has_video=False,
            ep_index=np.asarray(ep_index, dtype=np.int64),
            ep_count=counts,
            ep_start=np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64),
            captions=captions,
            rig_extra_valid=np.asarray(
                [1.0 if i >= 0 else 0.0 for i in rig_state_idx], dtype=np.float32
            ),
            **arrays,
        )

    def _remap_tasks(self, path: Path) -> dict[int, int]:
        """This part's dir-local ``task_index`` -> a corpus-global one."""
        remap: dict[int, int] = {}
        for row in read_jsonl(path / "meta" / "tasks.jsonl"):
            remap[int(row["task_index"])] = len(self._tasks)
            self._tasks[len(self._tasks)] = str(row["task"])
        return remap

    @staticmethod
    def _append_episode(
        acc: dict[str, list[np.ndarray]],
        table: Any,
        idx: dict[str, tuple[list[int], list[int]]],
        collection: RobocoinCollection,
        remap: dict[int, int],
        fps: float,
        extra_idx: dict[str, tuple[list[int], list[int]]],
        rig_idx: dict[str, list[Any]] | None = None,
    ) -> str | None:
        """One episode's columns onto the accumulators, joints selected BY NAME per column."""

        def read(key: str) -> np.ndarray:
            return np.asarray(table[key].to_pylist(), dtype=np.float32)

        state, action = read(STATE_FEATURE), read(ACTION_FEATURE)
        state_left, state_right = idx[STATE_FEATURE]
        action_left, action_right = idx[ACTION_FEATURE]
        for joints in (
            state[:, state_left],
            state[:, state_right],
            action[:, action_left],
            action[:, action_right],
        ):
            reason = joint_guard(joints, fps)
            if reason is not None:
                return reason
        acc["pose_state"].append(read(POSE_COLUMN_STATE))
        acc["pose_action"].append(read(POSE_COLUMN_ACTION))
        acc["joint_state_a"].append(state[:, state_left])
        acc["joint_state_b"].append(state[:, state_right])
        acc["joint_action_a"].append(action[:, action_left])
        acc["joint_action_b"].append(action[:, action_right])
        (extra_state_left, extra_state_right) = extra_idx[STATE_FEATURE]
        (extra_action_left, extra_action_right) = extra_idx[ACTION_FEATURE]
        acc["extra_state_a"].append(state[:, extra_state_left])
        acc["extra_state_b"].append(state[:, extra_state_right])
        acc["extra_action_a"].append(action[:, extra_action_left])
        acc["extra_action_b"].append(action[:, extra_action_right])
        if rig_idx is not None:
            rig_state = gather_columns(state, rig_idx[STATE_FEATURE])
            acc["rig_extra_state"].append(rig_state)
            acc["rig_extra_action"].append(
                np.where(
                    np.asarray(rig_idx["from_state"], dtype=bool)[None, :],
                    rig_state,
                    gather_columns(action, rig_idx[ACTION_FEATURE]),
                )
            )
        if collection.has_gripper:
            acc["open_state"].append(read(GRIPPER_COLUMN_STATE))
            acc["open_action"].append(read(GRIPPER_COLUMN_ACTION))
        acc["row_task"].append(
            np.asarray(
                [remap[int(v)] for v in table["task_index"].to_pylist()],
                dtype=np.int64,
            )
        )
        return None

    @staticmethod
    def _probe_video(part: RobocoinPart) -> bool:
        """Do all three cameras of this part's FIRST kept episode exist on disk?"""
        return all(part.video_path(0, role).is_file() for role in VIDEO_ROLES)

    def _build_index(
        self,
        collections_filter: Sequence[str] | None,
        parts: Sequence[str] | None,
        min_episode_length: int,
    ) -> None:
        """Load every selected subdataset and build the flat window index."""
        discovered = discover_parts(
            self._root, collections_filter=collections_filter, parts=parts
        )
        self._dropped: dict[str, int] = {
            "fps": 0,
            "too_short": 0,
            "no_video": 0,
            "episode_too_short": 0,
            "episode_no_parquet": 0,
            "joint_out_of_range": 0,
            "joint_jump": 0,
            "joint_hold_jump": 0,
        }
        loaded: list[RobocoinPart] = []
        for key, shards in discovered.items():
            part = self._load_part(key, shards, min_episode_length)
            if part is None:
                continue
            part.has_video = self._probe_video(part)
            loaded.append(part)
        if not loaded:
            raise FileNotFoundError(
                f"no usable RoboCOIN subdataset under {self._root} "
                f"({len(discovered)} discovered, dropped {self._dropped})"
            )
        self._parts: list[RobocoinPart] = self._keep_video_parts(loaded)
        self._info = self._parts[0].info
        self._finalise_index(len(discovered))

    def _keep_video_parts(self, loaded: list[RobocoinPart]) -> list[RobocoinPart]:
        """Drop the pixel-less parts under ``require_video``, or say plainly that there are none."""
        if not self._require_video:
            return loaded
        kept = [part for part in loaded if part.has_video]
        self._dropped["no_video"] = len(loaded) - len(kept)
        if kept:
            if len(kept) != len(loaded):
                logger.warning(
                    "robocoin: %d of %d subdatasets have no videos on disk and were dropped; "
                    "pass require_video=False for the action-only path",
                    len(loaded) - len(kept),
                    len(loaded),
                )
            return kept
        raise FileNotFoundError(
            f"{self._root}: not one of the {len(loaded)} RoboCOIN subdatasets carries its mp4s. "
            "Point `root` at a copy of the dataset that includes `videos/`, or pass "
            "require_video=False and read actions through `action_window(idx)`; `__getitem__` "
            "will refuse rather than substitute black frames."
        )

    def _finalise_index(self, n_discovered: int) -> None:
        """The flat ``(part, episode)`` slot table and the per-slot window budget."""
        slot_part: list[int] = []
        slot_local: list[int] = []
        budget: list[int] = []
        for part_idx, part in enumerate(self._parts):
            span = self._chunk_length * part.frame_stride
            for ep_slot, count in enumerate(part.ep_count.tolist()):
                slot_part.append(part_idx)
                slot_local.append(ep_slot)
                budget.append(max(0, int(count) - span))
        self._slot_part = np.asarray(slot_part, dtype=np.int64)
        self._slot_local = np.asarray(slot_local, dtype=np.int64)
        self._valid_cum = np.cumsum(np.asarray(budget, dtype=np.int64))
        resident = sum(
            arr.nbytes
            for part in self._parts
            for arr in (getattr(part, key) for key in _PART_ARRAYS)
            if arr is not None
        )
        logger.info(
            "robocoin aligned: root=%s parts=%d/%d dropped=%s episodes=%d frames=%d fps=%s "
            "strides=%s chunk=%d view_hw=%s windows=%d resident=%.2f GiB video=%s",
            self._root,
            len(self._parts),
            n_discovered,
            self._dropped,
            len(self._slot_part),
            sum(int(p.ep_count.sum()) for p in self._parts),
            self._fps,
            sorted({p.frame_stride for p in self._parts}),
            self._chunk_length,
            self._view_hw_override or sorted({p.view_hw for p in self._parts}),
            int(self._valid_cum[-1]) if self._valid_cum.size else 0,
            resident / 2**30,
            sum(p.has_video for p in self._parts),
        )

    @property
    def action_dim(self) -> int:
        return ROBOCOIN_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return robocoin_action_spec()

    @classmethod
    def _stats_path(cls) -> Path:
        return robocoin_stats_path()

    def load_action_stats(self) -> dict[str, torch.Tensor]:  # type: ignore[override]
        """Per INSTANCE, so ``action_stats_path`` is honoured and no classmethod is mutated."""
        from cosmos_framework.data.generator.action.action_normalization import (  # noqa: PLC0415
            load_action_stats,
        )

        return {
            key: torch.from_numpy(value).float()
            for key, value in load_action_stats(str(self._stats_file)).items()
        }

    def __len__(self) -> int:
        total = int(self._valid_cum[-1]) if self._valid_cum.size else 0
        return max(0, (total + self._sample_stride - 1) // self._sample_stride)

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """Per-episode ``(start, length)`` flat-index blocks for ``ActionIterableShuffleDataset``."""
        blocks: list[tuple[int, int]] = []
        previous = 0
        for cumulative in np.asarray(self._valid_cum).tolist():
            cumulative = int(cumulative)
            if cumulative > previous:
                blocks.append((previous, cumulative - previous))
            previous = cumulative
        return blocks

    def _resolve_index(self, idx: int) -> tuple[RobocoinPart, int, int]:
        """flat sample index -> ``(part, episode slot within the part, first row)``."""
        flat = int(idx) * self._sample_stride
        total = int(self._valid_cum[-1]) if self._valid_cum.size else 0
        if flat < 0:
            flat += total
        if not 0 <= flat < total:
            raise IndexError(f"index {idx} out of range for {len(self)} samples")
        slot = int(np.searchsorted(self._valid_cum, flat, side="right"))
        previous = int(self._valid_cum[slot - 1]) if slot > 0 else 0
        part = self._parts[int(self._slot_part[slot])]
        ep_slot = int(self._slot_local[slot])
        return part, ep_slot, int(part.ep_start[ep_slot]) + (flat - previous)

    def action_window(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``([chunk_length + 1, 96], [chunk_length + 1, 96])`` -- the ACTION-ONLY path."""
        part, ep_slot, row0 = self._resolve_index(idx)
        return self._build_action(part, ep_slot, row0)

    def _window_grip_intent(
        self, part: RobocoinPart, ep_slot: int, row0: int
    ) -> np.ndarray | None:
        """``[chunk_length + 1, 2]`` ch 9/19: row 0 the intent of the command issued at ``f0 - 1``, row k that of the command issued at ``f0 + k*stride - 1`` (:func:`robocoin_intent_frames`)."""
        if not part.collection.has_gripper or part.open_action is None:
            return None
        cache = getattr(self, "_grip_cache", None)
        if cache is None:
            cache = self._grip_cache = EpisodeIntentCache()
        start = int(part.ep_start[ep_slot])
        action_lag = robocoin_grip_action_lag(part.collection, part.path.name)

        def build() -> tuple[np.ndarray, np.ndarray]:
            stop = start + int(part.ep_count[ep_slot])
            return robocoin_episode_grip_intent(
                part.open_action[start:stop],
                part.open_state[start],
                part.collection,
                part.source_fps,
                action_lag=action_lag,
            )

        c, init = cache.get((str(part.path), int(ep_slot)), build)
        frames = robocoin_intent_frames(
            int(row0) - start, part.frame_stride, self._chunk_length
        )
        return np.stack(
            [intent_at(c[:, a], frames, init=bool(init[a])) for a in (0, 1)], axis=1
        )

    def _check_grip_lags(self) -> None:
        """Refuse a part whose gripper columns contradict :func:`robocoin_grip_action_lag`."""
        for part in self._parts:
            coll = part.collection
            if coll.binary_command or part.open_action is None:
                continue
            votes = {0: 0, 1: 0}
            for start, count in zip(part.ep_start.tolist(), part.ep_count.tolist()):
                lag = measured_grip_lag(
                    part.open_action[start : start + count],
                    part.open_state[start : start + count],
                )
                if lag is not None:
                    votes[lag] += 1
            want = robocoin_grip_action_lag(coll, part.path.name)
            if votes[0] + votes[1] and votes[want] <= votes[1 - want]:
                raise ValueError(
                    f"{coll.key}/{part.path.name}: gripper_open_scale_action copies the measured "
                    f"column at lag 0 in {votes[0]} and lag 1 in {votes[1]} moving episodes, but "
                    f"GRIP_NEXT_FRAME_PARTS says lag {want}. Re-measure the part and update the "
                    "table; ch 9/19 would otherwise read every command one frame off."
                )

    def _build_action(
        self, part: RobocoinPart, ep_slot: int, row0: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values, valid = robocoin_aligned_action(
            part.case_b_window(row0, self._chunk_length),
            anchor=robocoin_anchor(part.anchor_window(ep_slot), part.collection),
            collection=part.collection,
            grip_intent=self._window_grip_intent(part, ep_slot, row0),
        )
        return torch.from_numpy(values), torch.from_numpy(valid)

    def _decode_views(
        self, part: RobocoinPart, ep_slot: int, row0: int
    ) -> dict[str, torch.Tensor]:
        """One ``[T+1, C, H, W]`` float tensor in [0,1] per camera, AT ITS NATIVE SIZE."""
        from lerobot.datasets.video_utils import decode_video_frames  # noqa: PLC0415

        offset = row0 - int(part.ep_start[ep_slot])
        source_dt = 1.0 / part.source_fps
        stamps = [
            (offset + i * part.frame_stride) * source_dt
            for i in range(self._chunk_length + 1)
        ]
        return {
            role: decode_video_frames(
                part.video_path(ep_slot, role), stamps, self._tolerance_s
            )
            for role in VIDEO_ROLES
        }

    def _panel_hw(self, part: RobocoinPart, role: str) -> tuple[int, int]:
        """The full-size panel for the camera that landed in SLOT 0 of this draw."""
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            label_for,
            PANEL_HW,
        )

        if self._view_hw_override is not None:
            return self._view_hw_override
        if role == CORE_VIEW:
            return part.view_hw
        return PANEL_HW[label_for(part.aux_aspect)]

    def _resize_to(self, frames: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        height, width = hw
        if tuple(frames.shape[-2:]) == (height, width):
            return frames
        return F.interpolate(
            frames, size=(height, width), mode="bilinear", align_corners=False
        )

    def _encoder_slot_sizes(
        self, part: RobocoinPart, kept: Sequence[str]
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """``(panel_hw, tile_hw)`` THIS draw renders, from the compositor's OWN two helpers."""
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            aux_row_height,
        )

        panel = self._panel_hw(part, kept[0])
        k = len(kept) - 1
        if k <= 0:
            return panel, panel
        row_h = aux_row_height(panel[0], panel[1], k, part.aux_aspect)
        return panel, (int(row_h), int(panel[1] // k))

    @staticmethod
    def _blank_like(frames: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        """A ``[T, C, h, w]`` stand-in for a camera the ENCODER was told not to look at."""
        return frames.new_zeros((1, frames.shape[1], int(hw[0]), int(hw[1]))).expand(
            frames.shape[0], -1, -1, -1
        )

    def _draw_views(self, episode_key: int, offset: int) -> tuple[bool, ...]:
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            choose_view_subset,
        )

        return choose_view_subset(
            self._view_policy,
            len(VIDEO_ROLES),
            episode_idx=int(episode_key),
            start=int(offset),
            epoch=int(getattr(self, "_dp_epoch_hint", 0)),
            p_single=self._p_single_view,
        )

    def _unobserved_arm(
        self, kept: Sequence[str], collection: RobocoinCollection
    ) -> str | None:
        """The PHYSICAL arm this draw cannot see, or None."""
        if not self._mask_unobserved_arm or len(kept) != 1:
            return None
        hidden_source = _WRIST_HIDES_SOURCE_ARM.get(kept[0])
        if hidden_source is None:
            return None
        return collection.source_side(hidden_source)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            truncate_to_clip,
        )
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            composite_views,
        )

        part, ep_slot, row0 = self._resolve_index(idx)
        if not part.has_video:
            raise NotImplementedError(
                f"{part.path} carries no mp4 files, so this sample has no pixels. The dataset was "
                "built with require_video=False, which is the ACTION-ONLY path: read it through "
                "`action_window(idx)`. Emitting black or repeated frames here would be a "
                "correctly shaped, perfectly trainable lie."
            )
        action, action_valid = self._build_action(part, ep_slot, row0)
        offset = row0 - int(part.ep_start[ep_slot])
        episode_key = int(part.ep_index[ep_slot])
        views = self._decode_views(part, ep_slot, row0)
        _t_clip, views, action = truncate_to_clip(
            self._latent_action,
            views,
            action,
            episode_key,
            offset,
            int(getattr(self, "_dp_epoch_hint", 0)),
        )
        action_valid = action_valid[: action.shape[0]]
        keep = self._draw_views(episode_key, offset)
        kept = [role for role, on in zip(VIDEO_ROLES, keep) if on]
        blanked = self._unobserved_arm(kept, part.collection)
        if blanked is not None:
            action_valid = torch.from_numpy(
                blank_unobserved_arm(
                    action_valid.numpy(),
                    blanked,
                    native=_NATIVE_ARM[blanked]
                    + rig_extra_side_slices(part.collection, blanked),
                )
            ).float()
        video = composite_views(
            self._resize_to(views[kept[0]], self._panel_hw(part, kept[0])),
            [views[role] for role in kept[1:]],
            aux_aspect=part.aux_aspect if len(kept) > 1 else None,
        )
        extras: dict[str, Any] = {
            "action_valid": action_valid,
            "additional_view_description": layout_sentence_for(kept),
        }
        extras.update(
            self._encoder_extras(
                part, views, keep, episode_key, offset, kept=kept
            )
        )
        result = self._build_result(
            mode=self._choose_mode(),
            video=video,
            action=action,
            ai_caption=self._caption(part, ep_slot, row0),
            **extras,
        )
        result["viewpoint"] = (
            "concat_view" if len(kept) > 1 else _SINGLE_VIEWPOINT[kept[0]]
        )
        return result

    def _encoder_extras(
        self,
        part: RobocoinPart,
        views: dict[str, torch.Tensor],
        keep: Sequence[bool],
        episode_key: int,
        offset: int,
        *,
        kept: Sequence[str],
    ) -> dict[str, Any]:
        """The ``encoder_*`` keys, or none at all."""
        if self._latent_action is None:
            return {}
        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            build_encoder_slots,
            choose_present_slots,
        )

        epoch = int(getattr(self, "_dp_epoch_hint", 0))
        panel_role = kept[0]
        panel_hw, tile_hw = self._encoder_slot_sizes(part, kept)
        withheld: set[str] = (
            {role for role, on in zip(VIDEO_ROLES, keep) if not on}
            if self._match_encoder_views
            else set()
        )
        encoder_views = views
        uniform = {
            role: (
                self._blank_like(frames, panel_hw if role == panel_role else tile_hw)
                if role in withheld
                else self._resize_to(
                    frames, panel_hw if role == panel_role else tile_hw
                )
            )
            for role, frames in encoder_views.items()
        }
        out: dict[str, Any] = {
            "latent_action_present": torch.tensor(
                choose_present_slots(self._latent_action, episode_key, offset, epoch),
                dtype=torch.bool,
            ),
        }
        aux_keys = tuple(AUX_ROLES)
        encoder_cfg = {**self._latent_action, "num_aux_views": 2 * len(aux_keys)}
        out.update(
            build_encoder_slots(
                encoder_cfg,
                uniform,
                core_key=CORE_VIEW,
                aux_keys=aux_keys,
                camera_labels=[VIEW_PHRASE[role] for role in VIDEO_ROLES],
                episode_idx=episode_key,
                start=offset,
                epoch=epoch,
                dataset_name=MEMBER_NAME,
                keep_view_override=(list(keep) if self._match_encoder_views else None),
                slots_are_decoder_tiles=self.SLOTS_ARE_DECODER_TILES,
            )
        )
        return out

    def _caption(self, part: RobocoinPart, ep_slot: int, row0: int) -> str:
        """The episode's own instruction, falling back to the row's remapped ``task_index``."""
        tasks = part.captions[ep_slot] if ep_slot < len(part.captions) else []
        if tasks:
            return random.choice(tasks)
        return self._tasks.get(int(part.row_task[row0]), "")


_PART_ARRAYS: tuple[str, ...] = (
    "pose_state",
    "pose_action",
    "joint_state_a",
    "joint_state_b",
    "joint_action_a",
    "joint_action_b",
    "extra_state_a",
    "extra_state_b",
    "extra_action_a",
    "extra_action_b",
    "rig_extra_state",
    "rig_extra_action",
    "open_state",
    "open_action",
    "row_task",
)


def layout_sentence_for(roles: Sequence[str]) -> str:
    """The decoder's description of the composite it is actually being shown."""
    if len(roles) == 1:
        return f"A single view from {VIEW_PHRASE[roles[0]]}."
    top, rest = roles[0], list(roles[1:])
    if len(rest) == 1:
        return f"The top row is {VIEW_PHRASE[top]}. The bottom row is {VIEW_PHRASE[rest[0]]}."
    return (
        f"The top row is {VIEW_PHRASE[top]}. The bottom row contains two horizontally "
        f"concatenated views: on the left, {VIEW_PHRASE[rest[0]]}; on the right, "
        f"{VIEW_PHRASE[rest[1]]}."
    )


__all__ = [
    "ACTION_FEATURE",
    "ALIGNED_DOMAIN_NAME",
    "ALIGNED_STATS_NAME",
    "ALL_VIDEO_KEYS",
    "ARM_POSE_WIDTH",
    "AUX_ROLES",
    "CORE_VIEW",
    "DEFAULT_FPS",
    "DEFAULT_VIEW_HW",
    "EULER_CONVENTION",
    "FPS_MISMATCH_POLICIES",
    "LEFT_WRIST_VIEW",
    "RIGHT_WRIST_VIEW",
    "STATE_FEATURE",
    "VIDEO_ROLES",
    "VIEW_HW_16_9",
    "VIEW_PHRASE",
    "RobocoinAlignedDataset",
    "RobocoinPart",
    "discover_parts",
    "layout_sentence_for",
    "read_jsonl",
    "resolve_video_keys",
    "GRIPPER_COLUMN_ACTION",
    "GRIPPER_COLUMN_STATE",
    "MEMBER_NAME",
    "NATIVE_POSE_ARM_WIDTH",
    "NATIVE_DIM",
    "NATIVE_JOINT_ARM_WIDTH",
    "NATIVE_JOINT_DIM",
    "NATIVE_JOINT_LEFT",
    "NATIVE_JOINT_RIGHT",
    "native_rot6d",
    "NATIVE_RIG_EXTRA",
    "NATIVE_RIG_EXTRA_DIM",
    "RigExtra",
    "rig_extra_indices",
    "rig_extra_side_slices",
    "rig_extra_specs",
    "non_arm_joint_indices",
    "robocoin_native_joints",
    "NATIVE_LEFT_POS",
    "NATIVE_LEFT_ROT",
    "NATIVE_RIGHT_POS",
    "NATIVE_RIGHT_ROT",
    "POSE_COLUMN_ACTION",
    "POSE_COLUMN_STATE",
    "QUAT_ORDER",
    "ROBOCOIN_ACTION_DIM",
    "SIDES",
    "SRC_ARM_A",
    "SRC_ARM_B",
    "SRC_POSE_WIDTH",
    "RobocoinArms",
    "RobocoinCollection",
    "RobocoinWindow",
    "abs_arm_block",
    "blank_gripper_validity",
    "collection_for",
    "collections",
    "grip_closure",
    "joint_indices",
    "physical_arms",
    "pose_quat_xyzw",
    "robocoin_action_spec",
    "robocoin_aligned_components",
    "robocoin_anchor",
    "robocoin_native_block",
    "robocoin_relative_block",
    "robocoin_stats_path",
    "robocoin_aligned_action",
    "HOLD_MIN_STEPS",
    "HOLD_RELEASE_LIMIT_RADPS",
    "hold_jump",
    "JOINT_ABS_LIMIT_RAD",
    "JOINT_SPEED_LIMIT_RADPS",
    "joint_guard",
    "GRIP_NEXT_FRAME_PARTS",
    "measured_grip_lag",
    "robocoin_episode_grip_intent",
    "robocoin_grip_action_lag",
    "robocoin_init_closure",
    "robocoin_intent_frames",
]
