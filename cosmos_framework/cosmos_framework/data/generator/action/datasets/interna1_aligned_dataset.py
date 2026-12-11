# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""InternRobotics ``InternData-A1`` in the aligned action layout, width 66."""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass, replace as dataclass_replace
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
    Gripper,
    Joint,
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    ABS_LEFT_SLICE,
    ABS_RIGHT_SLICE,
    ALIGNED_WIDTH,
    blank_unobserved_arm,
    GripSignal,
    NATIVE_SLICE,
    REL_JOINT_DIM,
    REL_SLICE,
    relative_block,
    RelativeAnchor,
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
)
from cosmos_framework.data.generator.action.datasets.base_dataset import (
    ActionBaseDataset,
)
from cosmos_framework.data.generator.action.pose_utils import (
    compute_idle_frames,
    convert_rotation,
)

logger: logging.Logger = logging.getLogger(__name__)

# Bounded thread pool and read-ahead window for reading episode parquets during index construction.
_INDEX_READER_THREADS = 4
_INDEX_MAX_IN_FLIGHT = 64

_MAX_PART_DEPTH: int = 3


MEMBER_NAME = "interna1"

ALIGNED_DOMAIN_NAME = "interna1_aligned"

ALIGNED_STATS_NAME = "interna1_aligned_stats.json"

QUAT_ORDER = "wxyz"

POSE_WIDTH = 7
_POSE_POS = slice(0, 3)
_POSE_QUAT = slice(3, POSE_WIDTH)


NATIVE_PER_ARM: int = REL_JOINT_DIM + 1
NATIVE_DIM: int = 2 * NATIVE_PER_ARM
NATIVE_CLOSURE_DIM: int = 2

INTERNA1_ACTION_DIM: int = SHARED_ACTION_DIM + NATIVE_DIM + NATIVE_CLOSURE_DIM

NATIVE_LEFT_ARM: slice = slice(0, REL_JOINT_DIM)
NATIVE_LEFT_GRIPPER: int = REL_JOINT_DIM
NATIVE_RIGHT_ARM: slice = slice(NATIVE_PER_ARM, NATIVE_PER_ARM + REL_JOINT_DIM)
NATIVE_RIGHT_GRIPPER: int = NATIVE_PER_ARM + REL_JOINT_DIM
NATIVE_LEFT_CLOSURE: int = NATIVE_DIM
NATIVE_RIGHT_CLOSURE: int = NATIVE_DIM + 1

GRIP_INTENT_RULE: Rise = Rise(delta=0.10, window=5)
GRIP_INIT_CLOSURE: float = 0.5

_NATIVE_ARM: dict[str, tuple[slice, ...]] = {
    "left": (
        slice(SHARED_ACTION_DIM, SHARED_ACTION_DIM + NATIVE_PER_ARM),
        slice(
            SHARED_ACTION_DIM + NATIVE_LEFT_CLOSURE, SHARED_ACTION_DIM + NATIVE_LEFT_CLOSURE + 1
        ),
    ),
    "right": (
        slice(SHARED_ACTION_DIM + NATIVE_PER_ARM, SHARED_ACTION_DIM + NATIVE_DIM),
        slice(
            SHARED_ACTION_DIM + NATIVE_RIGHT_CLOSURE,
            SHARED_ACTION_DIM + NATIVE_RIGHT_CLOSURE + 1,
        ),
    ),
}

_SIDE_BLOCK_WIDTH: int = POSE_WIDTH + REL_JOINT_DIM + 1

SIDES: tuple[str, str] = ("left", "right")

SINGLE_ARM_SLOT: str = "right"


CAM_HEAD: str = "images.rgb.head"
CAM_HAND_LEFT: str = "images.rgb.hand_left"
CAM_HAND_RIGHT: str = "images.rgb.hand_right"
CAM_HAND: str = "images.rgb.hand"

CORE_KEY: str = CAM_HEAD

ALL_VIDEO_KEYS: tuple[str, ...] = (CAM_HEAD, CAM_HAND_LEFT, CAM_HAND_RIGHT)
_FRANKA_VIDEO_KEYS: tuple[str, ...] = (CAM_HEAD, CAM_HAND)


_SINGLE_VIEWPOINT: dict[str, str] = {
    CAM_HEAD: "third_person_view",
    CAM_HAND_LEFT: "wrist_view",
    CAM_HAND_RIGHT: "wrist_view",
    CAM_HAND: "wrist_view",
}

VIEW_PHRASE: dict[str, str] = {
    CAM_HEAD: "a head-mounted camera looking down over the workspace",
    CAM_HAND_LEFT: "a camera on the left arm's wrist, looking out along its gripper",
    CAM_HAND_RIGHT: "a camera on the right arm's wrist, looking out along its gripper",
    CAM_HAND: "a camera on the arm's wrist, looking out along its gripper",
}

_WRIST_HIDES_ARM: dict[str, str] = {
    CAM_HAND_LEFT: "right",
    CAM_HAND_RIGHT: "left",
}

SOURCE_CORE_HW: tuple[int, int] = (360, 640)

DEFAULT_VIEW_HW: tuple[int, int] = (288, 512)

DEFAULT_FPS: float = 30.0


@dataclass(frozen=True)
class Interna1Embodiment:
    """One of the four robots, and everything about it that the converter needs."""

    key: str
    urdf: str
    bimanual: bool
    n_joints: int
    gripper_open: float

    @property
    def filled_sides(self) -> tuple[str, ...]:
        return SIDES if self.bimanual else (SINGLE_ARM_SLOT,)

    @property
    def blank_sides(self) -> tuple[str, ...]:
        return tuple(s for s in SIDES if s not in self.filled_sides)

    @property
    def video_keys(self) -> tuple[str, ...]:
        """This embodiment's cameras, CORE FIRST."""
        return ALL_VIDEO_KEYS if self.bimanual else _FRANKA_VIDEO_KEYS

    def composite_hw(self, view_hw: tuple[int, int]) -> tuple[int, int]:
        """The aspect-BLIND ``H + H//k`` size for this rig's camera COUNT."""
        from cosmos_framework.data.generator.action.view_composite import (
            composite_shape,
        )

        height, width = int(view_hw[0]), int(view_hw[1])
        return composite_shape(height, width, len(self.video_keys) - 1)


EMBODIMENTS: dict[str, Interna1Embodiment] = {
    "genie1": Interna1Embodiment(
        key="genie1",
        urdf="Agibot_Genie1_120s",
        bimanual=True,
        n_joints=7,
        gripper_open=1.0,
    ),
    "split_aloha": Interna1Embodiment(
        key="split_aloha",
        urdf="AgileX_Split_Aloha_piper100",
        bimanual=True,
        n_joints=6,
        gripper_open=0.1,
    ),
    "lift2": Interna1Embodiment(
        key="lift2",
        urdf="ARX_Lift2",
        bimanual=True,
        n_joints=6,
        gripper_open=0.088,
    ),
    "franka": Interna1Embodiment(
        key="franka",
        urdf="Franka_Panda",
        bimanual=False,
        n_joints=7,
        gripper_open=0.08,
    ),
}


def pose_column(embodiment: Interna1Embodiment, stream: str, side: str) -> str:
    """The ``tcp_to_robot`` column for one arm."""
    if embodiment.bimanual:
        return f"{stream}.{side}_tcp_to_robot_pose"
    return f"{stream}.tcp_to_robot_pose"


def joint_column(embodiment: Interna1Embodiment, stream: str, side: str) -> str:
    if embodiment.bimanual:
        return f"{stream}.{side}_joint.position"
    return f"{stream}.joint.position"


def gripper_column(embodiment: Interna1Embodiment, stream: str, side: str) -> str:
    if embodiment.bimanual:
        return f"{stream}.{side}_gripper.position"
    return f"{stream}.gripper.position"


_TASK_FIELD_SEP = "__"


def path_tokens(path: str | Path) -> set[str]:
    """Every token of ``path`` an embodiment key could legitimately equal."""
    tokens: set[str] = set()
    for component in Path(path).parts:
        lowered = component.lower()
        tokens.add(lowered)
        tokens.update(lowered.split(_TASK_FIELD_SEP))
    return tokens


def select_embodiments(parts: list[Path], embodiments: list[str] | None) -> list[Path]:
    """Keep only the parts belonging to the named embodiments."""
    if embodiments is None:
        return parts
    wanted = [str(e) for e in embodiments]
    unknown = sorted(set(wanted) - set(EMBODIMENTS))
    if unknown:
        raise ValueError(
            f"unknown interna1 embodiment(s) {unknown}; known: {sorted(EMBODIMENTS)}"
        )
    kept: list[Path] = []
    unrecognized: list[str] = []
    for p in parts:
        try:
            emb = embodiment_from_path(p)
        except ValueError:
            unrecognized.append(p.name)
            continue
        if emb.key in wanted:
            kept.append(p)
    if unrecognized:
        logger.warning(
            "interna1 embodiments=%s: skipped %d unrecognized part(s): %s",
            wanted,
            len(unrecognized),
            ", ".join(sorted(unrecognized)[:8]),
        )
    if not kept:
        raise ValueError(
            f"embodiments={wanted} selected none of the {len(parts)} discovered part(s). "
            "A silently empty corpus trains on nothing and reports a plausible loss."
        )
    dropped = len(parts) - len(kept)
    if dropped:
        logger.info(
            "interna1 embodiments=%s: kept %d of %d part(s), dropped %d.",
            wanted,
            len(kept),
            len(parts),
            dropped,
        )
    return kept


def embodiment_from_path(path: str | Path) -> Interna1Embodiment:
    """Pick the embodiment out of a corpus path."""
    tokens = path_tokens(path)
    hits = sorted(key for key in EMBODIMENTS if key in tokens)
    if len(hits) != 1:
        raise ValueError(
            f"cannot name the embodiment from {path!r}: matched {hits or 'nothing'} against "
            f"{sorted(EMBODIMENTS)}. The shipped layout is "
            "interna1_data/interna1_<short>/<group>_tasks__<embodiment>__<variant>__<object>/, "
            "and the embodiment must appear as a whole path component or as a whole "
            f"{_TASK_FIELD_SEP!r}-separated field of one."
        )
    return EMBODIMENTS[hits[0]]


GRIPPER_UNIT_OPEN: float = 1.0

_GRIPPER_UNIT_LO, _GRIPPER_UNIT_HI = 0.5, 1.5


def corrupt_episode_indices(
    part: str | Path, embodiment: Interna1Embodiment
) -> frozenset[int]:
    """Episode indices in this collection whose gripper exceeds :data:`GRIPPER_CORRUPT_ABOVE`."""
    corrupt: set[int] = set()
    stats_path = Path(part) / "meta" / "episodes_stats.jsonl"
    if not stats_path.is_file():
        return frozenset()
    wanted = {gripper_column(embodiment, "states", s) for s in embodiment.filled_sides}
    with stats_path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            blob = json.loads(line)
            stats = blob.get("stats") or {}
            index = blob.get("episode_index")
            if index is None:
                continue
            for col in wanted:
                entry = stats.get(col)
                if not entry or "max" not in entry:
                    continue
                values = np.asarray(entry["max"], dtype=np.float64).reshape(-1)
                if values.size and float(np.nanmax(values)) > GRIPPER_CORRUPT_ABOVE:
                    corrupt.add(int(index))
                    break
    return frozenset(corrupt)


def gripper_episode_max(
    part: str | Path, embodiment: Interna1Embodiment
) -> float | None:
    """Largest ``*_gripper.position`` this collection reaches, over EVERY filled side."""
    stats_path = Path(part) / "meta" / "episodes_stats.jsonl"
    if not stats_path.is_file():
        return None
    wanted = {gripper_column(embodiment, "states", s) for s in embodiment.filled_sides}
    high: float | None = None
    with stats_path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            stats = json.loads(line).get("stats") or {}
            for col in wanted:
                entry = stats.get(col)
                if not entry or "max" not in entry:
                    continue
                for value in np.asarray(entry["max"], dtype=np.float64).reshape(-1):
                    if np.isfinite(value):
                        high = float(value) if high is None else max(high, float(value))
    return high


def detect_gripper_open(part: str | Path, embodiment: Interna1Embodiment) -> float:
    """The value ``*_gripper.position`` actually reaches at fully open, for THIS collection."""
    if float(embodiment.gripper_open) == float(GRIPPER_UNIT_OPEN):
        return float(embodiment.gripper_open)
    high = gripper_episode_max(part, embodiment)
    if high is None:
        return embodiment.gripper_open

    declared = float(embodiment.gripper_open)
    if high <= _GRIPPER_UNIT_HI * declared:
        return declared
    if (
        _GRIPPER_UNIT_LO * GRIPPER_UNIT_OPEN
        <= high
        <= _GRIPPER_UNIT_HI * GRIPPER_UNIT_OPEN
    ):
        return float(GRIPPER_UNIT_OPEN)
    raise ValueError(
        f"{embodiment.key}: {Path(part).name} reports a fully-open gripper of {high:.4g}, which "
        f"exceeds both the declared {declared:.4g} and a normalised {GRIPPER_UNIT_OPEN:.4g} by "
        f"more than x{_GRIPPER_UNIT_HI}. Refusing to guess: choosing the declared unit for a "
        "normalised collection makes `grip_closure` clip to a constant 0.0 and the channel goes "
        "dead without raising."
    )


def with_detected_gripper_open(
    embodiment: Interna1Embodiment, part: str | Path
) -> Interna1Embodiment:
    """``embodiment`` with ``gripper_open`` replaced by this collection's measured value."""
    return dataclass_replace(
        embodiment, gripper_open=detect_gripper_open(part, embodiment)
    )


def verify_embodiment(
    embodiment: Interna1Embodiment,
    *,
    columns: list[str] | set[str],
    n_joints: int,
    gripper_high: float | None = None,
) -> None:
    """Raise unless the parquet's own schema matches what the path claimed."""
    cols = set(columns)
    saw_bimanual = any(c.startswith("states.left_") for c in cols)
    if saw_bimanual != embodiment.bimanual:
        raise ValueError(
            f"{embodiment.key}: path says bimanual={embodiment.bimanual} but the schema says "
            f"{saw_bimanual} (states.left_* {'present' if saw_bimanual else 'absent'})"
        )
    if int(n_joints) != embodiment.n_joints:
        raise ValueError(
            f"{embodiment.key}: path says {embodiment.n_joints} joints per arm, the data has "
            f"{int(n_joints)}"
        )
    if gripper_high is not None:
        ratio = float(gripper_high) / embodiment.gripper_open
        if ratio > GRIPPER_CORRUPT_ABOVE:
            raise ValueError(
                f"{embodiment.key}: gripper.position reaches {gripper_high:.4g} against an expected "
                f"fully-open {embodiment.gripper_open:.4g} (ratio {ratio:.3g}). Either the "
                "embodiment is misidentified or its gripper scale changed."
            )


def resolve_embodiment(
    path: str | Path,
    *,
    columns: list[str] | set[str],
    n_joints: int,
    gripper_high: float | None = None,
    detect_units_from: str | Path | None = None,
) -> Interna1Embodiment:
    """:func:`embodiment_from_path` cross-checked by :func:`verify_embodiment`."""
    embodiment = embodiment_from_path(path)
    if detect_units_from is not None:
        embodiment = with_detected_gripper_open(embodiment, detect_units_from)
    verify_embodiment(
        embodiment, columns=columns, n_joints=n_joints, gripper_high=gripper_high
    )
    return embodiment


def pose_columns(embodiment: Interna1Embodiment) -> tuple[str, ...]:
    """Every ``*_tcp_to_robot_pose`` column this embodiment would need, present or not."""
    return tuple(
        pose_column(embodiment, stream, side)
        for stream in ("states", "actions")
        for side in embodiment.filled_sides
    )


def release_has_pose(
    embodiment: Interna1Embodiment, columns: list[str] | set[str]
) -> bool:
    """Does this release carry the pose columns, so ``[0:34]`` can be filled?"""
    have = set(columns)
    wanted = pose_columns(embodiment)
    present = tuple(c for c in wanted if c in have)
    if present and len(present) != len(wanted):
        raise Interna1SchemaError(
            f"{embodiment.key}: this release carries {list(present)} but not "
            f"{[c for c in wanted if c not in have]}. A pose that covers part of the robot is "
            "refused: blanking the rest would record 'this corpus has no pose' for a corpus that "
            "half does, and the two are indistinguishable in `action_valid` afterwards."
        )
    return bool(present)


def required_columns(
    embodiment: Interna1Embodiment, *, has_pose: bool = True
) -> tuple[str, ...]:
    """Every parquet column :func:`interna1_aligned_action` reads, for this embodiment."""
    columns = (
        (pose_column, joint_column, gripper_column)
        if has_pose
        else (joint_column, gripper_column)
    )
    return tuple(
        column(embodiment, stream, side)
        for stream in ("states", "actions")
        for side in embodiment.filled_sides
        for column in columns
    )


def missing_columns(
    embodiment: Interna1Embodiment,
    columns: list[str] | set[str],
    *,
    has_pose: bool = True,
) -> tuple[str, ...]:
    """Which of :func:`required_columns` a release does not ship."""
    have = set(columns)
    return tuple(
        c for c in required_columns(embodiment, has_pose=has_pose) if c not in have
    )


class Interna1SchemaError(ValueError):
    """A release that cannot feed this converter, named rather than described."""


def explain_missing_columns(
    embodiment: Interna1Embodiment, missing: Sequence[str], where: Any
) -> Interna1SchemaError:
    """The error for a release missing a column that CANNOT be blanked."""
    return Interna1SchemaError(
        f"{where}: this release does not carry the columns "
        f"{list(missing)} that the {embodiment.key} converter requires. These are NOT the pose "
        "columns -- an absent `*_tcp_to_robot_pose` is supported and ships blank and masked. A "
        "missing `*_joint.position` or `*_gripper.position` cannot be blanked: with the pose "
        "already absent they are the member's entire remaining content ([34:66]), so blanking them "
        "too would emit 66 channels of nothing. Do NOT substitute `gripper.pose` (6-wide euler, "
        "gripper not TCP, franka only) or joint-space forward kinematics."
    )


def interna1_native_components() -> list[Any]:
    """The 16 native channels as FOUR components, one per quantity, in channel order."""
    return [
        Joint(n=REL_JOINT_DIM, label="arm_joint", prefix="left_native"),
        Gripper(prefix="left_native"),
        Joint(n=REL_JOINT_DIM, label="arm_joint", prefix="right_native"),
        Gripper(prefix="right_native"),
    ]


def interna1_closure_components() -> list[Any]:
    """The two normalised closure channels, left then right."""
    return [
        GripSignal("native_grip_closure", prefix="left"),
        GripSignal("native_grip_closure", prefix="right"),
    ]


def interna1_aligned_components() -> list[Any]:
    """interna1's 66 aligned-layout channels as ``ActionSpec`` components, in channel order."""
    return [
        *shared_spec_blocks(),
        *interna1_native_components(),
        *interna1_closure_components(),
    ]


def interna1_action_spec() -> ActionSpec:
    return build_action_spec(*interna1_aligned_components())


def interna1_stats_path() -> Path:
    """This member's own aligned-layout stats file."""
    return normalizer_stats_dir() / ALIGNED_STATS_NAME


def grip_closure(position: Any, embodiment: Interna1Embodiment) -> np.ndarray:
    """``*_gripper.position`` -> closure in ``[0, 1]``, 0 = open, 1 = closed."""
    pos = np.asarray(position, dtype=np.float64).reshape(-1)
    if embodiment.gripper_open <= 0.0:
        raise ValueError(f"{embodiment.key}: gripper_open must be positive")
    return (1.0 - np.clip(pos / embodiment.gripper_open, 0.0, 1.0)).astype(np.float32)


def interna1_episode_grip_intent(
    action_grip: dict[str, np.ndarray],
    state0_grip: dict[str, float],
    embodiment: Interna1Embodiment,
) -> dict[str, tuple[np.ndarray, bool]]:
    """``{side: ([T] int8 intent, init)}`` for ONE episode, one entry per FILLED side."""
    out: dict[str, tuple[np.ndarray, bool]] = {}
    for side in embodiment.filled_sides:
        x0 = float(grip_closure([state0_grip[side]], embodiment)[0])
        init = x0 >= GRIP_INIT_CLOSURE
        c = episode_intent(
            grip_closure(action_grip[side], embodiment),
            GRIP_INTENT_RULE,
            init=init,
            x_prev=x0,
        )
        out[side] = (c, init)
    return out


def abs_arm_block(pose: Any, closure: Any) -> np.ndarray:
    """``[T,7]`` pose + ``[T]`` closure -> ``[T,10]`` = ``pos(3) + rot6d(6) + gripper(1)``."""
    pose_arr = np.asarray(pose, dtype=np.float64)
    if pose_arr.ndim != 2 or pose_arr.shape[1] != POSE_WIDTH:
        raise ValueError(
            f"pose must have shape (T, {POSE_WIDTH}); got {pose_arr.shape}"
        )
    grip = np.asarray(closure, dtype=np.float64).reshape(-1)
    if grip.shape[0] != pose_arr.shape[0]:
        raise ValueError(
            f"closure has {grip.shape[0]} rows, pose has {pose_arr.shape[0]}"
        )
    rot6d = np.asarray(
        convert_rotation(
            pose_arr[:, _POSE_QUAT],
            input_format=f"quat_{QUAT_ORDER}",
            output_format="rot6d",
        ),
        dtype=np.float64,
    )
    return np.concatenate(
        [pose_arr[:, _POSE_POS], rot6d, grip[:, None]], axis=1
    ).astype(np.float32)


@dataclass(frozen=True)
class Interna1Streams:
    """One window's raw columns, row 0 INCLUDED, per side."""

    pose: dict[str, np.ndarray | None]
    joint: dict[str, np.ndarray | None]
    grip: dict[str, np.ndarray | None]

    def rows(self) -> int:
        for value in (*self.pose.values(), *self.joint.values(), *self.grip.values()):
            if value is not None:
                return int(np.asarray(value).shape[0])
        raise ValueError("every stream is None; there is nothing to convert")

    def pose_available(self, embodiment: Interna1Embodiment) -> bool:
        """Whether the filled sides carry a pose; refuses a window where only some of them do."""
        have = {self.pose[side] is not None for side in embodiment.filled_sides}
        if len(have) != 1:
            raise ValueError(
                f"{embodiment.key}: some filled sides carry a pose and others do not "
                f"({ {s: self.pose[s] is not None for s in embodiment.filled_sides} }). One arm "
                "posed and the other blank is refused -- see `release_has_pose`."
            )
        return have.pop()


def streams_from_columns(
    read: Any, embodiment: Interna1Embodiment, stream: str, *, has_pose: bool = True
) -> Interna1Streams:
    """Build :class:`Interna1Streams` by calling ``read(column_name)`` for each column we need."""
    pose: dict[str, np.ndarray | None] = {"left": None, "right": None}
    joint: dict[str, np.ndarray | None] = {"left": None, "right": None}
    grip: dict[str, np.ndarray | None] = {"left": None, "right": None}
    for side in embodiment.filled_sides:
        if has_pose:
            pose[side] = np.asarray(
                read(pose_column(embodiment, stream, side)), dtype=np.float64
            )
        joint[side] = np.asarray(
            read(joint_column(embodiment, stream, side)), dtype=np.float64
        )
        grip[side] = np.asarray(
            read(gripper_column(embodiment, stream, side)), dtype=np.float64
        ).reshape(-1)
    return Interna1Streams(pose=pose, joint=joint, grip=grip)


def episode_anchor(
    episode_frame0: Interna1Streams, embodiment: Interna1Embodiment
) -> RelativeAnchor:
    """The :class:`RelativeAnchor` for the episode, from its frame-0 row."""
    if episode_frame0.rows() != 1:
        raise ValueError(
            f"the anchor must be exactly one row; got {episode_frame0.rows()}. Slice the episode's "
            "first frame before calling."
        )
    has_pose = episode_frame0.pose_available(embodiment)
    kwargs: dict[str, Any] = {}
    for side in embodiment.filled_sides:
        pose = episode_frame0.pose[side]
        joint = episode_frame0.joint[side]
        if joint is None or (has_pose and pose is None):
            raise ValueError(
                f"{embodiment.key}: side {side} is filled but its anchor is None"
            )
        if has_pose:
            kwargs[f"{side}_pos"] = np.asarray(pose, dtype=np.float64)[0, _POSE_POS]
            kwargs[f"{side}_quat"] = np.asarray(pose, dtype=np.float64)[0, _POSE_QUAT]
        kwargs[f"{side}_joint"] = np.asarray(joint, dtype=np.float64)[0]
    return RelativeAnchor(**kwargs)


def interna1_aligned_action(
    window: Interna1Streams,
    *,
    anchor: RelativeAnchor,
    embodiment: Interna1Embodiment,
    grip_intent: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One window -> ``([T, 66] values, [T, 66] action_valid)``, both float32."""
    n_rows = window.rows()
    has_pose = window.pose_available(embodiment)
    values = np.zeros((n_rows, INTERNA1_ACTION_DIM), dtype=np.float32)
    native_valid = np.zeros((n_rows, NATIVE_DIM + NATIVE_CLOSURE_DIM), dtype=np.float32)

    abs_slots = {"left": ABS_LEFT_SLICE, "right": ABS_RIGHT_SLICE}
    native_arm = {"left": NATIVE_LEFT_ARM, "right": NATIVE_RIGHT_ARM}
    native_grip = {"left": NATIVE_LEFT_GRIPPER, "right": NATIVE_RIGHT_GRIPPER}
    native_closure = {"left": NATIVE_LEFT_CLOSURE, "right": NATIVE_RIGHT_CLOSURE}
    grip_valid: list[int] = []
    rel_kwargs: dict[str, Any] = {}

    for side in embodiment.filled_sides:
        pose = window.pose[side]
        joint = window.joint[side]
        grip = window.grip[side]
        if joint is None or grip is None or (has_pose and pose is None):
            raise ValueError(
                f"{embodiment.key}: side {side} is filled but a stream is None"
            )
        joint_arr = np.asarray(joint, dtype=np.float64)
        if joint_arr.shape[1] != embodiment.n_joints:
            raise ValueError(
                f"{embodiment.key}: expected {embodiment.n_joints} joints, got "
                f"{joint_arr.shape[1]}"
            )

        closure = grip_closure(grip, embodiment)
        if has_pose:
            values[:, abs_slots[side]] = abs_arm_block(pose, closure)
            rel_kwargs[f"{side}_pos"] = np.asarray(pose, dtype=np.float64)[:, _POSE_POS]
            rel_kwargs[f"{side}_quat"] = np.asarray(pose, dtype=np.float64)[
                :, _POSE_QUAT
            ]
        rel_kwargs[f"{side}_joint"] = joint_arr

        arm = native_arm[side]
        base = NATIVE_SLICE.start
        values[:, base + arm.start : base + arm.start + joint_arr.shape[1]] = (
            joint_arr.astype(np.float32)
        )
        native_valid[:, arm.start : arm.start + joint_arr.shape[1]] = 1.0
        values[:, base + native_grip[side]] = np.asarray(grip, dtype=np.float32)
        native_valid[:, native_grip[side]] = 1.0
        values[:, base + native_closure[side]] = closure
        native_valid[:, native_closure[side]] = 1.0
        grip_chan = abs_slots[side].stop - 1
        if grip_intent is not None:
            values[:, grip_chan] = np.asarray(
                grip_intent[side], dtype=np.float32
            ).reshape(n_rows)
            grip_valid.append(grip_chan)
        elif has_pose:
            values[:, grip_chan] = (closure >= GRIP_INIT_CLOSURE).astype(np.float32)

    rel = relative_block(n_rows, quat_order=QUAT_ORDER, anchor=anchor, **rel_kwargs)
    if rel.left_joint_overflow is not None or rel.right_joint_overflow is not None:
        raise ValueError(
            "relative_block returned joint overflow, so an interna1 arm now has more than "
            f"{REL_JOINT_DIM} joints and the surplus must be appended natively. The "
            "widest measured arm is 7."
        )
    values[:, REL_SLICE] = rel.values

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=has_pose and "left" in embodiment.filled_sides,
        abs_right=has_pose and "right" in embodiment.filled_sides,
        native_valid=native_valid,
    )
    valid[:, grip_valid] = 1.0
    if valid.shape != values.shape:
        raise ValueError(
            f"action_valid {valid.shape} does not match the action {values.shape}; "
            "flow_matching broadcasts rather than raising on some mismatches."
        )
    registered = ALIGNED_WIDTH[ALIGNED_DOMAIN_NAME]
    if values.shape[1] != INTERNA1_ACTION_DIM or values.shape[1] != registered:
        raise ValueError(
            f"emitted {values.shape[1]} channels, but INTERNA1_ACTION_DIM is {INTERNA1_ACTION_DIM} and "
            f"ALIGNED_WIDTH[{ALIGNED_DOMAIN_NAME!r}] is {registered}. Blanking a channel "
            "must never change the width -- a blank channel is declared, emitted and counted."
        )
    return values, valid


def case_b_rows(
    row0: int, *, chunk_length: int, stride: int, episode_rows: int
) -> tuple[int, np.ndarray]:
    """``(state_row, action_rows)`` for one Case B sample: 1 measured state + ``chunk_length`` commands."""
    if chunk_length < 1 or stride < 1:
        raise ValueError(
            f"chunk_length and stride must be >= 1; got {chunk_length}, {stride}"
        )
    if row0 < 0:
        raise ValueError(f"row0 must be >= 0; got {row0}")
    rows = row0 + np.arange(1, chunk_length + 1, dtype=np.int64) * stride - 1
    if int(rows[-1]) >= episode_rows:
        raise IndexError(
            f"window at row {row0} needs action row {int(rows[-1])} but the episode has "
            f"{episode_rows} rows; the window index handed out a window that does not fit."
        )
    return int(row0), rows


def case_b_window(
    states: Interna1Streams,
    actions: Interna1Streams,
    *,
    state_row: int,
    action_rows: np.ndarray,
    embodiment: Interna1Embodiment,
) -> Interna1Streams:
    """Stack ``states[state_row]`` on top of ``actions[action_rows]`` -> ``[chunk_length+1, ...]``."""
    out_pose: dict[str, np.ndarray | None] = {"left": None, "right": None}
    out_joint: dict[str, np.ndarray | None] = {"left": None, "right": None}
    out_grip: dict[str, np.ndarray | None] = {"left": None, "right": None}
    for side in embodiment.filled_sides:
        for src_s, src_a, dst in (
            (states.pose, actions.pose, out_pose),
            (states.joint, actions.joint, out_joint),
            (states.grip, actions.grip, out_grip),
        ):
            if src_s[side] is None and src_a[side] is None:
                continue
            if src_s[side] is None or src_a[side] is None:
                raise ValueError(
                    f"{embodiment.key}: side {side} has this stream in one of states/actions and "
                    "not the other. Case B reads both, so the two must agree about what exists."
                )
            head = np.asarray(src_s[side], dtype=np.float64)[state_row : state_row + 1]
            tail = np.asarray(src_a[side], dtype=np.float64)[action_rows]
            dst[side] = np.concatenate([head, tail], axis=0)
    return Interna1Streams(pose=out_pose, joint=out_joint, grip=out_grip)


_SIDE_SHARED_STEMS: tuple[str, ...] = (
    "pos",
    "rot",
    "gripper",
    "rel_pos",
    "rel_quat",
    "rel_joint",
)

POSE_BLANK_STEMS: tuple[str, ...] = ("pos", "rot", "rel_pos", "rel_quat")


def _blank_shared_blocks(
    embodiment: Interna1Embodiment, *, has_pose: bool = True
) -> tuple[str, ...]:
    """Names of the SHARED ``ACTION_BLOCK_BOUNDS`` blocks this (embodiment, release) pair leaves blank."""
    blocks: list[str] = []
    for side in SIDES:
        if side in embodiment.blank_sides:
            stems: tuple[str, ...] = _SIDE_SHARED_STEMS
        elif not has_pose:
            stems = POSE_BLANK_STEMS
        else:
            continue
        blocks.extend(f"{side}_{stem}" for stem in stems)
    return tuple(blocks)


def _blank_channels(
    embodiment: Interna1Embodiment, *, has_pose: bool = True
) -> np.ndarray:
    """Absolute channel indices dropped before idle detection."""
    out: set[int] = set()
    for block in _blank_shared_blocks(embodiment, has_pose=has_pose):
        out.update(range(*ACTION_BLOCK_BOUNDS[block]))
    base = NATIVE_SLICE.start
    native_arm = {"left": NATIVE_LEFT_ARM, "right": NATIVE_RIGHT_ARM}
    native_grip = {"left": NATIVE_LEFT_GRIPPER, "right": NATIVE_RIGHT_GRIPPER}
    native_closure = {"left": NATIVE_LEFT_CLOSURE, "right": NATIVE_RIGHT_CLOSURE}
    for side in embodiment.blank_sides:
        arm = native_arm[side]
        out.update(range(base + arm.start, base + arm.stop))
        out.add(base + native_grip[side])
        out.add(base + native_closure[side])
    return np.asarray(sorted(out), dtype=np.int64)


def _kept_components(
    embodiment: Interna1Embodiment, *, has_pose: bool = True
) -> tuple[list[Any], np.ndarray]:
    """``(components to KEEP, channels to DROP)`` for idle detection, derived together."""
    blank = {int(c) for c in _blank_channels(embodiment, has_pose=has_pose)}
    keep: list[Any] = []
    dropped: list[int] = []
    start = 0
    for component in interna1_aligned_components():
        width = len(component.names())
        span = set(range(start, start + width))
        if span <= blank:
            dropped.extend(sorted(span))
        elif span & blank:
            raise ValueError(
                f"{embodiment.key}: the blank channel set cuts component "
                f"{component.names()[0]!r} (channels {start}..{start + width - 1}) in half -- "
                f"{sorted(span & blank)} is blank and the rest is not. A reduced spec is built "
                "from whole components, so a partial block cannot be dropped."
            )
        else:
            keep.append(component)
        start += width
    if sorted(dropped) != sorted(blank):
        raise ValueError(
            f"{embodiment.key}: the components cover blank channels {sorted(dropped)} but "
            f"`ACTION_BLOCK_BOUNDS` and the native offsets say {sorted(blank)}. The two derivations "
            "of the blank set disagree."
        )
    return keep, np.asarray(sorted(dropped), dtype=np.int64)


def interna1_idle_frames(
    action: Any,
    embodiment: Interna1Embodiment,
    *,
    fps: float,
    min_streak: int = 3,
    has_pose: bool = True,
) -> int:
    """Idle frames, with every BLANK CHANNEL DROPPED before the shared detector ever sees it."""
    arr = np.asarray(action, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != INTERNA1_ACTION_DIM:
        raise ValueError(f"action must be (T, {INTERNA1_ACTION_DIM}); got {arr.shape}")

    components, blank = _kept_components(embodiment, has_pose=has_pose)
    if blank.size == 0:
        kept_action = arr
        kept_spec = interna1_action_spec()
    else:
        drop = {int(i) for i in blank}
        keep = [i for i in range(INTERNA1_ACTION_DIM) if i not in drop]
        if not keep:
            raise ValueError(
                f"{embodiment.key}: every channel is blank, so there is nothing to run idle "
                "detection over. A member with no live channel should not have been built."
            )
        kept_action = arr[:, keep]
        kept_spec = build_action_spec(*components)
        if kept_spec.dim != kept_action.shape[1]:
            raise ValueError(
                f"dropped {blank.size} blank channels leaving {kept_action.shape[1]}, but the "
                f"reduced spec is {kept_spec.dim} wide. The two must be derived from the "
                "same component list or idle detection reads the wrong channels."
            )

    return int(
        compute_idle_frames(
            torch.from_numpy(np.ascontiguousarray(kept_action)),
            kept_spec,
            eps_t=5e-3 / fps,
            eps_r=np.deg2rad(1.5) / fps,
            eps_g=1e-2,
            joint_threshold=5e-3 / fps,
            min_streak=min_streak,
        )
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """``meta/*.jsonl`` -> a list of rows."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


GRIPPER_CORRUPT_ABOVE: float = 2.0


def discover_parts(root: Path, parts: list[str] | None = None) -> list[Path]:
    """Every LeRobot part under ``root``."""
    root = Path(root)
    if (root / "meta" / "info.json").is_file():
        if parts:
            raise ValueError(
                f"{root} is a single part directory; `parts` cannot select within it"
            )
        return [root]

    found: list[Path] = []

    def walk(directory: Path, depth: int) -> None:
        if depth > _MAX_PART_DEPTH:
            return
        for child in sorted(directory.iterdir()):
            if not child.is_dir():
                continue
            if (child / "meta" / "info.json").is_file():
                found.append(child)
                continue
            walk(child, depth + 1)

    walk(root, 0)

    dropped: list[str] = []
    partial: list[tuple[str, int, int]] = []
    kept: list[Path] = []
    for candidate in found:
        try:
            emb = embodiment_from_path(candidate)
        except Exception:  # noqa: BLE001 -- an unidentifiable part is not this screen's business
            kept.append(candidate)
            continue
        bad = corrupt_episode_indices(candidate, emb)
        if not bad:
            kept.append(candidate)
            continue
        total = sum(1 for _ in (candidate / "meta" / "episodes_stats.jsonl").open())
        if len(bad) >= total:
            dropped.append(candidate.name)
        else:
            partial.append((candidate.name, len(bad), total))
            kept.append(candidate)
    found = kept
    if dropped:
        logger.warning(
            "interna1: dropping %d collection(s) with NO clean episode (gripper > %.3g): %s",
            len(dropped),
            GRIPPER_CORRUPT_ABOVE,
            ", ".join(sorted(dropped)),
        )
    if partial:
        logger.warning(
            "interna1: %d collection(s) keep their clean episodes and drop %d corrupt one(s) "
            "(gripper > %.3g): %s",
            len(partial),
            sum(n for _, n, _ in partial),
            GRIPPER_CORRUPT_ABOVE,
            ", ".join(f"{n} ({b}/{t})" for n, b, t in sorted(partial)),
        )

    if parts:
        wanted = set(parts)
        found = [p for p in found if p.name in wanted]
        missing = wanted - {p.name for p in found}
        if missing:
            raise FileNotFoundError(
                f"requested part(s) not under {root}: {sorted(missing)}"
            )
    if not found:
        raise FileNotFoundError(
            f"{root} holds no LeRobot part (no meta/info.json within {_MAX_PART_DEPTH} levels). "
            "The shipped tree nests them as "
            "interna1_data/interna1_<short>/<group>_tasks__<embodiment>__.../meta/info.json"
        )
    return found


def layout_sentence_for(kept_keys: Sequence[str]) -> str:
    """The decoder's description of the composite it is ACTUALLY being shown."""
    if len(kept_keys) == 1:
        return f"A single view from {VIEW_PHRASE[kept_keys[0]]}."
    top, rest = kept_keys[0], list(kept_keys[1:])
    if len(rest) == 1:
        return f"The top row is {VIEW_PHRASE[top]}. The bottom row is {VIEW_PHRASE[rest[0]]}."
    return (
        f"The top row is {VIEW_PHRASE[top]}. The bottom row contains two horizontally "
        f"concatenated views: on the left, {VIEW_PHRASE[rest[0]]}; on the right, "
        f"{VIEW_PHRASE[rest[1]]}."
    )


class Interna1AlignedDataset(ActionBaseDataset):
    """InternData-A1 windows: a 66-D aligned action plus 1-3 camera views."""

    _emit_action_valid: bool = True

    SLOTS_ARE_DECODER_TILES: bool = True

    def __init__(
        self,
        root: str,
        *,
        fps: float = DEFAULT_FPS,
        chunk_length: int = 16,
        mode: str = "wam",
        pose_convention: str = "backward_framewise",
        tolerance_s: float = 1e-3,
        action_normalization: str | None = None,
        sample_stride: int = 1,
        view_hw: tuple[int, int] = DEFAULT_VIEW_HW,
        view_policy: str = "single_or_all",
        p_single_view: float = 0.5,
        match_encoder_views: bool = True,
        mask_unobserved_arm: bool = True,
        min_episode_length: int = 0,
        parts: list[str] | None = None,
        embodiments: list[str] | None = None,
        allow_mixed_view_counts: bool = True,
        allow_mixed_pose: bool = False,
        latent_action: dict | None = None,
    ) -> None:
        from cosmos_framework.data.generator.action.view_composite import VIEW_POLICIES
        from torch.utils.data import Dataset

        if pose_convention != "backward_framewise":
            raise NotImplementedError(
                f"{type(self).__name__} only supports backward_framewise pose deltas."
            )
        if view_policy not in VIEW_POLICIES:
            raise ValueError(
                f"view_policy must be one of {VIEW_POLICIES}, got {view_policy!r}"
            )
        if view_policy == "single_core_or_all" and ALL_VIDEO_KEYS[0] != CORE_KEY:
            raise AssertionError(
                f"view_policy='single_core_or_all' pins camera index 0, but ALL_VIDEO_KEYS[0] is "
                f"{ALL_VIDEO_KEYS[0]!r}, not CORE_KEY {CORE_KEY!r}."
            )
        Dataset.__init__(self)
        self._view_hw = (int(view_hw[0]), int(view_hw[1]))
        self._view_policy = view_policy
        self._p_single_view = float(p_single_view)
        self._match_encoder_views = bool(match_encoder_views)
        self._mask_unobserved_arm = bool(mask_unobserved_arm)
        self._latent_action = latent_action
        self._init_base_fields(
            root=root,
            fps=fps,
            chunk_length=chunk_length,
            mode=mode,
            pose_convention=pose_convention,
            tolerance_s=tolerance_s,
            action_normalization=action_normalization,
            sample_stride=sample_stride,
        )
        if action_normalization is not None and not interna1_stats_path().is_file():
            raise FileNotFoundError(
                f"{interna1_stats_path()} not found. Fit it with "
                "`python -m cosmos_framework.data.generator.action.stats_fit`, or pass action_normalization=None "
                "to train on raw channels deliberately."
            )
        self._build_index(
            parts,
            min_episode_length,
            allow_mixed_view_counts,
            allow_mixed_pose,
            embodiments,
        )
        self._check_latent_action_cfg()
        self._patch_decoder_cache()

    def _init_base_fields(
        self,
        *,
        root: str,
        fps: float,
        chunk_length: int,
        mode: str,
        pose_convention: str,
        tolerance_s: float,
        action_normalization: str | None,
        sample_stride: int,
    ) -> None:
        """Every attribute ``ActionBaseDataset.__init__`` sets, set here instead."""
        from cosmos_framework.data.generator.action.domain_utils import get_domain_id

        self._fps = float(fps)
        self._dt = 1.0 / self._fps
        self._chunk_length = int(chunk_length)
        if self._chunk_length < 1:
            raise ValueError(f"chunk_length must be >= 1, got {self._chunk_length}")
        self._sample_stride = int(sample_stride)
        if self._sample_stride < 1:
            raise ValueError(f"sample_stride must be >= 1, got {self._sample_stride}")
        self._mode = mode
        self._pose_convention = pose_convention
        self._tolerance_s = float(tolerance_s)
        self._viewpoint = "concat_view"
        self._domain_name = ALIGNED_DOMAIN_NAME
        try:
            self._domain_id = get_domain_id(ALIGNED_DOMAIN_NAME)
        except KeyError as exc:
            raise KeyError(
                f"{ALIGNED_DOMAIN_NAME!r} is not registered. It must appear in BOTH "
                "`domain_utils` tables and in `aligned_action.ALIGNED_DOMAIN` / "
                "`ALIGNED_WIDTH`."
            ) from exc
        self._action_normalization = action_normalization
        self._norm_stats: dict[str, torch.Tensor] | None = None
        self._idle_embodiment: Interna1Embodiment | None = None
        self._idle_has_pose: bool | None = None
        self._root = Path(root)
        self._info: dict[str, Any] = {}
        self._episodes: dict[int, dict[str, Any]] = {}
        self._tasks: dict[int, str] = {}
        self._rows_cache: list[dict[str, Any]] | None = None

    def _resolve_frame_stride(self, source_fps: float) -> int:
        """The declared fps must divide the source's, and the ratio becomes the FRAME stride."""
        if not source_fps:
            return 1
        ratio = source_fps / self._fps
        stride = int(round(ratio))
        if stride < 1 or abs(ratio - stride) > 1e-6:
            raise ValueError(
                f"fps={self._fps} but the corpus records {source_fps}, and "
                f"{source_fps}/{self._fps} = {ratio:.6f} is not a positive integer. No fixed frame "
                "stride reproduces the target rate, so the decoder would be asked for frames off "
                "the source grid."
            )
        return stride

    def _check_latent_action_cfg(self) -> None:
        if self._latent_action is None:
            return
        n_aux = int(self._latent_action.get("num_aux_views", 0))
        legal = {0} | {2 * (len(keys) - 1) for keys in self._camera_sets}
        if n_aux not in legal:
            raise ValueError(
                f"latent_action.num_aux_views={n_aux}; the embodiments in this root have "
                f"{sorted({len(k) - 1 for k in self._camera_sets})} auxiliary camera(s), so the "
                f"only coherent values are {sorted(legal)}."
            )
        if (
            self._match_encoder_views
            and n_aux
            and not self._latent_action.get("per_view_drop")
        ):
            raise ValueError(
                "match_encoder_views=True needs latent_action.per_view_drop=True: the prompt schema "
                "groups every auxiliary camera into one channel otherwise, so it renders all the "
                "aux views or none while the pixels follow the per-camera draw."
            )
        if self.SLOTS_ARE_DECODER_TILES and not self._latent_action.get("frame_hw"):
            raise ValueError(
                "latent_action.frame_hw is unset. This dataset ships per-sample `encoder_slot_tiles`, "
                "so its value is not used, but the key must still be present or "
                "`text_tokenizer` skips the interval view-sizing block entirely and resizes by the "
                "`*_max_pixels` path instead: it runs, it produces plausible latents, and it is "
                "not what training did."
            )
        cfg_frames = self._latent_action.get("num_frames")
        if cfg_frames is not None and int(cfg_frames) != self._chunk_length + 1:
            raise ValueError(
                f"latent_action.num_frames={int(cfg_frames)} but chunk_length={self._chunk_length} "
                f"yields {self._chunk_length + 1} observation frames. Nothing else cross-checks "
                "these two, and they disagree only inside the first forward."
            )

    def _patch_decoder_cache(self) -> None:
        """Bound lerobot's per-worker video-decoder cache -- unbounded upstream."""
        try:
            from cosmos_framework.data.generator.action.datasets.cosmos3_action_lerobot import (
                _patch_decoder_cache,
            )

            _patch_decoder_cache()
        except ImportError:
            logger.warning(
                "lerobot is not importable, so the video-decoder cache is unbounded and "
                "`__getitem__` will fail when it reaches `decode_video_frames`. The action index "
                "is unaffected."
            )

    def _load_part(self, part: Path) -> tuple[dict[str, Any], Interna1Embodiment, bool]:
        """``meta/info.json``, the embodiment, and whether this part carries a pose."""
        info = json.loads((part / "meta" / "info.json").read_text())
        features = info.get("features", {})
        embodiment = embodiment_from_path(part)
        joint_feature = features.get(
            joint_column(embodiment, "states", embodiment.filled_sides[0])
        )
        if joint_feature is None:
            raise ValueError(
                f"{part}: meta/info.json declares no "
                f"{joint_column(embodiment, 'states', embodiment.filled_sides[0])!r} feature, so "
                "the path's embodiment claim cannot be verified against the schema."
            )
        embodiment = resolve_embodiment(
            part,
            columns=list(features),
            n_joints=int(joint_feature["shape"][0]),
            detect_units_from=part,
        )
        has_pose = release_has_pose(embodiment, list(features))
        missing = missing_columns(embodiment, list(features), has_pose=has_pose)
        if missing:
            raise explain_missing_columns(embodiment, missing, part)
        if not has_pose:
            logger.info(
                "%s: no *_tcp_to_robot_pose in this release, so [0:34] (the absolute arms and the "
                "relative hands) ships 0.0 with action_valid 0. The relative ARM joints [34:48] "
                "and the native tail [48:64] are real. Width is unchanged at %d.",
                part.name,
                INTERNA1_ACTION_DIM,
            )
        for key in embodiment.video_keys:
            if key not in features:
                raise ValueError(
                    f"{part}: meta/info.json declares no {key!r} feature. {embodiment.key} is "
                    f"expected to carry {list(embodiment.video_keys)}; a camera resolved from the "
                    "wrong set would decode an absent file, or silently fall back to another "
                    "camera's mp4."
                )
        return info, embodiment, has_pose

    def _episode_columns(
        self, table: Any, embodiment: Interna1Embodiment, has_pose: bool
    ) -> dict[str, dict[str, np.ndarray]]:
        """One episode's raw streams as ``{stream: {side: array}}``, both streams, filled sides."""
        out: dict[str, dict[str, np.ndarray]] = {}
        for stream in ("states", "actions"):
            per_side: dict[str, np.ndarray] = {}
            for side in SIDES:
                if side not in embodiment.filled_sides:
                    per_side[side] = np.zeros(
                        (table.num_rows, _SIDE_BLOCK_WIDTH), dtype=np.float32
                    )
                    continue
                pose = (
                    np.asarray(
                        table[pose_column(embodiment, stream, side)].to_pylist(),
                        dtype=np.float32,
                    )
                    if has_pose
                    else np.zeros((table.num_rows, POSE_WIDTH), dtype=np.float32)
                )
                joint = np.asarray(
                    table[joint_column(embodiment, stream, side)].to_pylist(),
                    dtype=np.float32,
                )
                grip = np.asarray(
                    table[gripper_column(embodiment, stream, side)].to_pylist(),
                    dtype=np.float32,
                ).reshape(-1)
                padded = np.zeros((joint.shape[0], REL_JOINT_DIM), dtype=np.float32)
                padded[:, : joint.shape[1]] = joint
                per_side[side] = np.concatenate([pose, padded, grip[:, None]], axis=1)
            out[stream] = per_side
        return out

    def _iter_index_tables(self):
        """Yield projected episode tables in part and episode order."""
        from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

        import pyarrow.parquet as pq

        requests: list[tuple[int, dict[str, Any], dict[int, int], Path, tuple[str, ...]]] = []
        for part_idx, part in enumerate(self._parts):
            info = self._part_info[part_idx]
            embodiment = self._part_embodiment[part_idx]
            remap = self._remap_tasks(part)
            corrupt_here = corrupt_episode_indices(part, embodiment)
            columns = (
                *required_columns(
                    embodiment, has_pose=self._part_has_pose[part_idx]
                ),
                "timestamp",
                "task_index",
            )
            chunks_size = int(info.get("chunks_size", 1000))
            for episode in read_jsonl(part / "meta" / "episodes.jsonl"):
                local_index = int(episode["episode_index"])
                if local_index in corrupt_here:
                    continue
                path = part / str(info["data_path"]).format(
                    episode_chunk=local_index // chunks_size,
                    episode_index=local_index,
                )
                requests.append((part_idx, episode, remap, path, columns))

        def read_one(request):
            part_idx, episode, remap, path, columns = request
            table = (
                pq.read_table(path, columns=list(columns))
                if path.is_file()
                else None
            )
            return part_idx, episode, remap, table

        if _INDEX_READER_THREADS <= 1 or len(requests) <= 1:
            for req in requests:
                yield read_one(req)
            return
        from collections import deque  # noqa: PLC0415

        it = iter(requests)
        end = object()
        in_flight: deque = deque()
        with ThreadPoolExecutor(max_workers=_INDEX_READER_THREADS) as pool:
            for _ in range(_INDEX_MAX_IN_FLIGHT):
                req = next(it, end)
                if req is end:
                    break
                in_flight.append(pool.submit(read_one, req))
            try:
                while in_flight:
                    fut = in_flight.popleft()
                    result = fut.result()
                    nxt = next(it, end)
                    if nxt is not end:
                        in_flight.append(pool.submit(read_one, nxt))
                    yield result
            finally:
                for fut in in_flight:
                    fut.cancel()

    def _build_index(
        self,
        parts: list[str] | None,
        min_episode_length: int,
        allow_mixed_view_counts: bool,
        allow_mixed_pose: bool = False,
        embodiments: list[str] | None = None,
    ) -> None:
        """Read every episode parquet into flat, episode-contiguous per-side arrays."""
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            aspect_of_cameras,
        )

        self._parts = select_embodiments(discover_parts(self._root, parts), embodiments)
        rows_by_side: dict[str, list[np.ndarray]] = {
            f"{stream}_{side}": [] for stream in ("states", "actions") for side in SIDES
        }
        ts_parts: list[np.ndarray] = []
        task_parts: list[np.ndarray] = []
        ep_part: list[int] = []
        ep_local: list[int] = []
        ep_count: list[int] = []
        self._part_info = []
        self._part_embodiment = []
        self._part_has_pose: list[bool] = []
        self._part_aux_aspect: list[float] = []
        self._part_cam_aspect: list[dict[str, float]] = []
        strides: set[int] = set()
        for part in self._parts:
            info, embodiment, has_pose = self._load_part(part)
            self._part_info.append(info)
            self._part_embodiment.append(embodiment)
            self._part_has_pose.append(has_pose)
            self._part_aux_aspect.append(
                aspect_of_cameras(info, embodiment.video_keys[1:], where=str(part))
                if len(embodiment.video_keys) > 1
                else 1.0
            )
            self._part_cam_aspect.append(
                {
                    key: aspect_of_cameras(info, [key], where=str(part))
                    for key in embodiment.video_keys
                }
            )
            if not self._info:
                self._info = info
            strides.add(self._resolve_frame_stride(float(info.get("fps", 0.0))))
        self._frame_stride = strides.pop()
        if strides:
            raise ValueError(
                f"the parts under {self._root} declare different source rates, so one frame "
                "stride cannot serve them all. Split the root, or select `parts` of one rate."
            )
        self._source_dt = self._dt / self._frame_stride
        self._check_view_counts(allow_mixed_view_counts)
        self._check_pose_availability(allow_mixed_pose)

        for part_idx, episode, remap, table in self._iter_index_tables():
            embodiment = self._part_embodiment[part_idx]
            has_pose = self._part_has_pose[part_idx]
            local_index = int(episode["episode_index"])
            if table is None:
                continue
            if table.num_rows < max(min_episode_length, self._chunk_length + 1):
                continue
            columns = self._episode_columns(table, embodiment, has_pose)
            for stream in ("states", "actions"):
                for side in SIDES:
                    block = columns[stream].get(side)
                    rows_by_side[f"{stream}_{side}"].append(
                        np.zeros((table.num_rows, 0), dtype=np.float32)
                        if block is None
                        else block
                    )
            ts_parts.append(
                np.asarray(
                    np.asarray(table["timestamp"].to_pylist()).reshape(-1),
                    dtype=np.float64,
                )
            )
            task_parts.append(
                np.asarray(
                    [remap[int(v)] for v in table["task_index"].to_pylist()],
                    dtype=np.int64,
                )
            )
            slot = len(ep_part)
            ep_part.append(part_idx)
            ep_local.append(local_index)
            ep_count.append(int(table.num_rows))
            self._episodes[slot] = {
                "part_index": part_idx,
                "episode_index": local_index,
                "length": int(table.num_rows),
                "tasks": list(episode.get("tasks") or []),
            }
        if not ep_part:
            raise FileNotFoundError(
                f"no episode parquet of at least {self._chunk_length + 1} rows found under "
                f"{self._root} across {len(self._parts)} part(s)."
            )

        self._row_blocks = {
            k: np.concatenate(v, axis=0) for k, v in rows_by_side.items()
        }
        self._row_timestamp = np.concatenate(ts_parts)
        self._row_task = np.concatenate(task_parts)
        counts = np.asarray(ep_count, dtype=np.int64)
        self._ep_part = np.asarray(ep_part, dtype=np.int64)
        self._ep_index = np.asarray(ep_local, dtype=np.int64)
        self._ep_counts = counts
        self._ep_starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        span = self._chunk_length * self._frame_stride
        self._valid_cum = np.cumsum(np.maximum(0, counts - span)).astype(np.int64)
        logger.info(
            "Loaded interna1 aligned root=%s parts=%d embodiments=%s episodes=%d frames=%d "
            "fps=%s frame_stride=%d view_hw=%s windows=%d",
            self._root,
            len(self._parts),
            sorted({e.key for e in self._part_embodiment}),
            len(counts),
            int(counts.sum()),
            self._fps,
            self._frame_stride,
            self._view_hw,
            len(self),
        )

    def _remap_tasks(self, part: Path) -> dict[int, int]:
        """Part-local task ids collide across parts; remap onto one global id space."""
        local = {
            int(row["task_index"]): str(row["task"])
            for row in read_jsonl(part / "meta" / "tasks.jsonl")
        }
        remap: dict[int, int] = {}
        for local_id, text in sorted(local.items()):
            remap[local_id] = len(self._tasks)
            self._tasks[len(self._tasks)] = text
        return remap

    @property
    def _camera_sets(self) -> set[tuple[str, ...]]:
        return {e.video_keys for e in self._part_embodiment}

    def _check_view_counts(self, allow_mixed: bool) -> None:
        """Refuse a root whose embodiments composite to different heights, unless ``allow_mixed`` is set."""
        if allow_mixed:
            return
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            view_layout,
        )

        rendered: list[tuple[str, tuple[int, int]]] = []
        for i, embodiment in enumerate(self._part_embodiment):
            n_aux = len(embodiment.video_keys) - 1
            rendered.append(
                (
                    self._parts[i].name,
                    view_layout(
                        self._part_cam_aspect[i][embodiment.video_keys[0]],
                        self._part_aux_aspect[i] if n_aux else None,
                        n_aux,
                    ).composite_hw,
                )
            )
        distinct = sorted({hw for _, hw in rendered})
        if len(distinct) <= 1:
            return
        raise ValueError(
            f"this root renders {len(distinct)} different all-cameras composites: "
            f"{[f'{h}x{w}' for h, w in distinct]} (e.g. "
            f"{ {n: f'{h}x{w}' for n, (h, w) in sorted(rendered)[:4]} }). A batch drawing every "
            "camera from two of them cannot be stacked by a consumer that needs one shape. Select "
            "`parts` of one embodiment AND one head aspect, or pass allow_mixed_view_counts=True "
            "if your sampler or view_policy already keeps a batch homogeneous."
        )

    def _check_pose_availability(self, allow_mixed: bool) -> None:
        """Refuse a root that mixes a posed release with a pose-free one, unless ``allow_mixed`` is set."""
        distinct = set(self._part_has_pose)
        if len(distinct) <= 1:
            return
        posed = [
            p.name for p, on in zip(self._parts, self._part_has_pose, strict=True) if on
        ]
        if allow_mixed:
            logger.warning(
                "this root mixes %d posed part(s) with %d pose-free one(s), so [0:34] is live on "
                "some samples and blank on others. allow_mixed_pose=True was passed, so it is "
                "permitted -- record the fraction beside any statistic fitted over those channels.",
                len(posed),
                len(self._parts) - len(posed),
            )
            return
        raise ValueError(
            f"this root mixes {len(posed)} part(s) that carry *_tcp_to_robot_pose with "
            f"{len(self._parts) - len(posed)} that do not, so channels [0:34] are live on some "
            f"samples and blank-and-masked on others. Posed parts: {sorted(posed)[:5]}"
            f"{'...' if len(posed) > 5 else ''}. Both halves are individually correct and nothing "
            "downstream can see the difference, which is why it is refused here. Select `parts` "
            "from one release, or pass allow_mixed_pose=True deliberately."
        )

    def __len__(self) -> int:
        total = int(self._valid_cum[-1]) if self._valid_cum.size else 0
        return max(0, (total + self._sample_stride - 1) // self._sample_stride)

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """Per-episode ``(start, length)`` blocks over the flat index."""
        blocks: list[tuple[int, int]] = []
        previous = 0
        for cumulative in np.asarray(self._valid_cum).tolist():
            cumulative = int(cumulative)
            if cumulative > previous:
                blocks.append((previous, cumulative - previous))
            previous = cumulative
        return blocks

    @property
    def action_dim(self) -> int:
        return INTERNA1_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return interna1_action_spec()

    @classmethod
    def _stats_path(cls) -> Path:
        return interna1_stats_path()

    def _resolve_index(self, idx: int) -> tuple[int, int]:
        """Flat sample index -> ``(episode slot, offset of the window within the episode)``."""
        flat = int(idx) * self._sample_stride
        total = int(self._valid_cum[-1]) if self._valid_cum.size else 0
        if flat < 0:
            flat += total
        if not 0 <= flat < total:
            raise IndexError(f"sample index {idx} out of range for {len(self)} samples")
        slot = int(np.searchsorted(self._valid_cum, flat, side="right"))
        previous = int(self._valid_cum[slot - 1]) if slot else 0
        return slot, flat - previous

    def _streams_at(
        self,
        stream: str,
        embodiment: Interna1Embodiment,
        rows: Any,
        *,
        has_pose: bool = True,
    ) -> Interna1Streams:
        """Rebuild an :class:`Interna1Streams` for ``rows`` out of the flat per-side arrays."""
        pose: dict[str, np.ndarray | None] = {"left": None, "right": None}
        joint: dict[str, np.ndarray | None] = {"left": None, "right": None}
        grip: dict[str, np.ndarray | None] = {"left": None, "right": None}
        for side in embodiment.filled_sides:
            block = self._row_blocks[f"{stream}_{side}"][rows]
            if has_pose:
                pose[side] = block[:, :POSE_WIDTH]
            joint[side] = block[:, POSE_WIDTH : POSE_WIDTH + embodiment.n_joints]
            grip[side] = block[:, POSE_WIDTH + REL_JOINT_DIM]
        return Interna1Streams(pose=pose, joint=joint, grip=grip)

    def _build_action(
        self, slot: int, offset: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``([chunk_length + 1, 66], [chunk_length + 1, 66])`` -- the action and its valid mask."""
        part_idx = int(self._ep_part[slot])
        embodiment = self._part_embodiment[part_idx]
        has_pose = self._part_has_pose[part_idx]
        self._idle_embodiment = embodiment
        self._idle_has_pose = has_pose
        ep_start = int(self._ep_starts[slot])
        state_row, action_rows = case_b_rows(
            offset,
            chunk_length=self._chunk_length,
            stride=self._frame_stride,
            episode_rows=int(self._ep_counts[slot]),
        )
        n_rows = int(action_rows.shape[0])
        window = case_b_window(
            self._streams_at(
                "states",
                embodiment,
                np.asarray([ep_start + state_row], dtype=np.int64),
                has_pose=has_pose,
            ),
            self._streams_at(
                "actions", embodiment, ep_start + action_rows, has_pose=has_pose
            ),
            state_row=0,
            action_rows=np.arange(n_rows, dtype=np.int64),
            embodiment=embodiment,
        )
        anchor = episode_anchor(
            self._streams_at(
                "states",
                embodiment,
                slice(ep_start, ep_start + 1),
                has_pose=has_pose,
            ),
            embodiment,
        )
        values, valid = interna1_aligned_action(
            window,
            anchor=anchor,
            embodiment=embodiment,
            grip_intent=self.window_grip_intent(slot, offset),
        )
        return torch.from_numpy(values), torch.from_numpy(valid)

    def action_window(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``([chunk_length + 1, 66], [chunk_length + 1, 66])`` of sample ``idx``, no video decoded."""
        return self._build_action(*self._resolve_index(int(idx)))

    def _episode_grip_intent(self, slot: int) -> dict[str, tuple[np.ndarray, bool]]:
        """The episode's ``{side: (intent, init)}``, cached per worker."""
        embodiment = self._part_embodiment[int(self._ep_part[slot])]

        def build() -> dict[str, tuple[np.ndarray, bool]]:
            lo = int(self._ep_starts[slot])
            hi = lo + int(self._ep_counts[slot])
            col = POSE_WIDTH + REL_JOINT_DIM
            sides = embodiment.filled_sides
            return interna1_episode_grip_intent(
                {s: self._row_blocks[f"actions_{s}"][lo:hi, col] for s in sides},
                {s: float(self._row_blocks[f"states_{s}"][lo, col]) for s in sides},
                embodiment,
            )

        cache = getattr(self, "_grip_cache", None)
        if cache is None:
            cache = self._grip_cache = EpisodeIntentCache()
        return cache.get(int(slot), build)

    def window_grip_intent(self, slot: int, offset: int) -> dict[str, np.ndarray]:
        """``{side: [chunk_length + 1]}``: row 0 at ``offset - 1``, row k at ``offset + k*stride - 1`` (the frames :func:`case_b_rows` reads)."""
        frames = [int(offset) - 1] + [
            int(offset) + k * self._frame_stride - 1
            for k in range(1, self._chunk_length + 1)
        ]
        return {
            side: intent_at(c, frames, init=init)
            for side, (c, init) in self._episode_grip_intent(slot).items()
        }

    def _compute_idle_frames(self, action: torch.Tensor) -> int:
        """Idle frames with every blank channel dropped first; see :func:`interna1_idle_frames`."""
        if self._idle_embodiment is None or self._idle_has_pose is None:
            raise RuntimeError(
                "idle detection needs to know which arm is blank and whether this sample's part "
                "carried a pose, and no part has been selected. `_build_action` sets both; call "
                "that first, or use `__getitem__`."
            )
        return interna1_idle_frames(
            action.detach().cpu().numpy(),
            self._idle_embodiment,
            fps=self._fps,
            has_pose=self._idle_has_pose,
        )

    def _video_path_lerobot_v21(self, slot: int, video_key: str) -> Path:
        """``videos/chunk-{c:03d}/{video_key}/episode_{e:06d}.mp4`` under the episode's own part."""
        part_idx = int(self._ep_part[slot])
        info = self._part_info[part_idx]
        local_index = int(self._ep_index[slot])
        chunks_size = int(info.get("chunks_size", 1000))
        rel = str(info["video_path"]).format(
            video_key=video_key,
            episode_chunk=local_index // chunks_size,
            chunk_index=local_index // chunks_size,
            episode_index=local_index,
            file_index=local_index // chunks_size,
        )
        return self._parts[part_idx] / rel

    def _decode_views(self, slot: int, offset: int) -> dict[str, torch.Tensor]:
        """One ``[T+1, C, H, W]`` float tensor in [0,1] per camera, resized to ``view_hw``."""
        from lerobot.datasets.video_utils import decode_video_frames

        embodiment = self._part_embodiment[int(self._ep_part[slot])]
        ep_start = int(self._ep_starts[slot])
        rows = [
            ep_start + offset + i * self._frame_stride
            for i in range(self._chunk_length + 1)
        ]
        timestamps = [float(self._row_timestamp[r]) for r in rows]
        return {
            key: decode_video_frames(
                self._video_path_lerobot_v21(slot, key), timestamps, self._tolerance_s
            )
            for key in embodiment.video_keys
        }

    def _panel_hw(self, aspect: float) -> tuple[int, int]:
        """The full-size panel for a camera of this aspect, from the pinned table."""
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            label_for,
            PANEL_HW,
        )

        return PANEL_HW[label_for(float(aspect))]

    def _resize_to(self, frames: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        height, width = hw
        if tuple(frames.shape[-2:]) == (height, width):
            return frames
        return F.interpolate(
            frames, size=(height, width), mode="bilinear", align_corners=False
        )

    @staticmethod
    def _blank_like(frames: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        """A ``[T, C, h, w]`` stand-in for a camera the ENCODER was told not to look at."""
        return frames.new_zeros((1, frames.shape[1], int(hw[0]), int(hw[1]))).expand(
            frames.shape[0], -1, -1, -1
        )

    def _draw_views(
        self, embodiment: Interna1Embodiment, slot: int, offset: int
    ) -> tuple[bool, ...]:
        from cosmos_framework.data.generator.action.view_composite import (
            choose_view_subset,
        )

        return choose_view_subset(
            self._view_policy,
            len(embodiment.video_keys),
            episode_idx=int(self._ep_index[slot]),
            start=int(offset),
            epoch=int(getattr(self, "_dp_epoch_hint", 0)),
            p_single=self._p_single_view,
        )

    def _unobserved_arm(
        self, embodiment: Interna1Embodiment, kept_keys: Sequence[str]
    ) -> str | None:
        """The arm THIS DRAW cannot see, or None."""
        if not self._mask_unobserved_arm or not embodiment.bimanual:
            return None
        if len(kept_keys) != 1:
            return None
        return _WRIST_HIDES_ARM.get(kept_keys[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from cosmos_framework.data.generator.action.latent_action_slots import truncate_to_clip
        from cosmos_framework.data.generator.action.view_composite import (
            composite_views,
        )

        slot, offset = self._resolve_index(int(idx))
        embodiment = self._part_embodiment[int(self._ep_part[slot])]
        action, action_valid = self._build_action(slot, offset)
        views = self._decode_views(slot, offset)

        episode_idx = int(self._ep_index[slot])
        _t_clip, views, action = truncate_to_clip(
            self._latent_action,
            views,
            action,
            episode_idx,
            offset,
            int(getattr(self, "_dp_epoch_hint", 0)),
        )
        action_valid = action_valid[: action.shape[0]]

        keep = self._draw_views(embodiment, slot, offset)
        kept_keys = [k for k, on in zip(embodiment.video_keys, keep) if on]
        blanked = self._unobserved_arm(embodiment, kept_keys)
        if blanked is not None:
            action_valid = torch.from_numpy(
                blank_unobserved_arm(
                    action_valid.numpy(), blanked, native=_NATIVE_ARM[blanked]
                )
            )
        part_idx = int(self._ep_part[slot])
        panel_key = kept_keys[0]
        panel_hw = self._panel_hw(self._part_cam_aspect[part_idx][panel_key])
        video = composite_views(
            self._resize_to(views[panel_key], panel_hw),
            [views[k] for k in kept_keys[1:]],
            aux_aspect=self._part_aux_aspect[part_idx],
        )

        extras: dict[str, Any] = {
            "additional_view_description": layout_sentence_for(kept_keys),
            "action_valid": action_valid,
        }
        extras.update(
            self._encoder_extras(
                embodiment,
                views,
                keep,
                episode_idx,
                offset,
                part_idx=part_idx,
                kept_keys=kept_keys,
            )
        )
        result = self._build_result(
            mode=self._choose_mode(),
            video=video,
            action=action,
            ai_caption=self._caption(slot, offset),
            **extras,
        )
        result["viewpoint"] = (
            "concat_view" if len(kept_keys) > 1 else _SINGLE_VIEWPOINT[kept_keys[0]]
        )
        return result

    def _caption(self, slot: int, offset: int) -> str:
        """The episode's own instruction, falling back to ``tasks.jsonl``."""
        tasks = self._episodes[slot].get("tasks")
        if tasks:
            return str(random.choice(list(tasks)))
        row = int(self._ep_starts[slot]) + offset
        return self._tasks.get(int(self._row_task[row]), "")

    def _encoder_extras(
        self,
        embodiment: Interna1Embodiment,
        views: dict[str, torch.Tensor],
        keep: Sequence[bool],
        episode_idx: int,
        offset: int,
        *,
        part_idx: int,
        kept_keys: Sequence[str],
    ) -> dict[str, Any]:
        """The seven ``encoder_*`` keys, or none at all."""
        if self._latent_action is None:
            return {}
        from cosmos_framework.data.generator.action.latent_action_slots import (
            build_encoder_slots,
            choose_present_slots,
        )
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            render_sizes,
        )

        epoch = int(getattr(self, "_dp_epoch_hint", 0))
        panel_key = kept_keys[0]
        panel_hw = self._panel_hw(self._part_cam_aspect[part_idx][panel_key])
        n_aux = len(kept_keys) - 1
        _panel, _tile = render_sizes(
            self._part_cam_aspect[part_idx][panel_key],
            self._part_aux_aspect[part_idx] if n_aux else None,
            n_aux,
        )
        tile_hw = _tile if _tile is not None else _panel
        withheld: set[str] = (
            {k for k, on in zip(embodiment.video_keys, keep) if not on}
            if self._match_encoder_views
            else set()
        )
        encoder_views = views
        uniform = {
            k: (
                self._blank_like(v, panel_hw if k == panel_key else tile_hw)
                if k in withheld
                else self._resize_to(v, panel_hw if k == panel_key else tile_hw)
            )
            for k, v in encoder_views.items()
        }
        out: dict[str, Any] = {
            "latent_action_present": torch.tensor(
                choose_present_slots(self._latent_action, episode_idx, offset, epoch),
                dtype=torch.bool,
            ),
        }
        aux_keys = tuple(embodiment.video_keys[1:])
        encoder_cfg = self._latent_action
        if int(encoder_cfg.get("num_aux_views", 0) or 0):
            encoder_cfg = {**encoder_cfg, "num_aux_views": 2 * len(aux_keys)}
        out.update(
            build_encoder_slots(
                encoder_cfg,
                uniform,
                core_key=CORE_KEY,
                aux_keys=aux_keys,
                camera_labels=[VIEW_PHRASE[k] for k in embodiment.video_keys],
                episode_idx=episode_idx,
                start=offset,
                epoch=epoch,
                dataset_name=MEMBER_NAME,
                keep_view_override=list(keep) if self._match_encoder_views else None,
                slots_are_decoder_tiles=self.SLOTS_ARE_DECODER_TILES,
            )
        )
        return out


__all__ = [
    "ALIGNED_DOMAIN_NAME",
    "ALIGNED_STATS_NAME",
    "ALL_VIDEO_KEYS",
    "CAM_HAND",
    "CAM_HAND_LEFT",
    "CAM_HAND_RIGHT",
    "CAM_HEAD",
    "CORE_KEY",
    "DEFAULT_FPS",
    "DEFAULT_VIEW_HW",
    "EMBODIMENTS",
    "INTERNA1_ACTION_DIM",
    "Interna1AlignedDataset",
    "Interna1Embodiment",
    "Interna1SchemaError",
    "Interna1Streams",
    "MEMBER_NAME",
    "NATIVE_CLOSURE_DIM",
    "NATIVE_DIM",
    "SOURCE_CORE_HW",
    "VIEW_PHRASE",
    "discover_parts",
    "layout_sentence_for",
    "path_tokens",
    "read_jsonl",
    "NATIVE_LEFT_ARM",
    "NATIVE_LEFT_GRIPPER",
    "NATIVE_RIGHT_ARM",
    "NATIVE_RIGHT_GRIPPER",
    "POSE_BLANK_STEMS",
    "POSE_WIDTH",
    "QUAT_ORDER",
    "SINGLE_ARM_SLOT",
    "abs_arm_block",
    "case_b_rows",
    "case_b_window",
    "embodiment_from_path",
    "episode_anchor",
    "explain_missing_columns",
    "GRIPPER_CORRUPT_ABOVE",
    "corrupt_episode_indices",
    "detect_gripper_open",
    "gripper_episode_max",
    "grip_closure",
    "gripper_column",
    "missing_columns",
    "pose_columns",
    "release_has_pose",
    "required_columns",
    "interna1_action_spec",
    "interna1_aligned_action",
    "interna1_aligned_components",
    "interna1_idle_frames",
    "interna1_native_components",
    "interna1_stats_path",
    "joint_column",
    "pose_column",
    "resolve_embodiment",
    "with_detected_gripper_open",
    "streams_from_columns",
    "verify_embodiment",
]
