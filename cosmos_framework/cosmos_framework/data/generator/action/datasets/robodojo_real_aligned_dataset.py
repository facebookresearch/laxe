# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboDojo REAL (``RoboDojo_real``) in the aligned action layout."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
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
    blank_pose_channels,
    blank_unobserved_arm,
    NATIVE_SLICE,
    REL_SLICE,
    relative_block,
    RelativeAnchor,
    shared_spec_blocks,
    SHARED_ACTION_DIM,
    action_valid,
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
from cosmos_framework.data.generator.action.datasets.robodojo_real_quarantine import (
    partition_episode_paths,
    quarantine_cache_identity,
    QUARANTINE_REVISION,
)
from cosmos_framework.data.generator.action.domain_utils import (
    EMBODIMENT_TO_RAW_ACTION_DIM,
    get_domain_id,
)
from cosmos_framework.data.generator.action.tool_frames import (
    ARX_X5A,
    GripCentre,
    HouseRotation,
    PIPER,
    PIPER_X,
    ROT_ARX_LINK6,
    ROT_PIPER_AGILEX_LINK6,
    ROT_PIPER_X_FRAME6,
    to_grip_centre_quat,
    to_house_quat,
)
from torch.utils.data import Dataset


logger: logging.Logger = logging.getLogger(__name__)


EPISODE_HDF5_TEMPLATE: str = "{task}/{robot}/data/episode_{index:07d}.hdf5"
EPISODE_VIDEO_TEMPLATE: str = (
    "{task}/{robot}/preview_video/episode_{index:07d}_{cam}.mp4"
)

ROBOTS: tuple[str, ...] = ("arx_x5", "piper", "piper_x")

_ROBOT_FPS: dict[str, float] = {"arx_x5": 30.0, "piper": 30.0, "piper_x": 25.0}

GRIP_OPEN_LEVEL: dict[str, float] = {"arx_x5": 0.8966, "piper": 0.919, "piper_x": 0.913}
GRIP_INTENT_RULE: Rise = Rise(delta=0.10, window=5)
GRIP_INIT_CLOSURE: float = 0.5


SIDES: tuple[str, str] = ("left", "right")

H5_ACTION_GROUP: str = "action"
H5_STATE_GROUP: str = "state"
H5_ARM_JOINT_KEY: str = "{side}_arm_joint_states"
H5_EE_JOINT_KEY: str = "{side}_ee_joint_states"
H5_EE_POSES_KEY: str = "{side}_ee_poses"
H5_INSTRUCTION_KEY: str = "instruction"
H5_VISION_COLORS_KEY: str = "vision/{cam}/colors"
H5_VISION_SHAPE_KEY: str = "vision/{cam}/shape"

CAM_HEAD: str = "cam_head"
CAM_LEFT_WRIST: str = "cam_left_wrist"
CAM_RIGHT_WRIST: str = "cam_right_wrist"

CORE_KEY: str = CAM_HEAD
AUX_KEYS: tuple[str, ...] = (CAM_LEFT_WRIST, CAM_RIGHT_WRIST)
ALL_VIDEO_KEYS: tuple[str, ...] = (CORE_KEY, *AUX_KEYS)

VIEW_PHRASE: dict[str, str] = {
    CAM_HEAD: "a fixed camera above and behind the arms, showing both of them and the whole workspace",
    CAM_LEFT_WRIST: "a camera mounted on the left arm's wrist, looking out along its gripper",
    CAM_RIGHT_WRIST: "a camera mounted on the right arm's wrist, looking out along its gripper",
}

_SINGLE_VIEWPOINT: dict[str, str] = {
    CAM_HEAD: "third_person_view",
    CAM_LEFT_WRIST: "wrist_view",
    CAM_RIGHT_WRIST: "wrist_view",
}

_WRIST_HIDES_ARM: dict[str, str] = {
    CAM_LEFT_WRIST: "right",
    CAM_RIGHT_WRIST: "left",
}

DEFAULT_VIEW_HW: tuple[int, int] = (288, 384)


_ALIGNED_MEMBER: str = "robodojo_real"
DOMAIN_NAME: str = "robodojo_real_aligned"
ROBODOJO_REAL_STATS_NAME: str = "robodojo_real"


ARM_JOINT_DIM: int = 6
GRIPPER_DIM: int = 1
EE_POS_DIM: int = 3
EE_QUAT_DIM: int = 4

_NATIVE_ARM_JOINT = slice(0, ARM_JOINT_DIM)
_NATIVE_GRIP = _NATIVE_ARM_JOINT.stop
_NATIVE_POS = slice(_NATIVE_GRIP + GRIPPER_DIM, _NATIVE_GRIP + GRIPPER_DIM + EE_POS_DIM)
_NATIVE_QUAT = slice(_NATIVE_POS.stop, _NATIVE_POS.stop + EE_QUAT_DIM)

NATIVE_ARM_DIM: int = _NATIVE_QUAT.stop
NATIVE_DIM: int = 2 * NATIVE_ARM_DIM
LEFT_NATIVE = slice(0, NATIVE_ARM_DIM)
RIGHT_NATIVE = slice(NATIVE_ARM_DIM, NATIVE_DIM)

if (
    _NATIVE_ARM_JOINT.start != 0
    or _NATIVE_GRIP != _NATIVE_ARM_JOINT.stop
    or _NATIVE_POS.start != _NATIVE_GRIP + GRIPPER_DIM
    or _NATIVE_QUAT.start != _NATIVE_POS.stop
    or ARM_JOINT_DIM + GRIPPER_DIM + EE_POS_DIM + EE_QUAT_DIM != NATIVE_ARM_DIM
):
    raise AssertionError(
        f"joint{_NATIVE_ARM_JOINT}, grip[{_NATIVE_GRIP}], pos{_NATIVE_POS} and quat{_NATIVE_QUAT} "
        f"must tile the {NATIVE_ARM_DIM}-wide arm slice in that order; the native sub-block "
        "declaration assumes it"
    )

ROBODOJO_REAL_ACTION_DIM: int = SHARED_ACTION_DIM + NATIVE_DIM

_NATIVE_ARM: dict[str, slice] = {
    "left": slice(SHARED_ACTION_DIM + LEFT_NATIVE.start, SHARED_ACTION_DIM + LEFT_NATIVE.stop),
    "right": slice(
        SHARED_ACTION_DIM + RIGHT_NATIVE.start, SHARED_ACTION_DIM + RIGHT_NATIVE.stop
    ),
}

_NEXT_STATE_TOL: float = 0.0

_NEXT_STATE_CMP_COLS: tuple[int, ...] = tuple(
    base + c
    for base in (LEFT_NATIVE.start, RIGHT_NATIVE.start)
    for c in range(_NATIVE_QUAT.start)
)


AUX_ASPECT: float = 4 / 3


def robodojo_real_native_components() -> list[Any]:
    """The 28 native channels as EIGHT sub-blocks -- four kinds per arm, arm prefix FIRST."""
    return [
        Joint(n=ARM_JOINT_DIM, label="arm_joint", prefix="left_native"),
        Gripper(prefix="left_native"),
        Joint(n=EE_POS_DIM, label="armbase_pos", prefix="left_native"),
        Joint(n=EE_QUAT_DIM, label="armbase_quat", prefix="left_native"),
        Joint(n=ARM_JOINT_DIM, label="arm_joint", prefix="right_native"),
        Gripper(prefix="right_native"),
        Joint(n=EE_POS_DIM, label="armbase_pos", prefix="right_native"),
        Joint(n=EE_QUAT_DIM, label="armbase_quat", prefix="right_native"),
    ]


def robodojo_real_aligned_components() -> list[Any]:
    """The 76 channels as ``ActionSpec`` components: the shared 48, then the native 28."""
    return [*shared_spec_blocks(), *robodojo_real_native_components()]


def robodojo_real_action_spec() -> ActionSpec:
    """The 76-channel :class:`ActionSpec`, rebuilt on every call."""
    return build_action_spec(*robodojo_real_aligned_components())


def robodojo_real_stats_path() -> Path:
    """``normalizer_stats/robodojo_real_aligned_stats.json``."""
    from cosmos_framework.data.generator.action.datasets.aligned_action import (
        aligned_stats_path,
    )

    return aligned_stats_path(ROBODOJO_REAL_STATS_NAME)


def check_robodojo_real_aligned_registration() -> int:
    """Return the domain id, refusing to construct against a half-applied registration."""
    domain_id = get_domain_id(DOMAIN_NAME)
    for table_name, table in (
        ("domain_utils.EMBODIMENT_TO_RAW_ACTION_DIM", EMBODIMENT_TO_RAW_ACTION_DIM),
        ("aligned_action.ALIGNED_WIDTH", ALIGNED_WIDTH),
    ):
        if DOMAIN_NAME not in table:
            raise RuntimeError(
                f"{DOMAIN_NAME!r} is missing from {table_name}. Add "
                f'"{DOMAIN_NAME}": {ROBODOJO_REAL_ACTION_DIM},'
            )
        if table[DOMAIN_NAME] != ROBODOJO_REAL_ACTION_DIM:
            raise RuntimeError(
                f"{table_name}[{DOMAIN_NAME!r}] is {table[DOMAIN_NAME]} but this member emits "
                f"{ROBODOJO_REAL_ACTION_DIM} channels. At inference the served action is "
                "unpadded to the table's width, so the disagreement drops a trailing block."
            )
    return domain_id


def robodojo_real_native_rows(
    *,
    left_arm_joint: Any,
    left_ee_joint: Any,
    left_ee_poses: Any,
    right_arm_joint: Any,
    right_ee_joint: Any,
    right_ee_poses: Any,
) -> np.ndarray:
    """``[T, 28]`` float64 -- one hdf5 GROUP's six arrays, tiled LEFT arm first."""
    per_side: list[np.ndarray] = []
    for side, arm_joint, ee_joint, ee_poses in (
        ("left", left_arm_joint, left_ee_joint, left_ee_poses),
        ("right", right_arm_joint, right_ee_joint, right_ee_poses),
    ):
        joint = np.asarray(arm_joint, dtype=np.float64)
        grip = np.asarray(ee_joint, dtype=np.float64).reshape(len(joint), -1)
        pose = np.asarray(ee_poses, dtype=np.float64)
        expected = (
            (f"{side}_arm_joint_states", joint, ARM_JOINT_DIM),
            (f"{side}_ee_joint_states", grip, GRIPPER_DIM),
            (f"{side}_ee_poses", pose, EE_POS_DIM + EE_QUAT_DIM),
        )
        for name, array, width in expected:
            if array.ndim != 2 or array.shape != (len(joint), width):
                raise ValueError(
                    f"{name} must have shape ({len(joint)}, {width}); got {array.shape}"
                )
        per_side.append(np.concatenate([joint, grip, pose], axis=1))

    if per_side[0].shape[0] != per_side[1].shape[0]:
        raise ValueError(
            f"the two arms disagree on frame count: left {per_side[0].shape[0]}, "
            f"right {per_side[1].shape[0]}"
        )
    rows = np.concatenate(per_side, axis=1)
    if rows.shape[1] != NATIVE_DIM:
        raise RuntimeError(
            f"native rows came out {rows.shape[1]} wide, not {NATIVE_DIM}"
        )
    return rows


def robodojo_real_case_b_rows(
    state_rows: np.ndarray,
    action_rows: np.ndarray,
    row0: int,
    chunk_length: int,
) -> np.ndarray:
    """``[chunk_length + 1, 28]`` -- row 0 the measurement at ``row0``, rows 1.. the commands."""
    state = np.asarray(state_rows, dtype=np.float64)
    action = np.asarray(action_rows, dtype=np.float64)
    if state.shape != action.shape or state.ndim != 2 or state.shape[1] != NATIVE_DIM:
        raise ValueError(
            f"state_rows and action_rows must both be (T, {NATIVE_DIM}) and equal; got "
            f"{state.shape} and {action.shape}"
        )
    if chunk_length < 1:
        raise ValueError(f"chunk_length must be >= 1; got {chunk_length}")
    if row0 < 0 or row0 + chunk_length > state.shape[0] - 1:
        raise ValueError(
            f"window [{row0}, {row0 + chunk_length}] does not fit an episode of "
            f"{state.shape[0]} frames; the last command row is action[T-2] because action[T-1] "
            "has no state to be the next state of"
        )
    return np.concatenate(
        [state[row0 : row0 + 1], action[row0 : row0 + chunk_length]], axis=0
    )


def robodojo_real_next_state_gap(
    state_rows: np.ndarray, action_rows: np.ndarray
) -> float:
    """``max |action[t] - state[t+1]|`` over the 20 non-quaternion native columns."""
    state = np.asarray(state_rows, dtype=np.float64)
    action = np.asarray(action_rows, dtype=np.float64)
    if state.shape != action.shape or state.ndim != 2 or state.shape[1] != NATIVE_DIM:
        raise ValueError(
            f"state_rows and action_rows must both be (T, {NATIVE_DIM}) and equal; got "
            f"{state.shape} and {action.shape}"
        )
    if state.shape[0] < 2:
        return 0.0
    cols = list(_NEXT_STATE_CMP_COLS)
    return float(np.abs(action[:-1][:, cols] - state[1:][:, cols]).max(initial=0.0))


_H5_FREQUENCY_KEY: str = "additional_info/frequency"


def resolve_robodojo_real_fps(robot: str, declared: float | None) -> float:
    """The episode's fps: its own declared value if it has one, else the robot's table entry."""
    if robot not in _ROBOT_FPS:
        raise ValueError(f"unknown robot {robot!r}; expected one of {ROBOTS}")
    table = _ROBOT_FPS[robot]
    if declared is None:
        return table
    if float(declared) != table:
        raise ValueError(
            f"{robot}: the episode declares {float(declared)} fps at {_H5_FREQUENCY_KEY} but "
            f"_ROBOT_FPS says {table}. The table was measured by ffprobe on 12 head videos per "
            "robot (2% of the corpus); one disagreeing episode means the rate is per EPISODE, not "
            "per rig, and the table must go rather than this episode being coerced to it."
        )
    return table


@dataclass(frozen=True)
class RoboDojoRealEpisode:
    """One episode's action/state streams, already tiled into the 28-wide native layout."""

    robot: str
    task: str
    path: Path
    n_frames: int
    fps: float
    instruction: str
    state: np.ndarray
    action: np.ndarray


def _read_native_group_window(
    handle: Any, group: str, start: int = 0, count: int | None = None
) -> np.ndarray:
    """``[count, 28]`` -- one hdf5 group's six datasets, row-sliced and tiled LEFT arm first."""
    stop = None if count is None else start + int(count)
    arrays: dict[str, Any] = {}
    for side in SIDES:
        for arg, key in (
            ("arm_joint", H5_ARM_JOINT_KEY),
            ("ee_joint", H5_EE_JOINT_KEY),
            ("ee_poses", H5_EE_POSES_KEY),
        ):
            arrays[f"{side}_{arg}"] = handle[f"{group}/{key.format(side=side)}"][
                start:stop
            ]
    return robodojo_real_native_rows(**arrays)


def robodojo_real_grip_closure(g: Any, robot: str) -> np.ndarray:
    """The producer-unit gripper ``g`` (high = open) -> closure ``clip(1 - g / g_open[robot])``."""
    return np.clip(
        1.0 - np.asarray(g, dtype=np.float64) / GRIP_OPEN_LEVEL[robot], 0.0, 1.0
    )


def robodojo_real_episode_grip_intent(
    action_grip: np.ndarray, state0_grip: np.ndarray, robot: str
) -> tuple[np.ndarray, np.ndarray]:
    """``([T, 2] int8 intent, [2] init)`` for ONE episode, LEFT then RIGHT."""
    act = np.asarray(action_grip, dtype=np.float64).reshape(-1, len(SIDES))
    st0 = robodojo_real_grip_closure(np.asarray(state0_grip).reshape(-1), robot)
    init = st0 >= GRIP_INIT_CLOSURE
    out = np.stack(
        [
            episode_intent(
                robodojo_real_grip_closure(act[:, a], robot),
                GRIP_INTENT_RULE,
                init=bool(init[a]),
                x_prev=float(st0[a]),
            )
            for a in range(len(SIDES))
        ],
        axis=1,
    )
    return out, init


def _arm_streams(rows: np.ndarray, native: slice) -> dict[str, np.ndarray]:
    """One arm's four quantities, sliced out of the 28-wide native rows."""
    arm = rows[:, native]
    return {
        "joint": arm[:, _NATIVE_ARM_JOINT],
        "grip": arm[:, _NATIVE_GRIP : _NATIVE_GRIP + GRIPPER_DIM],
        "pos": arm[:, _NATIVE_POS],
        "quat": arm[:, _NATIVE_QUAT],
    }


RIG_GRIP_CENTRE: dict[str, GripCentre | None] = {
    "arx_x5": ARX_X5A,
    "piper": PIPER,
    "piper_x": PIPER_X,
}
RIG_HOUSE_ROTATION: dict[str, HouseRotation | None] = {
    "arx_x5": ROT_ARX_LINK6,
    "piper": ROT_PIPER_AGILEX_LINK6,
    "piper_x": ROT_PIPER_X_FRAME6,
}


def build_robodojo_real_aligned_action(
    rows28: np.ndarray,
    episode_first_state28: np.ndarray,
    *,
    robot: str,
    grip_intent: np.ndarray | None = None,
    last_gripper_cmd: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(action [n_rows, 76], action_valid [n_rows, 76])`` from native rows plus the anchor."""
    rows = np.asarray(rows28, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != NATIVE_DIM:
        raise ValueError(f"rows28 must be [n_rows, {NATIVE_DIM}]; got {rows.shape}")
    n_rows = int(rows.shape[0])
    anchor_rows = np.asarray(episode_first_state28, dtype=np.float64).reshape(1, -1)
    if anchor_rows.shape != (1, NATIVE_DIM):
        raise ValueError(
            f"episode_first_state28 must have shape ({NATIVE_DIM},); "
            f"got {anchor_rows.shape[1:]}"
        )

    if robot not in RIG_GRIP_CENTRE:
        raise ValueError(
            f"robot must be one of {tuple(RIG_GRIP_CENTRE)}; got {robot!r}"
        )
    grip = RIG_GRIP_CENTRE[robot]
    house = RIG_HOUSE_ROTATION[robot]
    left = _arm_streams(rows, LEFT_NATIVE)
    right = _arm_streams(rows, RIGHT_NATIVE)
    anchor_left = _arm_streams(anchor_rows, LEFT_NATIVE)
    anchor_right = _arm_streams(anchor_rows, RIGHT_NATIVE)
    for arm in (left, right, anchor_left, anchor_right):
        if grip is not None:
            arm["pos"] = to_grip_centre_quat(arm["pos"], arm["quat"], grip, "wxyz")
        if house is not None:
            arm["quat"] = to_house_quat(arm["quat"], house, "wxyz")

    rel = relative_block(
        n_rows,
        quat_order="wxyz",
        anchor=RelativeAnchor(
            left_pos=anchor_left["pos"][0],
            left_quat=anchor_left["quat"][0],
            right_pos=anchor_right["pos"][0],
            right_quat=anchor_right["quat"][0],
            left_joint=anchor_left["joint"][0],
            right_joint=anchor_right["joint"][0],
        ),
        left_pos=left["pos"],
        left_quat=left["quat"],
        right_pos=right["pos"],
        right_quat=right["quat"],
        left_joint=left["joint"],
        right_joint=right["joint"],
    )

    action = np.zeros((n_rows, ROBODOJO_REAL_ACTION_DIM), dtype=np.float32)
    action[:, REL_SLICE] = rel.values
    action[:, NATIVE_SLICE] = rows.astype(np.float32)

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=False,
        abs_right=False,
        native_valid=np.ones((n_rows, NATIVE_DIM), dtype=np.float32),
    )
    blank = (("pos",) if grip is None else ()) + (("rot",) if house is None else ())
    if blank:
        action, valid = blank_pose_channels(
            action, valid, sides=("left", "right"), parts=blank
        )
    if grip_intent is not None:
        chans = [ABS_LEFT_SLICE.stop - 1, ABS_RIGHT_SLICE.stop - 1]
        action[:, chans] = np.asarray(grip_intent, dtype=np.float32).reshape(n_rows, 2)
        if last_gripper_cmd is not None:
            last = np.asarray(last_gripper_cmd, dtype=np.float64).reshape(2)
            action[0, chans] = (last >= 0.5).astype(np.float32)
        valid[:, chans] = 1.0
    if valid.shape != action.shape:
        raise RuntimeError(
            f"action_valid {valid.shape} does not match action {action.shape}"
        )
    return action, valid


_EPISODE_GLOB: str = "*/*/data/episode_*.hdf5"


@dataclass(frozen=True)
class RoboDojoRealEpisodeRef:
    """One episode's index entry -- everything the sampler needs WITHOUT opening the poses."""

    task: str
    robot: str
    index: int
    path: Path
    n_frames: int
    fps: float
    instruction: str

    @property
    def draw_key(self) -> int:
        """A stable integer identity for ``choose_view_subset``'s per-episode seed."""
        digest = hashlib.blake2b(
            f"{self.task}/{self.robot}/{self.index}".encode(), digest_size=8
        ).digest()
        return int.from_bytes(digest, "big") & 0x7FFFFFFF


def discover_robodojo_real_episodes(
    root: str | Path,
    *,
    tasks: Sequence[str] | None = None,
    robots: Sequence[str] | None = None,
) -> list[Path]:
    """Every ``<task>/<robot>/data/episode_*.hdf5`` under ``root``, sorted."""
    base = Path(root)
    wanted_tasks = set(tasks) if tasks else None
    wanted_robots = set(robots) if robots else None
    found = [
        path
        for path in sorted(base.glob(_EPISODE_GLOB))
        if (wanted_tasks is None or path.parents[2].name in wanted_tasks)
        and (wanted_robots is None or path.parents[1].name in wanted_robots)
    ]
    if not found:
        raise FileNotFoundError(
            f"no episode matched {base}/{_EPISODE_GLOB}"
            + (f" for tasks={sorted(wanted_tasks)}" if wanted_tasks else "")
            + (f" for robots={sorted(wanted_robots)}" if wanted_robots else "")
            + ". The layout is <task>/<robot>/data/episode_%07d.hdf5 and there is no meta/ "
            "directory anywhere in this corpus, so a wrong root produces exactly this."
        )
    return found


def scan_robodojo_real_episode(path: str | Path) -> RoboDojoRealEpisodeRef:
    """Index one episode WITHOUT reading a pose or a pixel."""
    import h5py

    file_path = Path(path)
    robot = file_path.parents[1].name
    task = file_path.parents[2].name
    with h5py.File(file_path, "r") as handle:
        n_frames = int(
            handle[f"{H5_STATE_GROUP}/{H5_EE_POSES_KEY.format(side='left')}"].shape[0]
        )
        declared = (
            float(handle[_H5_FREQUENCY_KEY][()])
            if _H5_FREQUENCY_KEY in handle
            else None
        )
        raw_instruction = handle[H5_INSTRUCTION_KEY][()]
    return RoboDojoRealEpisodeRef(
        task=task,
        robot=robot,
        index=int(file_path.stem.rsplit("_", 1)[-1]),
        path=file_path,
        n_frames=n_frames,
        fps=resolve_robodojo_real_fps(robot, declared),
        instruction=(
            raw_instruction.decode("utf-8")
            if isinstance(raw_instruction, bytes)
            else str(raw_instruction)
        ),
    )


def _jpeg_row_payload(element: Any, cam: str, path: Path, offset: int) -> np.ndarray:
    """Remove only the padding of either supported JPEG row layout."""
    if element.ndim == 0:
        payload = np.frombuffer(bytearray(element), dtype=np.uint8)
    else:
        nonzero = np.nonzero(element)[0]
        payload = (
            np.ascontiguousarray(element[: int(nonzero[-1]) + 1])
            if nonzero.size
            else element[:0]
        )
    if payload.size == 0:
        raise RuntimeError(
            f"{path}: vision/{cam}/colors row {offset} is empty, so this frame was never "
            "written. It must not be silently rendered black."
        )
    return payload


def _decode_jpeg_payload(
    payload: np.ndarray, cam: str, path: Path, row: int
) -> torch.Tensor:
    """Decode one trimmed JPEG row; a payload libjpeg rejects is a bad sample, typed as such."""
    from torchvision.io import decode_jpeg  # noqa: PLC0415

    if payload.dtype != np.uint8 or payload.ndim != 1:
        raise TypeError(
            f"{path}: vision/{cam}/colors row {row} trims to a {payload.dtype} array of shape "
            f"{payload.shape}, not 1-D uint8 JPEG bytes -- an unknown colors layout"
        )
    try:
        return decode_jpeg(torch.from_numpy(payload))
    except RuntimeError as exc:
        raise RuntimeError(f"{path}: vision/{cam}/colors row {row}: {exc}") from exc


def _decode_jpeg_rows(colors: np.ndarray, cam: str, path: Path) -> torch.Tensor:
    """``[n, 3, 480, 640]`` uint8 from ``n`` rows of ``vision/<cam>/colors``."""
    frames: list[torch.Tensor] = []
    for offset, element in enumerate(np.asarray(colors)):
        payload = _jpeg_row_payload(element, cam, path, offset)
        frames.append(_decode_jpeg_payload(payload, cam, path, offset))
    return torch.stack(frames)


_DEFAULT_FPS: float = 30.0

VIDEO_SOURCES: tuple[str, ...] = ("hdf5", "mp4")


class RoboDojoRealAlignedDataset(ActionBaseDataset):
    """RoboDojo REAL windows: a 76-D aligned action plus one to three camera views."""

    _emit_action_valid: bool = True

    def __init__(
        self,
        root: str,
        *,
        fps: float = _DEFAULT_FPS,
        chunk_length: int = 16,
        mode: str = "wam",
        pose_convention: str = "backward_framewise",
        tolerance_s: float = 1e-3,
        action_normalization: str | None = None,
        sample_stride: int = 1,
        view_hw: tuple[int, int] = DEFAULT_VIEW_HW,
        view_policy: str = "single_or_all",
        p_single_view: float = 0.5,
        mask_unobserved_arm: bool = True,
        match_encoder_views: bool = True,
        latent_action: dict | None = None,
        video_source: str = "hdf5",
        tasks: Sequence[str] | None = None,
        robots: Sequence[str] | None = None,
        min_episode_length: int = 0,
        next_state_probe: int = 1,
        action_stats_path: str | None = None,
        quarantine_corrupt_episodes: bool = True,
    ) -> None:
        from cosmos_framework.data.generator.action.view_composite import VIEW_POLICIES

        Dataset.__init__(self)
        if pose_convention != "backward_framewise":
            raise NotImplementedError(
                f"{type(self).__name__} only supports backward_framewise pose deltas."
            )
        if view_policy not in VIEW_POLICIES:
            raise ValueError(
                f"view_policy must be one of {VIEW_POLICIES}, got {view_policy!r}"
            )
        if video_source not in VIDEO_SOURCES:
            raise ValueError(
                f"video_source must be one of {VIDEO_SOURCES}, got {video_source!r}"
            )
        if view_policy == "single_core_or_all" and ALL_VIDEO_KEYS[0] != CORE_KEY:
            raise AssertionError(
                f"view_policy='single_core_or_all' pins camera index 0, but ALL_VIDEO_KEYS[0] is "
                f"{ALL_VIDEO_KEYS[0]!r}, not CORE_KEY {CORE_KEY!r}."
            )
        self._view_hw: tuple[int, int] = (int(view_hw[0]), int(view_hw[1]))
        self._view_policy = view_policy
        self._p_single_view = float(p_single_view)
        self._mask_unobserved_arm = bool(mask_unobserved_arm)
        self._match_encoder_views = bool(match_encoder_views)
        self._latent_action = latent_action
        self._video_source = video_source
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
            Path(action_stats_path) if action_stats_path else robodojo_real_stats_path()
        )
        if action_normalization is not None and not self._stats_file.is_file():
            raise FileNotFoundError(
                f"{self._stats_file} not found. Fit it with "
                "`python -m cosmos_framework.data.generator.action.stats_fit`, or pass action_normalization=None "
                "to train on raw channels deliberately."
            )
        self._check_latent_action_cfg()
        self._quarantine_enabled: bool = bool(quarantine_corrupt_episodes)
        self._quarantine_cache_identity: str = quarantine_cache_identity(
            self._root, enabled=self._quarantine_enabled
        )
        self._quarantined_episodes: tuple[str, ...] = ()
        self._build_index(tasks, robots, min_episode_length)
        self._enforce_episode_quarantine()
        self._probe_next_state_identity(next_state_probe)

    def _check_latent_action_cfg(self) -> None:
        """What the recipe's ``latent_action`` dict must say, checked at CONSTRUCTION."""
        if self._latent_action is None:
            return
        n_aux = int(self._latent_action.get("num_aux_views", 0) or 0)
        if bool(n_aux) != (len(AUX_KEYS) > 0):
            raise ValueError(
                f"latent_action.num_aux_views={n_aux} declares "
                f"{'auxiliary cameras' if n_aux else 'CORE ONLY'} but {DOMAIN_NAME} has "
                f"{len(AUX_KEYS)} auxiliary camera(s). The exact count is resolved per sample, so "
                f"any nonzero value works here -- 0 does not, because it would hand the encoder "
                "one camera while the decoder composites the drawn subset."
            )
        if (
            n_aux
            and self._match_encoder_views
            and not self._latent_action.get("per_view_drop")
        ):
            raise ValueError(
                "match_encoder_views=True needs latent_action.per_view_drop=True: the prompt "
                "schema groups every auxiliary camera into one channel otherwise, so it renders "
                "all the aux views or none while the pixels follow the per-camera draw. That "
                "mismatch only surfaces inside the encoder's first forward, after allocation."
            )
        hw = self._latent_action.get("frame_hw")
        if hw is not None and (int(hw[0]), int(hw[1])) != self._view_hw:
            raise ValueError(
                f"latent_action.frame_hw={tuple(hw)} but this dataset renders every view at "
                f"{self._view_hw}. The tokenizer sizes the encoder's view from frame_hw and reads "
                "it off the pipeline's dict, not off anything this dataset emits, so a stale or "
                "borrowed value shows the encoder a different crop than the decoder draws, with "
                "nothing raising. If this is a bucket child, give the bucket a per-child frame_hw "
                "or turn on slots_are_decoder_tiles."
            )
        cfg_frames = self._latent_action.get("num_frames")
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
        self._domain_name = DOMAIN_NAME
        self._domain_id = check_robodojo_real_aligned_registration()
        self._action_normalization = action_normalization
        self._norm_stats: dict[str, torch.Tensor] | None = None
        self._root = Path(root)
        self._info: dict[str, Any] = {}
        self._episodes: dict[int, dict[str, Any]] = {}
        self._tasks: dict[int, str] = {}
        self._rows_cache: list[dict[str, Any]] | None = None

    def _build_index(
        self,
        tasks: Sequence[str] | None,
        robots: Sequence[str] | None,
        min_episode_length: int,
    ) -> None:
        """Scan every episode header into ``_refs`` and build the cumulative window index."""
        floor = max(int(min_episode_length), self._chunk_length + 1)
        refs: list[RoboDojoRealEpisodeRef] = []
        windows: list[int] = []
        dropped_short = 0
        paths, self._quarantined_episodes = partition_episode_paths(
            self._root,
            discover_robodojo_real_episodes(self._root, tasks=tasks, robots=robots),
            enabled=self._quarantine_enabled,
        )
        for path in paths:
            ref = scan_robodojo_real_episode(path)
            n_windows = ref.n_frames - self._chunk_length
            if ref.n_frames < floor or n_windows < 1:
                dropped_short += 1
                continue
            refs.append(ref)
            windows.append(n_windows)
        if not refs:
            if self._quarantined_episodes:
                raise ValueError(
                    f"{self._root}: no eligible episodes remain after quarantining "
                    f"{len(self._quarantined_episodes)} known-corrupt episodes and "
                    f"dropping {dropped_short} episodes shorter than {floor} frames"
                )
            raise ValueError(
                f"{self._root}: all {dropped_short} matching episodes are shorter than "
                f"{floor} frames (chunk_length={self._chunk_length})"
            )
        self._refs: list[RoboDojoRealEpisodeRef] = refs
        self._valid_cum: np.ndarray = np.cumsum(
            np.asarray(windows, dtype=np.int64), dtype=np.int64
        )
        if self._video_source == "mp4":
            self._verify_mp4_frame_counts()
        by_robot: dict[str, int] = {}
        for ref in refs:
            by_robot[ref.robot] = by_robot.get(ref.robot, 0) + 1
        logger.info(
            "%s: %d episodes (%s), %d frames, %d windows, %d dropped as shorter than %d frames; "
            "fps per robot %s",
            DOMAIN_NAME,
            len(refs),
            ", ".join(f"{k}={v}" for k, v in sorted(by_robot.items())),
            sum(r.n_frames for r in refs),
            int(self._valid_cum[-1]),
            dropped_short,
            floor,
            {r.robot: r.fps for r in refs},
        )

    def _enforce_episode_quarantine(self) -> None:
        """Defend cache restores too, and report the changed sampling boundary."""
        paths, removed = partition_episode_paths(
            self._root,
            (ref.path for ref in self._refs),
            enabled=self._quarantine_enabled,
        )
        if removed:
            kept = set(paths)
            self._refs = [ref for ref in self._refs if ref.path in kept]
            if not self._refs:
                raise ValueError(
                    f"{self._root}: cached index contains only quarantined episodes"
                )
            self._valid_cum = np.cumsum(
                np.asarray(
                    [ref.n_frames - self._chunk_length for ref in self._refs],
                    dtype=np.int64,
                ),
                dtype=np.int64,
            )
        self._quarantined_episodes = tuple(
            sorted(set(getattr(self, "_quarantined_episodes", ())) | set(removed))
        )
        if self._quarantined_episodes or not self._quarantine_enabled:
            logger.warning(
                "RoboDojo episode quarantine: %s",
                json.dumps(
                    {
                        "revision": QUARANTINE_REVISION,
                        "enabled": self._quarantine_enabled,
                        "root": str(self._root),
                        "count": len(self._quarantined_episodes),
                        "episodes": list(self._quarantined_episodes),
                        "eligible_windows": int(self._valid_cum[-1]),
                        "cache_identity": self._quarantine_cache_identity,
                    },
                    sort_keys=True,
                ),
            )

    def _verify_mp4_frame_counts(self) -> None:
        """``stream.frames == T`` on the CORE camera of every episode -- mp4 mode only."""
        import av  # noqa: PLC0415 -- only the mp4 path needs it

        unknown = 0
        for ref in self._refs:
            path = self._video_path_for(ref, CORE_KEY)
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} is missing, but video_source='mp4'. Pass video_source='hdf5' to read "
                    "the JPEG frames out of the episode file instead -- they are the same pixels."
                )
            with av.open(str(path)) as container:
                frames = int(container.streams.video[0].frames)
            if frames == 0:
                unknown += 1
                continue
            if frames != ref.n_frames:
                raise ValueError(
                    f"{path} holds {frames} frames but {ref.path} holds {ref.n_frames} pose rows. "
                    "The window indexes both by the same frame number, so the pixels and the "
                    "actions would be off by their difference with nothing raising downstream."
                )
        if unknown:
            logger.warning(
                "%s: %d of %d mp4 containers publish no frame count, so n_frames == T is "
                "UNVERIFIED for them",
                DOMAIN_NAME,
                unknown,
                len(self._refs),
            )

    def _probe_next_state_identity(self, per_group: int) -> None:
        """``max|action[t] - state[t+1]|`` on up to ``per_group`` episodes of every (robot, task)."""
        if per_group < 1:
            return
        seen: dict[tuple[str, str], int] = {}
        offenders: list[str] = []
        checked = 0
        for ref in self._refs:
            key = (ref.robot, ref.task)
            if seen.get(key, 0) >= per_group:
                continue
            seen[key] = seen.get(key, 0) + 1
            state, action = self._read_next_state_probe(ref)
            gap = robodojo_real_next_state_gap(state, action)
            checked += 1
            if gap > _NEXT_STATE_TOL:
                offenders.append(f"{ref.robot}/{ref.task}/{ref.path.name}={gap:.3e}")
        if offenders:
            logger.warning(
                "%s: action[t] == state[t+1] does NOT hold on %d of %d probed episodes: %s. The "
                "Case-B window is assembled as state[row0] + action[row0:row0+chunk] on the "
                "strength of that identity, so the right response is a PER-TASK table at the read, "
                "not a member-wide shift.",
                DOMAIN_NAME,
                len(offenders),
                checked,
                ", ".join(offenders[:8]),
            )
        else:
            logger.info(
                "%s: action[t] == state[t+1] bit-exact on %d probed episodes covering %d "
                "(robot, task) pairs",
                DOMAIN_NAME,
                checked,
                len(seen),
            )

    def _read_next_state_probe(
        self, ref: RoboDojoRealEpisodeRef
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read a selected probe episode's numeric streams."""
        import h5py  # noqa: PLC0415

        with h5py.File(ref.path, "r") as handle:
            state = _read_native_group_window(handle, H5_STATE_GROUP)
            action = _read_native_group_window(handle, H5_ACTION_GROUP)
        if state.shape[0] != ref.n_frames:
            raise ValueError(
                f"{ref.path}: probe read {state.shape[0]} state rows but the index declares "
                f"{ref.n_frames}; the episode changed after indexing"
            )
        return state, action

    def _video_path_for(self, ref: RoboDojoRealEpisodeRef, cam: str) -> Path:
        """``<task>/<robot>/preview_video/episode_%07d_<cam>.mp4``."""
        return self._root / EPISODE_VIDEO_TEMPLATE.format(
            task=ref.task, robot=ref.robot, index=ref.index, cam=cam
        )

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

    def _resolve_index(self, idx: int) -> tuple[RoboDojoRealEpisodeRef, int]:
        """flat sample index -> ``(episode, first EPISODE row of the window)``."""
        flat = int(idx) * self._sample_stride
        total = int(self._valid_cum[-1]) if self._valid_cum.size else 0
        if flat < 0:
            flat += total
        if not 0 <= flat < total:
            raise IndexError(f"index {idx} out of range for {len(self)} samples")
        slot = int(np.searchsorted(self._valid_cum, flat, side="right"))
        previous = int(self._valid_cum[slot - 1]) if slot > 0 else 0
        return self._refs[slot], flat - previous

    @property
    def action_dim(self) -> int:
        return ROBODOJO_REAL_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return robodojo_real_action_spec()

    @classmethod
    def _stats_path(cls) -> Path:
        return robodojo_real_stats_path()

    def load_action_stats(self) -> dict[str, torch.Tensor]:  # type: ignore[override]
        """Per INSTANCE, so ``action_stats_path`` is honoured and no classmethod is mutated."""
        from cosmos_framework.data.generator.action.action_normalization import (  # noqa: PLC0415
            load_action_stats,
        )

        return {
            key: torch.from_numpy(value).float()
            for key, value in load_action_stats(str(self._stats_file)).items()
        }

    def _decode_jpeg_window(
        self, colors: np.ndarray, cam: str, path: Path, row0: int
    ) -> torch.Tensor:
        return _decode_jpeg_rows(colors, cam, path)

    def _read_window(
        self,
        ref: RoboDojoRealEpisodeRef,
        row0: int,
        *,
        with_video: bool,
        sample_index: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, torch.Tensor]]:
        """``(case-B rows [chunk+1, 28], episode anchor [28], views)`` -- ONE file open."""
        import h5py

        n_rows = self._chunk_length + 1
        views: dict[str, torch.Tensor] = {}
        with h5py.File(ref.path, "r") as handle:
            anchor = _read_native_group_window(handle, H5_STATE_GROUP, 0, 1)[0]
            state_w = _read_native_group_window(
                handle, H5_STATE_GROUP, row0, n_rows
            )
            action_w = _read_native_group_window(
                handle, H5_ACTION_GROUP, row0, n_rows
            )
            if with_video and self._video_source == "hdf5":
                for cam in ALL_VIDEO_KEYS:
                    colors = handle[H5_VISION_COLORS_KEY.format(cam=cam)][
                        row0 : row0 + n_rows
                    ]
                    if len(colors) != n_rows:
                        raise RuntimeError(
                            f"{ref.path}: vision/{cam}/colors holds {len(colors)} rows at "
                            f"{row0}, but the window needs {n_rows}"
                        )
                    views[cam] = self._resize(
                        self._decode_jpeg_window(colors, cam, ref.path, row0)
                        .float()
                        .div_(255.0)
                    )
        rows = robodojo_real_case_b_rows(state_w, action_w, 0, self._chunk_length)
        return rows, anchor, views

    def action_window(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``([chunk_length + 1, 76], [chunk_length + 1, 76])`` -- the ACTION-ONLY path."""
        ref, row0 = self._resolve_index(idx)
        rows, anchor, _ = self._read_window(ref, row0, with_video=False)
        action, valid = self._build_action(
            rows, anchor, ref.robot, self.window_grip_intent(ref, row0)
        )
        return action, self._blank_unobserved_arm(valid, self._kept_cameras(ref, row0))

    def _episode_grip_intent(
        self, ref: RoboDojoRealEpisodeRef, handle: Any | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The episode's ``([T, 2] intent, [2] init)``, cached per worker (one extra read per episode)."""

        def read(h: Any) -> tuple[np.ndarray, np.ndarray]:
            grip = np.stack(
                [
                    np.asarray(
                        h[f"{H5_ACTION_GROUP}/{H5_EE_JOINT_KEY.format(side=side)}"][:],
                        dtype=np.float64,
                    ).reshape(-1)
                    for side in SIDES
                ],
                axis=1,
            )
            state0 = np.asarray(
                [
                    float(
                        np.asarray(
                            h[f"{H5_STATE_GROUP}/{H5_EE_JOINT_KEY.format(side=side)}"][
                                0
                            ]
                        ).reshape(-1)[0]
                    )
                    for side in SIDES
                ]
            )
            return robodojo_real_episode_grip_intent(grip, state0, ref.robot)

        def build() -> tuple[np.ndarray, np.ndarray]:
            if handle is not None:
                return read(handle)
            import h5py

            with h5py.File(ref.path, "r") as h:
                return read(h)

        cache = getattr(self, "_grip_cache", None)
        if cache is None:
            cache = self._grip_cache = EpisodeIntentCache()
        return cache.get(str(ref.path), build)

    def window_grip_intent(
        self, ref: RoboDojoRealEpisodeRef, row0: int, handle: Any | None = None
    ) -> np.ndarray:
        """``[chunk_length + 1, 2]``: row 0 at ``row0 - 1``, row k at ``row0 + k - 1``."""
        c, init = self._episode_grip_intent(ref, handle)
        frames = [int(row0) - 1 + k for k in range(self._chunk_length + 1)]
        return np.stack(
            [intent_at(c[:, a], frames, init=bool(init[a])) for a in (0, 1)], axis=1
        )

    def _build_action(
        self,
        rows: np.ndarray,
        anchor: np.ndarray,
        robot: str,
        grip_intent: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values, valid = build_robodojo_real_aligned_action(
            rows, anchor, robot=robot, grip_intent=grip_intent
        )
        return torch.from_numpy(values), torch.from_numpy(valid)

    def _decode_views_mp4(
        self, ref: RoboDojoRealEpisodeRef, row0: int
    ) -> dict[str, torch.Tensor]:
        """The sibling pattern: ``decode_video_frames`` on timestamps, one mp4 per camera."""
        from lerobot.datasets.video_utils import decode_video_frames  # noqa: PLC0415

        source_dt = 1.0 / ref.fps
        stamps = [(row0 + i) * source_dt for i in range(self._chunk_length + 1)]
        return {
            cam: self._resize(
                decode_video_frames(
                    self._video_path_for(ref, cam), stamps, self._tolerance_s
                )
            )
            for cam in ALL_VIDEO_KEYS
        }

    def _resize(self, frames: torch.Tensor) -> torch.Tensor:
        target_h, target_w = self._view_hw
        if int(frames.shape[-2]) == target_h and int(frames.shape[-1]) == target_w:
            return frames
        return F.interpolate(
            frames, size=(target_h, target_w), mode="bilinear", align_corners=False
        )

    def _draw_views(self, episode_idx: int, offset: int) -> tuple[bool, ...]:
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            choose_view_subset,
        )

        return choose_view_subset(
            self._view_policy,
            len(ALL_VIDEO_KEYS),
            episode_idx=int(episode_idx),
            start=int(offset),
            epoch=int(getattr(self, "_dp_epoch_hint", 0)),
            p_single=self._p_single_view,
        )

    def _kept_cameras(self, ref: RoboDojoRealEpisodeRef, row0: int) -> list[str]:
        """The cameras THIS sample renders, in slot order."""
        keep = self._draw_views(ref.draw_key, row0)
        return [cam for cam, on in zip(ALL_VIDEO_KEYS, keep) if on]

    def _blank_unobserved_arm(
        self, valid: torch.Tensor, kept: Sequence[str]
    ) -> torch.Tensor:
        """``action_valid`` with the arm this draw cannot see dropped from the loss."""
        if not self._mask_unobserved_arm or len(kept) != 1:
            return valid
        side = _WRIST_HIDES_ARM.get(kept[0])
        if side is None:
            return valid
        return torch.from_numpy(
            blank_unobserved_arm(valid.numpy(), side, native=_NATIVE_ARM[side])
        )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            truncate_to_clip,
        )
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            composite_views,
        )

        ref, row0 = self._resolve_index(int(idx))
        want_hdf5_video = self._video_source == "hdf5"
        rows, anchor, views = self._read_window(
            ref, row0, with_video=want_hdf5_video, sample_index=int(idx)
        )
        if not want_hdf5_video:
            views = self._decode_views_mp4(ref, row0)
        action, action_valid = self._build_action(
            rows, anchor, ref.robot, self.window_grip_intent(ref, row0)
        )

        _t_clip, views, action = truncate_to_clip(
            self._latent_action,
            views,
            action,
            ref.draw_key,
            row0,
            int(getattr(self, "_dp_epoch_hint", 0)),
        )
        action_valid = action_valid[: action.shape[0]]

        keep = self._draw_views(ref.draw_key, row0)
        kept = [cam for cam, on in zip(ALL_VIDEO_KEYS, keep) if on]
        action_valid = self._blank_unobserved_arm(action_valid, kept)
        video = composite_views(
            views[kept[0]],
            [views[cam] for cam in kept[1:]],
            aux_aspect=AUX_ASPECT,
        )
        extras: dict[str, Any] = self._encoder_extras(
            views, keep, ref.draw_key, row0
        )
        result = self._build_result(
            mode=self._choose_mode(),
            video=video,
            action=action,
            ai_caption=self._caption(ref),
            action_valid=action_valid,
            additional_view_description=layout_sentence_for(kept),
            conditioning_fps=torch.tensor(int(round(ref.fps)), dtype=torch.long),
            **extras,
        )
        result["viewpoint"] = (
            "concat_view" if len(kept) > 1 else _SINGLE_VIEWPOINT[kept[0]]
        )
        return result

    def _encoder_extras(
        self,
        views: dict[str, torch.Tensor],
        keep: Sequence[bool],
        episode_idx: int,
        offset: int,
    ) -> dict[str, Any]:
        """The ``encoder_*`` keys, or none at all."""
        if self._latent_action is None:
            return {}
        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            build_encoder_slots,
            choose_present_slots,
        )

        epoch = int(getattr(self, "_dp_epoch_hint", 0))
        out: dict[str, Any] = {
            "latent_action_present": torch.tensor(
                choose_present_slots(self._latent_action, episode_idx, offset, epoch),
                dtype=torch.bool,
            ),
        }
        encoder_cfg = self._latent_action
        if int(encoder_cfg.get("num_aux_views", 0) or 0):
            encoder_cfg = {**encoder_cfg, "num_aux_views": 2 * len(AUX_KEYS)}
        out.update(
            build_encoder_slots(
                encoder_cfg,
                views,
                core_key=CORE_KEY,
                aux_keys=AUX_KEYS,
                camera_labels=[VIEW_PHRASE[k] for k in ALL_VIDEO_KEYS],
                episode_idx=episode_idx,
                start=offset,
                epoch=epoch,
                dataset_name=_ALIGNED_MEMBER,
                keep_view_override=list(keep) if self._match_encoder_views else None,
            )
        )
        return out

    def _caption(self, ref: RoboDojoRealEpisodeRef) -> str:
        """The episode's own ``instruction``, verbatim."""
        return ref.instruction


def layout_sentence_for(cams: Sequence[str]) -> str:
    """The decoder's description of the composite it is actually being shown."""
    if len(cams) == 1:
        return f"A single view from {VIEW_PHRASE[cams[0]]}."
    top, rest = cams[0], list(cams[1:])
    if len(rest) == 1:
        return f"The top row is {VIEW_PHRASE[top]}. The bottom row is {VIEW_PHRASE[rest[0]]}."
    return (
        f"The top row is {VIEW_PHRASE[top]}. The bottom row contains two horizontally "
        f"concatenated views: on the left, {VIEW_PHRASE[rest[0]]}; on the right, "
        f"{VIEW_PHRASE[rest[1]]}."
    )
