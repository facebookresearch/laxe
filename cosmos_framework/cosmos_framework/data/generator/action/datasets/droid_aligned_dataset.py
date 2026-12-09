# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""DROID in the aligned action layout: 66 channels, the single arm in the right-arm slot.

``DROIDAlignedDataset`` reads DROID's LeRobot export through ``DROIDLeRobotDataset`` (wrist and
two exterior cameras, joint and cartesian state, commanded joints, commanded cartesian target and
gripper) and emits the 66-channel action with its per-channel ``action_valid``. The shared gripper
channel is the latched grip label computed per episode from the gripper velocity
(``latch_episode``).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from cosmos_framework.data.generator.action.action_normalization import (
    normalizer_stats_dir,
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    ABS_RIGHT_SLICE,
    ALIGNED_DOMAIN,
    grip_channel,
    GripSignal,
    REL_SLICE,
    relative_block,
    RelativeAnchor,
    shared_spec_blocks,
    SHARED_ACTION_DIM,
    action_valid,
    ACTION_BLOCK_BOUNDS,
)
from cosmos_framework.data.generator.action.datasets.cosmos3_action_lerobot import (
    ActionSpec,
    build_action_spec,
    Joint,
    Pos,
    Rot,
)
from cosmos_framework.data.generator.action.datasets.droid_lerobot_dataset import (
    _ENCODER_CAMERA_LABELS,
    _GRIPPER_STATE_FEATURE,
    _JOINT_ACTION_FEATURE,
    _JOINT_STATE_FEATURE,
    DROIDLeRobotDataset,
    LEROBOT_ROOTS,
    STATE_FEATURE,
)
from cosmos_framework.data.generator.action.pose_utils import convert_rotation
from cosmos_framework.data.generator.action.tool_frames import (
    DROID_ROBOTIQ_2F85,
    ROBOTIQ_ON_FLANGE_ROT_DEG,
)
from cosmos_framework.data.generator.action.view_composite import (
    choose_view_subset,
    composite_views,
    VIEW_POLICIES,
)
from scipy.spatial.transform import Rotation as R

__all__ = [
    "_ENCODER_CAMERA_LABELS",
    "ABS_RIGHT_SLICE",
    "CMD_SLICE",
    "DROID_ACTION_DIM",
    "DROIDAlignedDataset",
    "GRIP_CHANNEL",
    "LEROBOT_ROOTS",
    "NATIVE_GRIP_CMD_SLICE",
    "NATIVE_GRIP_MEAS_SLICE",
    "NATIVE_JOINT_SLICE",
    "REL_SLICE",
    "STATE_FEATURE",
    "droid_aligned_action",
    "droid_aligned_components",
    "droid_shared_block",
    "grip_channel",
]

_CARTESIAN_ACTION_FEATURE = "action.cartesian_position"

_NATIVE_BLOCK_WIDTHS: tuple[tuple[str, int], ...] = (
    ("native_joint", 7),
    ("cmd_pos", 3),
    ("cmd_rot", 6),
    ("native_grip_cmd", 1),
    ("native_grip_meas", 1),
)

NATIVE_DIM: int = sum(width for _, width in _NATIVE_BLOCK_WIDTHS)
DROID_ACTION_DIM: int = SHARED_ACTION_DIM + NATIVE_DIM

DROID_ALIGNED_DOMAIN: str = ALIGNED_DOMAIN["droid"]
DROID_STATS_FILENAME: str = f"{DROID_ALIGNED_DOMAIN}_stats.json"

_POSE_DIM: int = ACTION_BLOCK_BOUNDS["left_rot"][1] - ACTION_BLOCK_BOUNDS["left_pos"][0]
_POS_DIM: int = ACTION_BLOCK_BOUNDS["left_pos"][1] - ACTION_BLOCK_BOUNDS["left_pos"][0]


def _native_bounds() -> dict[str, tuple[int, int]]:
    """``label -> (start, stop)`` for the native tail, in absolute channel coordinates."""
    out: dict[str, tuple[int, int]] = {}
    start = SHARED_ACTION_DIM
    for label, width in _NATIVE_BLOCK_WIDTHS:
        out[label] = (start, start + width)
        start += width
    return out


NATIVE_BOUNDS: dict[str, tuple[int, int]] = _native_bounds()
NATIVE_JOINT_SLICE: slice = slice(*NATIVE_BOUNDS["native_joint"])
CMD_POS_SLICE: slice = slice(*NATIVE_BOUNDS["cmd_pos"])
CMD_ROT_SLICE: slice = slice(*NATIVE_BOUNDS["cmd_rot"])
CMD_SLICE: slice = slice(NATIVE_BOUNDS["cmd_pos"][0], NATIVE_BOUNDS["cmd_rot"][1])
NATIVE_GRIP_CMD_SLICE: slice = slice(*NATIVE_BOUNDS["native_grip_cmd"])
NATIVE_GRIP_MEAS_SLICE: slice = slice(*NATIVE_BOUNDS["native_grip_meas"])
_SHARED_GRIP_OFFSET: int = ABS_RIGHT_SLICE.stop - ABS_RIGHT_SLICE.start - 1
GRIP_CHANNEL: int = ABS_RIGHT_SLICE.stop - 1

_ANCHOR_CACHE_MAX = 8192


def _rot_z(rad: float) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# The tool transform used when none is given (the RoboMIND Franka shared block).
DEFAULT_TOOL_ROT_DEG = 135.03
DEFAULT_TOOL_OFFSET = np.array([0.0, 0.0, -0.0965])


def droid_shared_block(
    cart6: np.ndarray,
    grip01: np.ndarray,
    *,
    tool_offset: np.ndarray | None = None,
    tool_rot_deg: float | None = None,
) -> torch.Tensor:
    """Franka ``[T, 6]`` cartesian pose + ``[T]`` gripper -> ``[T, 10]`` tool-frame pos + rot6d + grip.

    ``cart6`` is the flange pose (position, euler xyz); the tool frame is the flange rotated by
    ``tool_rot_deg`` about z and offset by ``tool_offset`` (expressed in the tool frame).
    """
    if tool_offset is None:
        tool_offset = DEFAULT_TOOL_OFFSET
    if tool_rot_deg is None:
        tool_rot_deg = DEFAULT_TOOL_ROT_DEG
    cart6 = np.atleast_2d(np.asarray(cart6, dtype=np.float64))
    r_droid = R.from_euler("xyz", cart6[:, 3:6]).as_matrix()
    r_grip = r_droid @ _rot_z(np.radians(tool_rot_deg)).T
    p_grip = cart6[:, :3] - np.einsum("nij,j->ni", r_grip, np.asarray(tool_offset))
    rot6d = np.concatenate([r_grip[:, :, 0], r_grip[:, :, 1]], axis=-1)
    g = np.asarray(grip01, dtype=np.float64).reshape(-1, 1)
    return torch.from_numpy(np.concatenate([p_grip, rot6d, g], axis=-1)).float()


def droid_aligned_components() -> list[Any]:
    """DROID's 66 aligned-layout channels as ``ActionSpec`` components."""
    return [
        *shared_spec_blocks(),
        Joint(n=_NATIVE_BLOCK_WIDTHS[0][1], label="joint", prefix="native"),
        Pos(prefix="cmd"),
        Rot("rot6d", prefix="cmd"),
        GripSignal("native_grip_cmd"),
        GripSignal("native_grip_meas"),
    ]


DROID_TOOL_OFFSET: np.ndarray = -DROID_ROBOTIQ_2F85.vector()
DROID_TOOL_ROT_DEG: float = ROBOTIQ_ON_FLANGE_ROT_DEG


def droid_aligned_shared_block(cart6: np.ndarray, grip01: np.ndarray) -> torch.Tensor:
    """``droid_shared_block`` with the aligned-layout tool transform -- ``[T, 10]`` pos + rot6d + grip."""
    return droid_shared_block(
        cart6,
        grip01,
        tool_offset=DROID_TOOL_OFFSET,
        tool_rot_deg=DROID_TOOL_ROT_DEG,
    )


def droid_grip_pose(cart6: np.ndarray) -> np.ndarray:
    """``[T, 6]`` DROID cartesian (flange, euler xyz) -> ``[T, 9]`` grip-centre ``pos + rot6d``."""
    cart = np.atleast_2d(np.asarray(cart6, dtype=np.float64))
    filler = np.zeros(cart.shape[0], dtype=np.float64)
    return droid_aligned_shared_block(cart, filler).numpy()[:, :_POSE_DIM].astype(np.float64)


def _pose_to_pos_quat(pose9: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``[T, 9]`` ``pos + rot6d`` -> ``([T, 3] pos, [T, 4] quat xyzw)``, both float64."""
    pose = np.atleast_2d(np.asarray(pose9, dtype=np.float64))
    pos = pose[:, :_POS_DIM]
    quat = np.asarray(
        convert_rotation(
            pose[:, _POS_DIM:_POSE_DIM], input_format="rot6d", output_format="quat_xyzw"
        ),
        dtype=np.float64,
    )
    return pos, quat


def droid_aligned_action(
    *,
    shared_right: np.ndarray,
    native_joint: np.ndarray,
    measured_joint: np.ndarray,
    cmd_pose: np.ndarray,
    anchor_pose: np.ndarray,
    anchor_joint: np.ndarray,
    grip_meas: np.ndarray | None = None,
    grip_intent: np.ndarray | None = None,
    last_gripper_cmd: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble one DROID sample: ``(action [T, 66], action_valid [T, 66])``, both float32."""
    shared = np.asarray(shared_right, dtype=np.float32)
    n_rows = int(shared.shape[0])
    abs_arm_dim = ABS_RIGHT_SLICE.stop - ABS_RIGHT_SLICE.start
    _require(shared, (n_rows, abs_arm_dim), "shared_right")
    _require(native_joint, (n_rows, _NATIVE_BLOCK_WIDTHS[0][1]), "native_joint")
    _require(measured_joint, (n_rows, _NATIVE_BLOCK_WIDTHS[0][1]), "measured_joint")
    _require(cmd_pose, (n_rows, _POSE_DIM), "cmd_pose")
    _require(anchor_pose, (_POSE_DIM,), "anchor_pose")
    _require(anchor_joint, (_NATIVE_BLOCK_WIDTHS[0][1],), "anchor_joint")
    analogue = shared[:, _SHARED_GRIP_OFFSET].copy()
    if grip_meas is None:
        if n_rows != 1:
            raise ValueError(
                "grip_meas is required for a multi-row DROID window (native [65] is the measured "
                "closure of every row)"
            )
        grip_meas = analogue
    _require(grip_meas, (n_rows,), "grip_meas")
    if grip_intent is None:
        if n_rows != 1 or last_gripper_cmd is None:
            raise ValueError(
                "ch 19 needs grip_intent (training: the per-episode intent column) or, for a "
                "one-row serving call, last_gripper_cmd (the last executed binary command, 0 at "
                "reset); the row-0 gripper reading is the measured closure, not the intent."
            )
        grip_intent = np.float32([float(float(last_gripper_cmd) >= 0.5)])
    _require(grip_intent, (n_rows,), "grip_intent")

    pos, quat = _pose_to_pos_quat(shared[:, :_POSE_DIM])
    anchor_pos, anchor_quat = _pose_to_pos_quat(
        np.asarray(anchor_pose, dtype=np.float64).reshape(1, _POSE_DIM)
    )

    rel = relative_block(
        n_rows,
        quat_order="xyzw",
        anchor=RelativeAnchor(
            right_pos=anchor_pos[0],
            right_quat=anchor_quat[0],
            right_joint=np.asarray(anchor_joint, dtype=np.float64).reshape(-1),
        ),
        right_pos=pos,
        right_quat=quat,
        right_joint=np.asarray(measured_joint, dtype=np.float64),
    )
    if rel.right_joint_overflow is not None:  # pragma: no cover - DROID is a 7-DoF arm
        raise ValueError(
            "DROID reported more than seven joints, so the relative arm block overflowed. That "
            "cannot happen on a Franka Panda; the joint column is the wrong column."
        )

    action = np.zeros((n_rows, DROID_ACTION_DIM), dtype=np.float32)
    action[:, ABS_RIGHT_SLICE] = shared
    action[:, GRIP_CHANNEL] = np.asarray(grip_intent, dtype=np.float32)
    action[:, REL_SLICE] = rel.values
    action[:, NATIVE_JOINT_SLICE] = np.asarray(native_joint, dtype=np.float32)
    action[:, CMD_SLICE] = np.asarray(cmd_pose, dtype=np.float32)
    action[:, NATIVE_GRIP_CMD_SLICE.start] = analogue
    action[:, NATIVE_GRIP_MEAS_SLICE.start] = np.asarray(grip_meas, dtype=np.float32)

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=False,
        abs_right=True,
        native_valid=np.ones((n_rows, NATIVE_DIM), dtype=np.float32),
    )
    return action, valid


def droid_aligned_episode_anchor(
    first_row: dict[str, Any], state_feature: str
) -> tuple[np.ndarray, np.ndarray]:
    """``(pose9, joint7)`` from the EPISODE's first table row: aligned grip-site pose + measured joints."""
    cart6 = np.asarray(first_row[state_feature], dtype=np.float64).reshape(-1)
    joint = np.asarray(first_row[_JOINT_STATE_FEATURE], dtype=np.float64).reshape(-1)
    return droid_grip_pose(cart6[None, :])[0], joint


def droid_aligned_cmd_pose_rows(
    sample: dict[str, Any], cart: np.ndarray, n: int, chunk_length: int
) -> np.ndarray:
    """``[n, 9]`` grip-site pose of the COMMANDED cartesian target (see ``_cmd_pose_rows``)."""
    raw = sample.get(_CARTESIAN_ACTION_FEATURE)
    if raw is None:
        raise KeyError(
            f"{_CARTESIAN_ACTION_FEATURE!r} is missing from the sample. The DROID reader "
            "appends the COMMANDED cartesian target at [55:64]; register it in "
            "`_delta_timestamps` (see `_extra_delta_timestamps`) or the native tail is blank "
            "while `action_valid` claims it is filled."
        )
    cmd6 = np.asarray(raw, dtype=np.float64)[-chunk_length:]
    rows = np.concatenate([np.asarray(cart, dtype=np.float64)[:1], cmd6], axis=0)[:n]
    return droid_grip_pose(rows)


def droid_aligned_sample_action(
    sample: dict[str, Any],
    *,
    state_feature: str,
    action_feature: str,
    chunk_length: int,
    anchor_pose: np.ndarray,
    anchor_joint: np.ndarray,
    grip_intent: Callable[[np.ndarray], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """``(action [T, 66], action_valid [T, 66])`` for ONE window from the loader's sample dict."""
    s = sample
    n = chunk_length + 1
    cart = np.asarray(s[state_feature])[-n:]
    cmd = np.asarray(s[action_feature])[-chunk_length:].reshape(-1)
    meas = float(np.asarray(s[_GRIPPER_STATE_FEATURE])[-n:].reshape(-1)[0])
    grip = grip_channel(meas, cmd, n)
    shared = droid_aligned_shared_block(cart, grip)
    joints = torch.from_numpy(
        np.asarray(s[_JOINT_ACTION_FEATURE], dtype=np.float32)
    ).float()
    if len(joints) == len(shared) - 1:
        meas_joint = torch.from_numpy(
            np.asarray(s[_JOINT_STATE_FEATURE], dtype=np.float32)
        ).float()[-n]
        joints = torch.cat([meas_joint.unsqueeze(0), joints], dim=0)

    measured_joint = np.asarray(s[_JOINT_STATE_FEATURE], dtype=np.float64)[-n:]
    cmd_pose = droid_aligned_cmd_pose_rows(s, cart, n, chunk_length)
    shared_np = shared.numpy()
    grip_meas = np.asarray(s[_GRIPPER_STATE_FEATURE], dtype=np.float32).reshape(-1)
    if grip_meas.shape[0] < n:
        raise ValueError(
            f"{_GRIPPER_STATE_FEATURE} has {grip_meas.shape[0]} rows, need {n}: native [65] is "
            "the measured closure of every window row (the loader must run with use_state)"
        )
    return droid_aligned_action(
        shared_right=shared_np,
        native_joint=joints.numpy(),
        measured_joint=measured_joint,
        cmd_pose=cmd_pose,
        anchor_pose=anchor_pose,
        anchor_joint=anchor_joint,
        grip_meas=grip_meas[-n:],
        grip_intent=grip_intent(shared_np[:, _SHARED_GRIP_OFFSET]),
    )


def _require(array: Any, shape: tuple[int, ...], name: str) -> None:
    values = np.asarray(array)
    if values.shape != shape:
        raise ValueError(f"{name} must have shape {shape}; got {values.shape}")
    if not np.all(np.isfinite(np.asarray(values, dtype=np.float64))):
        raise ValueError(f"{name} contains non-finite values")


GRIP_CMD_FEATURE = "action.gripper_position"


GRIP_VEL_FEATURE = "action.gripper_velocity"


GRIP_STATE_FEATURE = _GRIPPER_STATE_FEATURE


FRAME_INDEX_FEATURE = "frame_index"


EPISODE_INDEX_FEATURE = "episode_index"


LATCH_ON = 0.5


LATCH_OFF = 0.5


INIT_CMD = 0.5


INIT_STATE = 0.5


GUARD_OPEN = 0.05


GUARD_MIN_AGE = 5


RECLOSE_V = 0.1


RECLOSE_S = 0.5


RECLOSE_FRAMES = 2


NAN_MAX_FRAC = 0.001


NAN_MIN_FRAMES = 5000


ZERO_RELABEL_FAIL_AFTER = 500


ZERO_RELABEL_MIN_ELIGIBLE = 1


RELABEL_CHANGED_THR = 0.05


_LATCH_CACHE_MAX = 4096


_BEFORE_EPISODE = -(10**9)


class GripAlignmentError(RuntimeError):
    """The cached episode columns disagree with the window the loader fetched."""


@dataclass(frozen=True)
class LatchResult:
    z: np.ndarray
    label: np.ndarray
    onset: np.ndarray
    n_nan: int
    n_close_onsets: int
    n_release_onsets: int
    n_guarded: int
    init: int = 0


def latch_episode(
    v: np.ndarray,
    a: np.ndarray,
    s: np.ndarray,
    *,
    init_rule: bool = True,
    guard: bool = True,
) -> LatchResult:
    """The latched label for ONE episode."""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    n = int(v.shape[0])
    if not (a.shape[0] == s.shape[0] == n):
        raise ValueError(
            f"latch inputs disagree in length: v={n} a={a.shape[0]} s={s.shape[0]}"
        )
    z = np.zeros(n, dtype=np.int8)
    onset = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return LatchResult(z, z.astype(np.float32), onset, 0, 0, 0, 0)
    nan = np.isnan(v)
    cur = 1 if (init_rule and a[0] > INIT_CMD and s[0] >= INIT_STATE) else 0
    init = cur
    cur_onset = _BEFORE_EPISODE if cur == 1 else -1
    n_on = n_off = 0
    reclose = True
    streak = 0
    for t in range(n):
        vt = v[t]
        if not nan[t]:
            if reclose:
                streak = (
                    streak + 1
                    if cur == 0 and vt > RECLOSE_V and s[t] >= RECLOSE_S
                    else 0
                )
            if vt > LATCH_ON or (reclose and streak >= RECLOSE_FRAMES):
                if cur == 0:
                    cur_onset = t
                    n_on += 1
                cur = 1
                streak = 0
            elif vt < -LATCH_OFF:
                if cur == 1:
                    n_off += 1
                cur = 0
                cur_onset = -1
        z[t] = cur
        onset[t] = cur_onset if cur == 1 else -1

    label = z.astype(np.float32)
    n_guarded = 0
    if guard:
        age = np.arange(n, dtype=np.int64) - onset
        g = (
            (z == 1)
            & (label == 1.0)
            & (a < GUARD_OPEN)
            & (s < GUARD_OPEN)
            & (age > GUARD_MIN_AGE)
        )
        n_guarded = int(g.sum())
        label[g] = 0.0
    return LatchResult(z, label, onset, int(nan.sum()), n_on, n_off, n_guarded, init)


def _bitwise_equal(x: np.ndarray, y: np.ndarray) -> bool:
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float32))
    y = np.ascontiguousarray(np.asarray(y, dtype=np.float32))
    return x.shape == y.shape and bool(
        np.array_equal(x.view(np.uint32), y.view(np.uint32))
    )


@dataclass
class _LatchEntry:
    a: np.ndarray
    s: np.ndarray
    v: np.ndarray
    label: np.ndarray
    n_nan: int
    n_close_onsets: int
    init: int = 0


def read_latch_columns(table: Any, start: int, stop: int) -> dict[str, np.ndarray]:
    """``frame_index``, ``v``, ``a``, ``s`` for rows ``[start, stop)`` of a shard's ``hf_dataset``."""
    cols = [
        FRAME_INDEX_FEATURE,
        EPISODE_INDEX_FEATURE,
        GRIP_VEL_FEATURE,
        GRIP_CMD_FEATURE,
        GRIP_STATE_FEATURE,
    ]
    names = set(getattr(table, "column_names", None) or cols)
    missing = [c for c in cols if c not in names]
    if missing:
        raise KeyError(
            f"latched grip target needs columns {missing} in the DROID shard, which has "
            f"{sorted(names)[:20]}... -- refusing to train without the latched grip target."
        )
    view = table.with_format("numpy", columns=cols)
    batch = view[int(start) : int(stop)]
    out = {}
    for c in cols:
        arr = np.asarray(batch[c])
        out[c] = arr.reshape(arr.shape[0], -1)[:, 0] if arr.ndim > 1 else arr
    return out


def episode_latch(
    cols: dict[str, np.ndarray],
    where: str,
    expected_length: int | None = None,
) -> _LatchEntry:
    """The per-episode latch entry for ``grip_mode`` from the episode's ``read_latch_columns``."""
    fi = np.asarray(cols[FRAME_INDEX_FEATURE]).astype(np.int64)
    length = int(fi.shape[0] if expected_length is None else expected_length)
    if fi.shape[0] != length or not np.array_equal(
        fi, np.arange(length, dtype=np.int64)
    ):
        raise GripAlignmentError(
            f"{where}: rows do not carry contiguous frame_index 0..{length - 1} "
            f"(got {fi[:3]}..{fi[-3:]})"
        )
    ep_col = np.asarray(cols[EPISODE_INDEX_FEATURE]).astype(np.int64)
    if ep_col.size and not np.all(ep_col == ep_col[0]):
        raise GripAlignmentError(f"{where}: rows span several episode_index values")
    a = np.asarray(cols[GRIP_CMD_FEATURE], dtype=np.float32)
    s = np.asarray(cols[GRIP_STATE_FEATURE], dtype=np.float32)
    v = np.asarray(cols[GRIP_VEL_FEATURE], dtype=np.float32)
    res = latch_episode(v, a, s)
    if length and res.n_nan == length:
        raise ValueError(f"{where}: every gripper velocity is NaN")
    return _LatchEntry(
        a=a,
        s=s,
        v=v,
        label=res.label,
        n_nan=res.n_nan,
        n_close_onsets=res.n_close_onsets,
        init=res.init,
    )


def grip_intent_window(entry: _LatchEntry, f0: int, chunk: int) -> np.ndarray:
    """``[chunk + 1]`` ch 19 for the window starting at episode frame ``f0``: ``L[f0 - 1]`` then rows 1..T."""
    rows = entry.label[f0 : f0 + chunk].astype(np.float32)
    row0 = float(entry.label[f0 - 1]) if f0 > 0 else float(entry.init)
    return np.concatenate([np.float32([row0]), rows.astype(np.float32)])


class DROIDAlignedDataset(DROIDLeRobotDataset):
    """DROID windows: the 66-channel action, its ``action_valid``, and the composed camera canvas.

    ``view_policy`` may show a subset of the three cameras for a sample (chosen deterministically
    from the episode, window and epoch); the canvas, its description and the encoder slots then
    all use that subset.
    """

    EMBODIMENT_TYPE: str = DROID_ALIGNED_DOMAIN

    _AUX_ASPECT: float = 16 / 9

    _VIEW_ORDER = ("wrist", "left", "right")
    _VIEW_PHRASE = {
        "wrist": "the wrist-mounted camera",
        "left": "a third-person view of the scene from the left, with the robot visible",
        "right": "a third-person view of the scene from the right, with the robot visible",
    }

    def __init__(
        self,
        *args: Any,
        view_policy: str = "all",
        p_single_view: float = 0.5,
        **kwargs: Any,
    ) -> None:
        if view_policy not in VIEW_POLICIES:
            raise ValueError(
                f"view_policy must be one of {VIEW_POLICIES}, got {view_policy!r}"
            )
        self._ep_starts: dict[int, np.ndarray] = {}
        self._ep_stops: dict[int, np.ndarray] = {}
        super().__init__(*args, **kwargs)
        self._domain_name = DROID_ALIGNED_DOMAIN
        self._view_policy = view_policy
        self._p_single_view = float(p_single_view)
        self._view_keep: tuple[bool, ...] = (True, True, True)
        self._encoder_keep_view_override: list[bool] | None = None
        self._last_sample: dict[str, Any] | None = None
        self._anchor_cache: OrderedDict[
            tuple[int, int], tuple[np.ndarray, np.ndarray]
        ] = OrderedDict()
        self._last_anchor_key: tuple[int, int] | None = None
        self._last_anchor_row: int | None = None
        self._latch_cache: OrderedDict[tuple[int, int], _LatchEntry] = OrderedDict()
        self._last_window: tuple[int, int, int] | None = None
        self._latch_frames = 0
        self._latch_nan_frames = 0

    def _register_sources(self, indices: list[int] | None = None) -> None:
        """Also load the commanded cartesian column, for the native tail."""
        self._delta_timestamps.setdefault(
            _CARTESIAN_ACTION_FEATURE, self._delta_timestamps[self._action_features]
        )
        super()._register_sources(indices)

    def _append_index_records(
        self, *, meta: Any, ds_idx: int, dataset_label: str | None = None
    ) -> None:
        """Record every episode's first and last row, then lay out the flat index."""
        self._ep_starts[int(ds_idx)] = np.asarray(
            list(meta.episodes["dataset_from_index"]), dtype=np.int64
        )
        self._ep_stops[int(ds_idx)] = np.asarray(
            list(meta.episodes["dataset_to_index"]), dtype=np.int64
        )
        super()._append_index_records(
            meta=meta, ds_idx=ds_idx, dataset_label=dataset_label
        )

    def _normalizer_path(self) -> Path:  # type: ignore[override]
        """The fitted stats file, ``$LAXE_ACTION_STATS_DIR/droid_aligned_stats.json``."""
        return normalizer_stats_dir() / DROID_STATS_FILENAME

    @property
    def action_dim(self) -> int:
        return DROID_ACTION_DIM

    def _build_action_spec(self) -> ActionSpec:
        return build_action_spec(*droid_aligned_components())

    # -- sample assembly ------------------------------------------------------

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self._view_policy == "all":
            self._view_keep = (True, True, True)
            self._encoder_keep_view_override = None
        else:
            _, _, episode_id, frame_offset = self._resolve_index(int(idx))
            self._view_keep = choose_view_subset(
                self._view_policy,
                3,
                episode_idx=int(episode_id),
                start=int(frame_offset),
                epoch=int(getattr(self, "_dp_epoch_hint", 0)),
                p_single=self._p_single_view,
            )
            self._encoder_keep_view_override = list(self._view_keep)
        return super().__getitem__(idx)

    def _compose_multi_view(self, sample: dict[str, Any]) -> torch.Tensor:
        """The canvas of the kept cameras: the core view on top, the others below it."""
        full = super()._compose_multi_view(sample)
        if all(self._view_keep):
            return full
        views = self._last_views_by_key
        if views is None:  # pragma: no cover - the parent always stashes on this path
            raise RuntimeError(
                "view_policy is not 'all' but the per-view frames were not captured."
            )
        kept = [
            views[self._image_features[name]]
            for name, on in zip(self._VIEW_ORDER, self._view_keep)
            if on
        ]
        return composite_views(kept[0], kept[1:], aux_aspect=self._AUX_ASPECT)

    def _view_description(self) -> str:
        """The decoder's sentence for the kept views, matching the canvas built from them."""
        kept = [n for n, on in zip(self._VIEW_ORDER, self._view_keep) if on]
        if len(kept) == 1:
            return f"A single view from {self._VIEW_PHRASE[kept[0]]}."
        top, rest = kept[0], kept[1:]
        if len(rest) == 1:
            return (
                f"The top row is {self._VIEW_PHRASE[top]}. "
                f"The bottom row is {self._VIEW_PHRASE[rest[0]]}."
            )
        return (
            f"The top row is {self._VIEW_PHRASE[top]}. The bottom row contains two "
            "horizontally concatenated third-person perspective views of the scene from "
            "opposite sides, with the robot visible."
        )

    def _fetch_sample(self, idx: int) -> tuple[str, int, int, dict[str, Any]]:
        """Load the window and remember its episode, for the anchor and the grip latch."""
        dataset_idx, row_idx, episode_id, _ = self._resolve_index(int(idx))
        self._last_anchor_key = (int(dataset_idx), int(episode_id))
        self._last_window = (int(dataset_idx), int(episode_id), int(row_idx))
        self._last_anchor_row = self._episode_first_row(
            int(dataset_idx), int(episode_id)
        )
        out = super()._fetch_sample(idx)
        self._last_sample = out[3]
        return out

    def _build_result(self, *, action: torch.Tensor, **kw: Any) -> dict[str, Any]:
        """Replace ``action`` with the 66-channel aligned action of the fetched window."""
        s = self._last_sample
        if s is None:  # pragma: no cover - _fetch_sample always runs first
            raise RuntimeError("_build_result called before _fetch_sample")
        anchor_pose, anchor_joint = self._episode_anchor()
        values, valid = droid_aligned_sample_action(
            s,
            state_feature=self._state_features,
            action_feature=self._action_features,
            chunk_length=self._chunk_length,
            anchor_pose=anchor_pose,
            anchor_joint=anchor_joint,
            grip_intent=lambda grip: self._grip_intent_column(s, grip),
        )
        kw["additional_view_description"] = self._view_description()
        kw["action_valid"] = torch.from_numpy(valid)
        return super()._build_result(action=torch.from_numpy(values), **kw)

    # -- episode anchor -------------------------------------------------------

    def _episode_first_row(self, dataset_idx: int, episode_id: int) -> int:
        """The episode's first row in source ``dataset_idx``'s LeRobot table."""
        starts = self._ep_starts.get(dataset_idx)
        if starts is None:
            raise RuntimeError(
                f"no episode-start table for dataset {dataset_idx}; "
                f"`_append_index_records` never ran for it, so the relative block at "
                f"[{REL_SLICE.start}:{REL_SLICE.stop}] has no episode anchor."
            )
        if not 0 <= episode_id < len(starts):
            raise RuntimeError(
                f"episode {episode_id} is outside dataset {dataset_idx}'s episode table "
                f"(0..{len(starts) - 1})."
            )
        return int(starts[episode_id])

    def _episode_anchor(self) -> tuple[np.ndarray, np.ndarray]:
        """``(pose9, joint7)`` for the current sample's episode, from a cached parquet row."""
        key = self._last_anchor_key
        row = self._last_anchor_row
        if (
            key is None or row is None
        ):  # pragma: no cover - _fetch_sample always runs first
            raise RuntimeError("_episode_anchor called before _fetch_sample")
        cached = self._anchor_cache.get(key)
        if cached is not None:
            self._anchor_cache.move_to_end(key)
            return cached

        table = self._get_dataset(key[0]).hf_dataset
        anchor = droid_aligned_episode_anchor(table[row], self._state_features)

        self._anchor_cache[key] = anchor
        while len(self._anchor_cache) > _ANCHOR_CACHE_MAX:
            self._anchor_cache.popitem(last=False)
        return anchor

    # -- latched gripper channel ----------------------------------------------

    def _grip_intent_column(
        self, sample: dict[str, Any], grip: np.ndarray
    ) -> np.ndarray:
        """``[chunk_length + 1]`` ch 19: the latch label before the window, then rows 1..T."""
        self._check_window_alignment(sample)
        ds_idx, episode_id, row = self._last_window or (0, 0, 0)
        start, stop = self._episode_bounds(ds_idx, episode_id)
        entry = self._episode_latch(ds_idx, episode_id, start, stop)
        return grip_intent_window(entry, row - start, int(self._chunk_length))

    def _episode_bounds(self, ds_idx: int, episode_id: int) -> tuple[int, int]:
        starts = self._ep_starts.get(ds_idx)
        stops = self._ep_stops.get(ds_idx)
        if starts is None or stops is None or not 0 <= episode_id < len(starts):
            raise RuntimeError(
                f"no episode bounds for dataset {ds_idx} episode {episode_id}"
            )
        return int(starts[episode_id]), int(stops[episode_id])

    def _episode_latch(
        self, ds_idx: int, episode_id: int, start: int, stop: int
    ) -> _LatchEntry:
        key = (ds_idx, episode_id)
        hit = self._latch_cache.get(key)
        if hit is not None:
            self._latch_cache.move_to_end(key)
            return hit
        cols = read_latch_columns(self._get_dataset(ds_idx).hf_dataset, start, stop)
        length = stop - start
        entry = episode_latch(
            cols,
            f"episode {episode_id} of dataset {ds_idx}: rows [{start},{stop})",
            expected_length=length,
        )
        self._latch_frames += length
        self._latch_nan_frames += entry.n_nan
        if (
            self._latch_frames >= NAN_MIN_FRAMES
            and self._latch_nan_frames > NAN_MAX_FRAC * self._latch_frames
        ):
            raise ValueError(
                f"[grip-latch] {self._latch_nan_frames} of {self._latch_frames} gripper-velocity "
                f"frames are NaN (> {NAN_MAX_FRAC:.1%}); the latch would be built from missing data."
            )
        self._latch_cache[key] = entry
        while len(self._latch_cache) > _LATCH_CACHE_MAX:
            self._latch_cache.popitem(last=False)
        return entry

    def _check_window_alignment(self, sample: dict[str, Any]) -> None:
        """Check that the fetched window's gripper rows are the cached episode's rows."""
        if (
            self._last_window is None
        ):  # pragma: no cover - _fetch_sample always runs first
            raise RuntimeError("_check_window_alignment called before _fetch_sample")
        ds_idx, episode_id, row = self._last_window
        start, stop = self._episode_bounds(ds_idx, episode_id)
        chunk = int(self._chunk_length)
        n = chunk + 1
        f0 = row - start
        where = f"(dataset {ds_idx}, episode {episode_id}, row {row}, frame {f0})"
        if f0 < 0 or f0 + chunk > (stop - start) - 1:
            raise GripAlignmentError(
                f"window {where} does not fit episode [{start},{stop}) with {n} observation rows"
            )
        entry = self._episode_latch(ds_idx, episode_id, start, stop)
        win_a = np.asarray(sample[GRIP_CMD_FEATURE], dtype=np.float32).reshape(-1)[
            -chunk:
        ]
        win_s = np.asarray(sample[GRIP_STATE_FEATURE], dtype=np.float32).reshape(-1)[
            -n:
        ]
        if not _bitwise_equal(win_a, entry.a[f0 : f0 + chunk]):
            raise GripAlignmentError(
                f"command rows of window {where} do not match the cached episode"
            )
        if not _bitwise_equal(win_s, entry.s[f0 : f0 + n]):
            raise GripAlignmentError(
                f"closure rows of window {where} do not match the cached episode"
            )
        if FRAME_INDEX_FEATURE in sample and sample[FRAME_INDEX_FEATURE] is not None:
            if int(np.asarray(sample[FRAME_INDEX_FEATURE]).reshape(-1)[0]) != f0:
                raise GripAlignmentError(
                    f"frame_index of window {where} is {sample[FRAME_INDEX_FEATURE]}"
                )
        if GRIP_VEL_FEATURE in sample and sample[GRIP_VEL_FEATURE] is not None:
            v0 = np.asarray(sample[GRIP_VEL_FEATURE], dtype=np.float32).reshape(-1)[:1]
            if not _bitwise_equal(v0, entry.v[f0 : f0 + 1]):
                raise GripAlignmentError(
                    f"gripper velocity of window {where} does not match the cached episode"
                )
