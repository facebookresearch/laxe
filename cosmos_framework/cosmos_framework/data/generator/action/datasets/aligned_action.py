# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The aligned action layout -- 48 shared channels, then per-dataset appends."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
from cosmos_framework.data.generator.action.action_normalization import (
    normalizer_stats_dir,
)
from cosmos_framework.data.generator.action.action_spec import (
    DimType,
    Gripper,
    Joint,
    Pos,
    Rot,
)
from scipy.spatial.transform import Rotation


QuatOrder = Literal["xyzw", "wxyz"]

_XYZW_W = 3

_SCIPY_QUAT_ORDER: QuatOrder = "xyzw"


@dataclass(frozen=True)
class RelPos:
    """3 channels of ANCHORED relative position, named ``..._pos_x/y/z``."""

    prefix: str = ""
    type: ClassVar[DimType] = DimType.JOINT

    @property
    def dim(self) -> int:
        return 3

    def names(self) -> list[str]:
        stem = self.prefix.rstrip("_")
        return [f"{stem}_pos_{c}" if stem else f"pos_{c}" for c in "xyz"]


@dataclass(frozen=True)
class RelQuat:
    """4 channels of relative rotation as a quaternion, named ``..._quat_x/y/z/w``."""

    prefix: str = ""
    type: ClassVar[DimType] = DimType.JOINT

    @property
    def dim(self) -> int:
        return 4

    def names(self) -> list[str]:
        stem = self.prefix.rstrip("_")
        return [f"{stem}_quat_{c}" if stem else f"quat_{c}" for c in "xyzw"]


@dataclass(frozen=True)
class GripSignal:
    """ONE native channel carrying an analogue or measured gripper signal, typed GRIPPER."""

    label: str
    prefix: str = ""
    type: ClassVar[DimType] = DimType.GRIPPER

    @property
    def dim(self) -> int:
        return 1

    def names(self) -> list[str]:
        return [f"{self.prefix}_{self.label}" if self.prefix else self.label]


_ACTION_BLOCK_WIDTHS: tuple[tuple[str, int], ...] = (
    ("left_pos", 3),
    ("left_rot", 6),
    ("left_gripper", 1),
    ("right_pos", 3),
    ("right_rot", 6),
    ("right_gripper", 1),
    ("left_rel_pos", 3),
    ("left_rel_quat", 4),
    ("right_rel_pos", 3),
    ("right_rel_quat", 4),
    ("left_rel_joint", 7),
    ("right_rel_joint", 7),
)

_N_ABS_BLOCKS = 6


def _bounds_from_widths(
    widths: tuple[tuple[str, int], ...],
) -> dict[str, tuple[int, int]]:
    """``label -> (start, stop)``, accumulated in channel order."""
    out: dict[str, tuple[int, int]] = {}
    start = 0
    for label, width in widths:
        out[label] = (start, start + width)
        start += width
    return out


ACTION_BLOCK_BOUNDS: dict[str, tuple[int, int]] = _bounds_from_widths(_ACTION_BLOCK_WIDTHS)

SHARED_ACTION_DIM: int = sum(width for _, width in _ACTION_BLOCK_WIDTHS)
ABS_DIM: int = sum(width for _, width in _ACTION_BLOCK_WIDTHS[:_N_ABS_BLOCKS])
REL_DIM: int = SHARED_ACTION_DIM - ABS_DIM

ABS_ARM_DIM: int = ACTION_BLOCK_BOUNDS["left_gripper"][1] - ACTION_BLOCK_BOUNDS["left_pos"][0]
if ABS_ARM_DIM != ACTION_BLOCK_BOUNDS["right_gripper"][1] - ACTION_BLOCK_BOUNDS["right_pos"][0]:
    raise AssertionError(
        "the two absolute arm blocks differ in width; every per-arm constant and slice in this "
        "module assumes they match"
    )
REL_HAND_DIM: int = (
    ACTION_BLOCK_BOUNDS["left_rel_quat"][1] - ACTION_BLOCK_BOUNDS["left_rel_pos"][0]
)
REL_JOINT_DIM: int = (
    ACTION_BLOCK_BOUNDS["left_rel_joint"][1] - ACTION_BLOCK_BOUNDS["left_rel_joint"][0]
)


def _span(first: str, last: str) -> slice:
    """The slice covering ``first``'s start through ``last``'s stop."""
    return slice(ACTION_BLOCK_BOUNDS[first][0], ACTION_BLOCK_BOUNDS[last][1])


ABS_LEFT_SLICE: slice = _span("left_pos", "left_gripper")
ABS_RIGHT_SLICE: slice = _span("right_pos", "right_gripper")
GRIP_RIGHT_IDX: int = ACTION_BLOCK_BOUNDS["right_gripper"][0]
REL_HAND_LEFT_SLICE: slice = _span("left_rel_pos", "left_rel_quat")
REL_HAND_RIGHT_SLICE: slice = _span("right_rel_pos", "right_rel_quat")
REL_ARM_LEFT_SLICE: slice = _span("left_rel_joint", "left_rel_joint")
REL_ARM_RIGHT_SLICE: slice = _span("right_rel_joint", "right_rel_joint")
JOINT_RIGHT_SLICE: slice = REL_ARM_RIGHT_SLICE

ABS_SLICE: slice = _span("left_pos", "right_gripper")
REL_SLICE: slice = _span("left_rel_pos", "right_rel_joint")
NATIVE_SLICE: slice = slice(SHARED_ACTION_DIM, None)

_REL_BASE = ACTION_BLOCK_BOUNDS["left_rel_pos"][0]
REL_LOCAL_HAND_LEFT: slice = slice(
    REL_HAND_LEFT_SLICE.start - _REL_BASE, REL_HAND_LEFT_SLICE.stop - _REL_BASE
)
REL_LOCAL_HAND_RIGHT: slice = slice(
    REL_HAND_RIGHT_SLICE.start - _REL_BASE, REL_HAND_RIGHT_SLICE.stop - _REL_BASE
)
REL_LOCAL_ARM_LEFT: slice = slice(
    REL_ARM_LEFT_SLICE.start - _REL_BASE, REL_ARM_LEFT_SLICE.stop - _REL_BASE
)
REL_LOCAL_ARM_RIGHT: slice = slice(
    REL_ARM_RIGHT_SLICE.start - _REL_BASE, REL_ARM_RIGHT_SLICE.stop - _REL_BASE
)


def shared_spec_blocks() -> list[Any]:
    """The 48 shared channels as ``ActionSpec`` components, **LEFT FIRST**."""
    return [
        Pos(prefix="left"),
        Rot("rot6d", prefix="left"),
        Gripper(prefix="left"),
        Pos(prefix="right"),
        Rot("rot6d", prefix="right"),
        Gripper(prefix="right"),
        RelPos(prefix="left_rel"),
        RelQuat(prefix="left_rel"),
        RelPos(prefix="right_rel"),
        RelQuat(prefix="right_rel"),
        Joint(n=REL_JOINT_DIM, label="joint", prefix="left_rel"),
        Joint(n=REL_JOINT_DIM, label="joint", prefix="right_rel"),
    ]


@dataclass(frozen=True)
class RelativeBlock:
    """What :func:`relative_block` returns."""

    values: np.ndarray
    valid: np.ndarray
    left_joint_overflow: np.ndarray | None = None
    right_joint_overflow: np.ndarray | None = None


@dataclass(frozen=True)
class RelativeAnchor:
    """The single pose ``[20:48]`` is measured FROM -- ONE row per stream, not a sequence."""

    left_pos: Any | None = None
    left_quat: Any | None = None
    right_pos: Any | None = None
    right_quat: Any | None = None
    left_joint: Any | None = None
    right_joint: Any | None = None


FIRST_ROW: str = "first_row"

AnchorSpec = str | RelativeAnchor


def _as_f64(array: Any, name: str, n_rows: int, width: int) -> np.ndarray:
    """Validate and widen to float64."""
    values = np.asarray(array, dtype=np.float64)
    if values.shape != (n_rows, width):
        raise ValueError(
            f"{name} must have shape ({n_rows}, {width}); got {values.shape}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contains non-finite values")
    return values


def _to_scipy_xyzw(quat: np.ndarray, quat_order: QuatOrder, name: str) -> np.ndarray:
    """Reorder ``quat`` into scipy's xyzw, and refuse a zero-norm row by index."""
    if quat_order == "wxyz":
        quat = quat[:, [1, 2, 3, 0]]
    elif quat_order != "xyzw":
        raise ValueError(f"quat_order must be 'xyzw' or 'wxyz'; got {quat_order!r}")
    norms = np.linalg.norm(quat, axis=1)
    bad = np.flatnonzero(norms < 1e-6)
    if bad.size:
        raise ValueError(
            f"{name} has {bad.size} zero-norm quaternion row(s) at index "
            f"{bad[:8].tolist()}{'...' if bad.size > 8 else ''}. A blank hand must be passed as "
            "None, not as rows of zeros -- zeros are what this function WRITES for a blank hand, "
            "never what it accepts."
        )
    return quat


def _relative_hand(
    pos: np.ndarray,
    quat_xyzw: np.ndarray,
    anchor_pos: np.ndarray,
    anchor_quat_xyzw: np.ndarray,
) -> np.ndarray:
    """``[T, 7]`` = ``dxyz(3)`` then sign-canonicalised ``dquat(4)`` in xyzw."""
    dxyz = pos - anchor_pos[None, :]

    anchor = Rotation.from_quat(anchor_quat_xyzw)
    dquat = (anchor.inv() * Rotation.from_quat(quat_xyzw)).as_quat()

    sign = np.where(dquat[:, _XYZW_W : _XYZW_W + 1] >= 0.0, 1.0, -1.0)
    dquat = dquat * sign
    return np.concatenate([dxyz, dquat], axis=1).astype(np.float32)


def _relative_joint(
    joint: np.ndarray,
    anchor_joint: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """``(values[T,7], valid[T,7], overflow[T,J-7] | None)`` from ``[T, J]`` joint positions."""
    diff = (joint - anchor_joint[None, :]).astype(np.float32)
    n_rows, n_joints = diff.shape
    kept = min(n_joints, REL_JOINT_DIM)

    values = np.zeros((n_rows, REL_JOINT_DIM), dtype=np.float32)
    values[:, :kept] = diff[:, :kept]
    valid = np.zeros((n_rows, REL_JOINT_DIM), dtype=np.float32)
    valid[:, :kept] = 1.0

    overflow = diff[:, REL_JOINT_DIM:] if n_joints > REL_JOINT_DIM else None
    return values, valid, overflow


def _anchor_row(
    anchor: AnchorSpec, field: str, window: np.ndarray, width: int
) -> np.ndarray:
    """The single anchor row for one stream, as float64 of shape ``(width,)``."""
    if isinstance(anchor, str):
        return window[0]
    value = getattr(anchor, field)
    if value is None:
        raise ValueError(
            f"anchor is a RelativeAnchor but its {field!r} is None while the window supplies that "
            "stream. Give the episode's first aligned value, or pass FIRST_ROW to anchor on the "
            "window -- silently falling back would mix two anchor scopes in one action vector."
        )
    row = np.asarray(value, dtype=np.float64).reshape(-1)
    if row.shape != (width,):
        raise ValueError(
            f"anchor.{field} must have shape ({width},) to match the window; got {row.shape}"
        )
    if not np.all(np.isfinite(row)):
        raise ValueError(f"anchor.{field} contains non-finite values")
    return row


def relative_block(
    n_rows: int,
    *,
    quat_order: QuatOrder,
    anchor: AnchorSpec,
    left_pos: Any | None = None,
    left_quat: Any | None = None,
    right_pos: Any | None = None,
    right_quat: Any | None = None,
    left_joint: Any | None = None,
    right_joint: Any | None = None,
) -> RelativeBlock:
    """Build channels ``[20:48]`` -- the one block every dataset fills."""
    if n_rows < 1:
        raise ValueError(f"n_rows must be >= 1; got {n_rows}")
    if isinstance(anchor, str) and anchor != FIRST_ROW:
        raise ValueError(
            f"anchor must be a RelativeAnchor or {FIRST_ROW!r}; got {anchor!r}"
        )
    if not isinstance(anchor, (str, RelativeAnchor)):
        raise ValueError(
            f"anchor must be a RelativeAnchor or {FIRST_ROW!r}; got {type(anchor).__name__}"
        )

    values = np.zeros((n_rows, REL_DIM), dtype=np.float32)
    valid = np.zeros((n_rows, REL_DIM), dtype=np.float32)

    hands = (
        ("left", left_pos, left_quat, REL_LOCAL_HAND_LEFT),
        ("right", right_pos, right_quat, REL_LOCAL_HAND_RIGHT),
    )
    for side, pos, quat, dst in hands:
        if (pos is None) != (quat is None):
            raise ValueError(
                f"{side}: pos and quat must be given together or both omitted "
                f"(pos is {'set' if pos is not None else 'None'}, "
                f"quat is {'set' if quat is not None else 'None'}). Half a hand would write an "
                "identity dquat, which reads as 'this hand did not rotate'."
            )
        if pos is None:
            continue
        pos_f = _as_f64(pos, f"{side}_pos", n_rows, 3)
        quat_f = _to_scipy_xyzw(
            _as_f64(quat, f"{side}_quat", n_rows, 4), quat_order, f"{side}_quat"
        )
        anchor_pos = _anchor_row(anchor, f"{side}_pos", pos_f, 3)
        anchor_quat = _to_scipy_xyzw(
            _anchor_row(anchor, f"{side}_quat", quat_f, 4)[None, :],
            _SCIPY_QUAT_ORDER if isinstance(anchor, str) else quat_order,
            f"{side}_quat anchor",
        )[0]
        values[:, dst] = _relative_hand(pos_f, quat_f, anchor_pos, anchor_quat)
        valid[:, dst] = 1.0

    arms = (
        ("left", left_joint, REL_LOCAL_ARM_LEFT),
        ("right", right_joint, REL_LOCAL_ARM_RIGHT),
    )
    overflow: dict[str, np.ndarray | None] = {"left": None, "right": None}
    for side, joint, dst in arms:
        if joint is None:
            continue
        joint_arr = np.asarray(joint, dtype=np.float64)
        if (
            joint_arr.ndim != 2
            or joint_arr.shape[0] != n_rows
            or joint_arr.shape[1] < 1
        ):
            raise ValueError(
                f"{side}_joint must have shape ({n_rows}, J>=1); got {joint_arr.shape}"
            )
        if not np.all(np.isfinite(joint_arr)):
            raise ValueError(f"{side}_joint contains non-finite values")
        anchor_joint = _anchor_row(
            anchor, f"{side}_joint", joint_arr, joint_arr.shape[1]
        )
        joint_values, joint_valid, joint_overflow = _relative_joint(
            joint_arr, anchor_joint
        )
        values[:, dst] = joint_values
        valid[:, dst] = joint_valid
        overflow[side] = joint_overflow

    return RelativeBlock(
        values=values,
        valid=valid,
        left_joint_overflow=overflow["left"],
        right_joint_overflow=overflow["right"],
    )


def action_valid(
    *,
    rel_valid: np.ndarray,
    abs_left: bool,
    abs_right: bool,
    native_valid: np.ndarray | bool = True,
) -> np.ndarray:
    """The ``[T, D]`` ``action_valid`` mask for one sample, in ``{0.0, 1.0}``."""
    rel = np.asarray(rel_valid, dtype=np.float32)
    if rel.ndim != 2 or rel.shape[1] != REL_DIM:
        raise ValueError(f"rel_valid must have shape (T, {REL_DIM}); got {rel.shape}")
    n_rows = rel.shape[0]

    if isinstance(native_valid, bool):
        native = np.full((n_rows, 0), float(native_valid), dtype=np.float32)
    else:
        native = np.asarray(native_valid, dtype=np.float32)
        if native.ndim != 2 or native.shape[0] != n_rows:
            raise ValueError(
                f"native_valid must have shape ({n_rows}, D_native); got {native.shape}"
            )

    out = np.zeros((n_rows, SHARED_ACTION_DIM + native.shape[1]), dtype=np.float32)
    out[:, ABS_LEFT_SLICE] = float(abs_left)
    out[:, ABS_RIGHT_SLICE] = float(abs_right)
    out[:, REL_SLICE] = rel
    if native.shape[1]:
        out[:, SHARED_ACTION_DIM:] = native
    return out


_ARM_SHARED_SLICES: dict[str, tuple[slice, ...]] = {
    "left": (ABS_LEFT_SLICE, REL_HAND_LEFT_SLICE, REL_ARM_LEFT_SLICE),
    "right": (ABS_RIGHT_SLICE, REL_HAND_RIGHT_SLICE, REL_ARM_RIGHT_SLICE),
}


def blank_unobserved_arm(
    valid: np.ndarray,
    side: str,
    *,
    native: slice | tuple[slice, ...] | None = None,
) -> np.ndarray:
    """Zero every ``action_valid`` channel of ONE arm."""
    if side not in _ARM_SHARED_SLICES:
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    arr = np.array(valid, dtype=np.float32, copy=True)
    if arr.ndim != 2 or arr.shape[1] < SHARED_ACTION_DIM:
        raise ValueError(
            f"valid must be [T, D] with D >= {SHARED_ACTION_DIM}; got {arr.shape}"
        )
    for sl in _ARM_SHARED_SLICES[side]:
        arr[:, sl] = 0.0
    spans = (
        () if native is None else (native if isinstance(native, tuple) else (native,))
    )
    for span in spans:
        lo = span.start if span.start is not None else 0
        if lo < SHARED_ACTION_DIM:
            raise ValueError(
                f"native slice {span} starts inside the shared block (< {SHARED_ACTION_DIM}); it "
                "must address the member's native tail in ABSOLUTE channel indices."
            )
        arr[:, span] = 0.0
    return arr


_POSE_PART_LABELS: dict[str, tuple[str, str]] = {
    "pos": ("{side}_pos", "{side}_rel_pos"),
    "rot": ("{side}_rot", "{side}_rel_quat"),
}


def blank_pose_channels(
    values: np.ndarray,
    valid: np.ndarray,
    *,
    sides: Sequence[str],
    parts: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Write 0.0 into, and mask, the named pose sub-blocks of the named arms."""
    out_values = np.array(values, copy=True)
    out_valid = np.array(valid, dtype=np.float32, copy=True)
    for side in sides:
        if side not in _ARM_SHARED_SLICES:
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        for part in parts:
            if part not in _POSE_PART_LABELS:
                raise ValueError(
                    f"part must be one of {tuple(_POSE_PART_LABELS)}, got {part!r}"
                )
            for label in _POSE_PART_LABELS[part]:
                lo, hi = ACTION_BLOCK_BOUNDS[label.format(side=side)]
                out_values[:, lo:hi] = 0.0
                out_valid[:, lo:hi] = 0.0
    return out_values, out_valid


def aligned_stats_path(name: str) -> Path:
    """``$LAXE_ACTION_STATS_DIR/<name>_aligned_stats.json``: one dataset's fitted stats file."""
    return normalizer_stats_dir() / f"{name}_aligned_stats.json"


def action_blocks(components: Sequence[Any]) -> list[tuple[str, int, int]]:
    """``[(label, start, stop)]``, one entry per spec component, in channel order."""
    out: list[tuple[str, int, int]] = []
    start = 0
    for c in components:
        names = c.names()
        if not names:
            continue
        label = names[0].rsplit("_", 1)[0] if len(names) > 1 else names[0]
        out.append((label, start, start + len(names)))
        start += len(names)
    return out


def grip_channel(measured_row0: float, command: np.ndarray, n: int) -> np.ndarray:
    """A gripper channel: the measured state at row 0, then the commands of rows 1..n-1."""
    cmd = np.asarray(command, dtype=np.float64).reshape(-1)
    return np.concatenate([[float(measured_row0)], cmd])[:n]


ALIGNED_DOMAIN: dict[str, str] = {
    "droid": "droid_aligned",
    "robocasa365": "robocasa365_aligned",
    "human2robot": "human2robot_aligned",
    "robotwin": "robotwin_aligned",
    "egodex": "egodex_aligned",
}

ALIGNED_WIDTH: dict[str, int] = {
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
}


__all__ = [
    "ABS_ARM_DIM",
    "ABS_DIM",
    "ABS_LEFT_SLICE",
    "ABS_RIGHT_SLICE",
    "GRIP_RIGHT_IDX",
    "JOINT_RIGHT_SLICE",
    "ABS_SLICE",
    "ALIGNED_DOMAIN",
    "ALIGNED_WIDTH",
    "action_blocks",
    "aligned_stats_path",
    "AnchorSpec",
    "FIRST_ROW",
    "grip_channel",
    "GripSignal",
    "NATIVE_SLICE",
    "QuatOrder",
    "REL_ARM_LEFT_SLICE",
    "REL_ARM_RIGHT_SLICE",
    "REL_DIM",
    "REL_HAND_DIM",
    "REL_HAND_LEFT_SLICE",
    "REL_HAND_RIGHT_SLICE",
    "REL_JOINT_DIM",
    "REL_LOCAL_ARM_LEFT",
    "REL_LOCAL_ARM_RIGHT",
    "REL_LOCAL_HAND_LEFT",
    "REL_LOCAL_HAND_RIGHT",
    "REL_SLICE",
    "RelPos",
    "RelQuat",
    "RelativeAnchor",
    "RelativeBlock",
    "SHARED_ACTION_DIM",
    "ACTION_BLOCK_BOUNDS",
    "blank_pose_channels",
    "blank_unobserved_arm",
    "relative_block",
    "shared_spec_blocks",
    "action_valid",
]
