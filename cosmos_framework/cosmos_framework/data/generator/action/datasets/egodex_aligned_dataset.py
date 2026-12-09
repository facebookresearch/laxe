# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""EgoDex in the aligned action layout: 48 shared channels + 11 native = **59**."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from cosmos_framework.data.generator.action.action_normalization import (
    load_action_stats as _load_stats_file,
    normalizer_stats_dir,
)
from cosmos_framework.data.generator.action.action_spec import (
    ActionSpec,
    build_action_spec,
    Pos,
    Rot,
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    ABS_LEFT_SLICE,
    ABS_RIGHT_SLICE,
    ALIGNED_DOMAIN,
    GripSignal,
    REL_HAND_LEFT_SLICE,
    REL_HAND_RIGHT_SLICE,
    REL_SLICE,
    relative_block,
    RelativeAnchor,
    shared_spec_blocks,
    SHARED_ACTION_DIM,
    action_valid,
    ACTION_BLOCK_BOUNDS,
)
from cosmos_framework.data.generator.action.datasets.egodex_ghost_mask import (
    CAMERA_SLICE as _BASE_CAMERA_SLICE,
    LEFT_SLICE as _BASE_LEFT_SLICE,
    RIGHT_SLICE as _BASE_RIGHT_SLICE,
)
from cosmos_framework.data.generator.action.datasets.egodex_lerobot_dataset import (
    _CAMERA_KEY,
    _EPISODE_CAMERA0,
    _FINGERTIP_KEYS,
    _PINCH_OPEN_M,
    _Subset,
    _WRIST_FRAME_ALIGNMENT,
    _WRIST_KEY,
    _yaw_about_up,
    _yaw_rotation,
    EgoDexLeRobotDataset,
    RAW_ACTION_DIM as _BASE_ACTION_DIM,
)
from cosmos_framework.data.generator.action.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.pose_utils import pose_abs_to_rel
from cosmos_framework.data.generator.action.tool_frames import (
    EGODEX_LEFT,
    EGODEX_RIGHT,
    GripCentre,
    HouseRotation,
    ROT_EGODEX_LEFT,
    ROT_EGODEX_RIGHT,
)
from scipy.spatial.transform import Rotation

logger: logging.Logger = logging.getLogger(__name__)

SIDES: tuple[str, str] = ("left", "right")

_ABS_SLICE: dict[str, slice] = {"left": ABS_LEFT_SLICE, "right": ABS_RIGHT_SLICE}
_REL_HAND_SLICE: dict[str, slice] = {
    "left": REL_HAND_LEFT_SLICE,
    "right": REL_HAND_RIGHT_SLICE,
}
_BASE_ABS_SLICE: dict[str, slice] = {"left": _BASE_LEFT_SLICE, "right": _BASE_RIGHT_SLICE}

EGODEX_NATIVE_DIM: int = 9
EGODEX_NATIVE_PINCH_DIM: int = 2
EGODEX_ALIGNED_DOMAIN: str = ALIGNED_DOMAIN["egodex"]
EGODEX_ACTION_DIM: int = (
    SHARED_ACTION_DIM + EGODEX_NATIVE_DIM + EGODEX_NATIVE_PINCH_DIM
)
NATIVE_CAMERA_SLICE: slice = slice(SHARED_ACTION_DIM, SHARED_ACTION_DIM + EGODEX_NATIVE_DIM)
NATIVE_PINCH: dict[str, int] = {
    side: NATIVE_CAMERA_SLICE.stop + i for i, side in enumerate(("left", "right"))
}
_GRIP_CHANNEL: dict[str, int] = {
    side: ACTION_BLOCK_BOUNDS[f"{side}_gripper"][0] for side in ("left", "right")
}

EPISODE_WRIST0: dict[str, str] = {side: f"_episode_wrist0_{side}" for side in SIDES}

EGODEX_TO_ROBOT_AXES: np.ndarray = np.array(
    [[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float32
)
_EGO_TO_ROBOT_ROWS: tuple[int, int, int] = (2, 0, 1)
_ROBOT_TO_EGO_ROWS: tuple[int, int, int] = (1, 2, 0)


_NORMALIZER_DIR = normalizer_stats_dir()


def _aligned_stats_path() -> Path:
    """Stats for the aligned layout (``egodex_aligned_stats.json``)."""
    return _NORMALIZER_DIR / "egodex_aligned_stats.json"


def egodex_aligned_components() -> list[Any]:
    """EgoDex's 59 aligned-layout channels as ``ActionSpec`` components, in channel order."""
    return [
        *shared_spec_blocks(),
        Pos(prefix="camera"),
        Rot("rot6d", prefix="camera"),
        GripSignal("native_pinch_m", prefix="left"),
        GripSignal("native_pinch_m", prefix="right"),
    ]


def egodex_pinch_aperture(rows: Mapping[str, np.ndarray], side: str) -> np.ndarray:
    """``[T]`` float32 thumb-tip to index-tip distance in metres, for rows 1.. of the window."""
    thumb = np.asarray(rows[_FINGERTIP_KEYS[side][0]]).astype(np.float32)[1:, :3, 3]
    index = np.asarray(rows[_FINGERTIP_KEYS[side][1]]).astype(np.float32)[1:, :3, 3]
    return np.linalg.norm(thumb - index, axis=-1).astype(np.float32)


def egodex_aligned_action_dim() -> int:
    """The aligned-layout width, summed over the spec so a literal cannot disagree with it."""
    return sum(c.dim for c in egodex_aligned_components())


def _house_tool(grip: GripCentre, house: HouseRotation) -> np.ndarray:
    """``[[M, d], [0, 1]]`` (float32): the aligned wrist -> the house tool frame (grip centre, grip-site axes)."""
    tool = np.eye(4, dtype=np.float32)
    tool[:3, :3] = house.array()
    tool[:3, 3] = grip.offset
    return tool


_GRIP_CENTRE_TOOL: dict[str, np.ndarray] = {
    "left": _house_tool(EGODEX_LEFT, ROT_EGODEX_LEFT),
    "right": _house_tool(EGODEX_RIGHT, ROT_EGODEX_RIGHT),
}


def egodex_wrist_block(block: np.ndarray, side: str) -> np.ndarray:
    """``[T, 10]`` aligned absolute block (grip centre) -> the same block for the WRIST, robot axes."""
    b = np.asarray(block, dtype=np.float64)
    tool = _GRIP_CENTRE_TOOL[side].astype(np.float64)
    m, d = tool[:3, :3], tool[:3, 3]
    rot = np.stack([b[:, 3:6], b[:, 6:9], np.cross(b[:, 3:6], b[:, 6:9])], axis=-1)
    out = b.copy()
    out[:, 0:3] = b[:, 0:3] - rot @ (m.T @ d)
    if not np.array_equal(m, np.eye(3)):
        aligned = rot @ m.T
        out[:, 3:6], out[:, 6:9] = aligned[:, :, 0], aligned[:, :, 1]
    return out


def _aligned_wrist(
    wrist_poses: np.ndarray,
    side: str,
    rot_anchor: np.ndarray,
    pos_anchor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``[N,4,4]`` raw ARKit wrist poses -> ``(pos[N,3], rot[N,3,3])`` in the anchored ROBOT axes."""
    poses = np.asarray(wrist_poses, dtype=np.float32)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"{side} wrist poses must be [N,4,4]; got {poses.shape}")
    aligned = poses @ _WRIST_FRAME_ALIGNMENT[side] @ _GRIP_CENTRE_TOOL[side]
    pos = (aligned[:, :3, 3] - pos_anchor) @ rot_anchor.T
    rot = rot_anchor @ aligned[:, :3, :3]
    return pos[:, _EGO_TO_ROBOT_ROWS], rot[:, _EGO_TO_ROBOT_ROWS, :]


def egodex_aligned_action_and_valid(
    rows: Mapping[str, np.ndarray],
    *,
    pose_convention: str = "backward_framewise",
) -> tuple[np.ndarray, np.ndarray]:
    """``(action[T, 59], action_valid[T, 59])`` from one window's pose columns."""
    camera = np.asarray(rows[_CAMERA_KEY], dtype=np.float32)
    if camera.ndim != 3 or camera.shape[1:] != (4, 4):
        raise ValueError(f"{_CAMERA_KEY} must be [T+1,4,4]; got {camera.shape}")
    n_rows = camera.shape[0] - 1
    if n_rows < 1:
        raise ValueError(
            f"a window of {camera.shape[0]} frame(s) yields {n_rows} action rows; the camera "
            "block is a framewise delta, so at least 2 frames are needed."
        )

    head0 = np.asarray(rows[_EPISODE_CAMERA0], dtype=np.float32).reshape(4, 4)
    rot_anchor = _yaw_rotation(-float(_yaw_about_up(head0[:3, :3])[0]))
    pos_anchor = head0[:3, 3]

    wrist = _aligned_wrist
    action = np.zeros((n_rows, EGODEX_ACTION_DIM), dtype=np.float32)
    hand: dict[str, np.ndarray] = {}
    anchor_hand: dict[str, np.ndarray] = {}
    for side in SIDES:
        pos, rot = wrist(
            np.asarray(rows[_WRIST_KEY[side]])[1:],
            side,
            rot_anchor,
            pos_anchor,
        )
        rot6d = np.concatenate([rot[:, :3, 0], rot[:, :3, 1]], axis=-1)
        grip = np.zeros((n_rows, 1), dtype=np.float32)
        action[:, NATIVE_PINCH[side]] = egodex_pinch_aperture(rows, side)
        action[:, _ABS_SLICE[side]] = np.concatenate([pos, rot6d, grip], axis=-1)
        hand[side] = pos
        hand[f"{side}_quat"] = Rotation.from_matrix(rot).as_quat()

        anchor_pos, anchor_rot = wrist(
            np.asarray(rows[EPISODE_WRIST0[side]]).reshape(1, 4, 4),
            side,
            rot_anchor,
            pos_anchor,
        )
        anchor_hand[side] = anchor_pos[0]
        anchor_hand[f"{side}_quat"] = Rotation.from_matrix(anchor_rot).as_quat()[0]

    rel = relative_block(
        n_rows,
        quat_order="xyzw",
        anchor=RelativeAnchor(
            left_pos=anchor_hand["left"],
            left_quat=anchor_hand["left_quat"],
            right_pos=anchor_hand["right"],
            right_quat=anchor_hand["right_quat"],
        ),
        left_pos=hand["left"],
        left_quat=hand["left_quat"],
        right_pos=hand["right"],
        right_quat=hand["right_quat"],
        left_joint=None,
        right_joint=None,
    )
    action[:, REL_SLICE] = rel.values

    action[:, NATIVE_CAMERA_SLICE] = pose_abs_to_rel(
        camera,
        rotation_format="rot6d",
        pose_convention=pose_convention,
    )

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=True,
        abs_right=True,
        native_valid=np.concatenate(
            [
                np.ones((n_rows, EGODEX_NATIVE_DIM), dtype=np.float32),
                np.full((n_rows, EGODEX_NATIVE_PINCH_DIM), 1.0, np.float32),
            ],
            axis=1,
        ),
    )
    for side in SIDES:
        valid[:, _GRIP_CHANNEL[side]] = 0.0
    if valid.shape != action.shape:
        raise RuntimeError(
            f"action_valid {valid.shape} does not match action {action.shape}"
        )
    return action, valid


class EgoDexAlignedDataset(EgoDexLeRobotDataset):
    """EgoDex emitting the 59-wide aligned action, Case A (``[chunk_length, 59]``)."""

    EMBODIMENT_TYPE: str = EGODEX_ALIGNED_DOMAIN

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        normalization = kwargs.get("action_normalization")
        if normalization is not None and not _aligned_stats_path().exists():
            raise FileNotFoundError(
                f"action_normalization={normalization!r} needs {_aligned_stats_path()}, which does not "
                "exist. Fit it with `python -m cosmos_framework.data.generator.action.stats_fit`."
            )
        kwargs.setdefault("action_normalization", None)
        self._pending_valid: np.ndarray | None = None
        self._ghost_mask: Any | None = None
        super().__init__(*args, **kwargs)
        expected = EGODEX_ALIGNED_DOMAIN
        if self._domain_name != expected or self._domain_id != get_domain_id(expected):
            raise RuntimeError(
                f"domain stamp is {self._domain_name!r}/{self._domain_id}, expected "
                f"{expected!r}/{get_domain_id(expected)}. The parent's constructor did not "
                "derive the domain from `EMBODIMENT_TYPE`."
            )
        self._emit_action_valid = True

    @classmethod
    def _stats_path(cls) -> Path:
        return _aligned_stats_path()

    def load_action_stats(self) -> dict[str, torch.Tensor]:  # type: ignore[override]
        """The aligned-layout stats file."""
        path = _aligned_stats_path()
        return {
            key: torch.from_numpy(value).float()
            for key, value in _load_stats_file(str(path)).items()
        }

    @property
    def action_dim(self) -> int:
        return EGODEX_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*egodex_aligned_components())

    def _window_rows(self, pos: int, start: int, stride: int) -> dict[str, np.ndarray]:
        """The parent's window, plus the EPISODE's first wrist poses."""
        out = super()._window_rows(pos, start, stride)
        data = self._load_file(
            int(self._ep_sub[pos]),
            int(self._ep_data_chunk[pos]),
            int(self._ep_data_file[pos]),
        )
        row0 = int(self._ep_row0[pos])
        for side in SIDES:
            out[EPISODE_WRIST0[side]] = data[_WRIST_KEY[side]][row0][None]
        return out

    def _build_raw_action(self, rows: dict[str, np.ndarray]) -> torch.Tensor:
        """``[chunk_length, 59]`` -- ABS left(10) + ABS right(10) + rel(28) + camera delta(9) + pinch(2)."""
        action, valid = egodex_aligned_action_and_valid(
            rows, pose_convention=self._pose_convention
        )
        if action.shape != (self._chunk_length, EGODEX_ACTION_DIM):
            raise ValueError(
                f"EgoDex aligned action should be "
                f"{(self._chunk_length, EGODEX_ACTION_DIM)}, got {action.shape}."
            )
        self._pending_valid = valid
        return torch.from_numpy(action).float()

    def _to_base_layout(self, action: torch.Tensor) -> torch.Tensor:
        """The action in the parent reader's ``[T, 29]`` layout (wrist poses, closures, camera delta)."""
        out = torch.zeros(
            (action.shape[0], _BASE_ACTION_DIM), dtype=action.dtype, device=action.device
        )
        back = list(_ROBOT_TO_EGO_ROWS)
        for side in SIDES:
            block = action[:, _ABS_SLICE[side]]

            block = torch.from_numpy(
                egodex_wrist_block(block.detach().cpu().numpy(), side)
            ).to(dtype=action.dtype, device=action.device)

            aperture = action[:, NATIVE_PINCH[side] : NATIVE_PINCH[side] + 1]

            closure = 1.0 - torch.clamp(aperture / _PINCH_OPEN_M, 0.0, 1.0)
            out[:, _BASE_ABS_SLICE[side]] = torch.cat(
                [
                    block[:, 0:3][:, back],
                    block[:, 3:6][:, back],
                    block[:, 6:9][:, back],
                    closure,
                ],
                dim=-1,
            )
        out[:, _BASE_CAMERA_SLICE] = action[:, NATIVE_CAMERA_SLICE]
        return out

    def _compute_idle_frames(self, action: torch.Tensor, min_streak: int = 3) -> int:
        """The parent's idle rule, applied to the action in the parent's 29-channel layout."""
        return super()._compute_idle_frames(self._to_base_layout(action), min_streak)

    def action_window(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``([chunk_length, 59], [chunk_length, 59])`` of window ``idx``, no video decoded."""
        pos, start, sub, stride, _rows, action = self._raw_window(int(idx))
        return action, self._action_valid(sub, pos, start, stride, action)

    def _ghost_hand_validity(
        self, sub: _Subset, pos: int, start: int, stride: int, length: int
    ) -> dict[str, np.ndarray] | None:
        """``side -> [length, 1]`` in ``{0.0, 1.0}``, or None when no ghost mask is attached."""
        if self._ghost_mask is None:
            return None
        split, root = sub.name.split("/", 1)
        self._check_ghost_mask_keying(split, root, pos)
        base_mask = self._ghost_mask.window_channel_validity(
            split,
            root,
            int(self._ep_episode[pos]),
            start=start + stride - 1,
            length=length,
            stride=stride,
        )
        return {
            side: base_mask[:, _BASE_ABS_SLICE[side].start : _BASE_ABS_SLICE[side].start + 1]
            for side in SIDES
        }

    def _check_ghost_mask_keying(self, split: str, root: str, pos: int) -> None:
        """Refuse a mask keyed to a different episode: its frame count must match this episode's."""
        episode = int(self._ep_episode[pos])
        frames = self._ghost_mask.episode_frames(split, root, episode)
        if frames is not None and frames != int(self._ep_length[pos]):
            raise ValueError(
                f"EgoDex ghost mask {split}/{root} episode {episode} covers {frames} source frames "
                f"but the episode has {int(self._ep_length[pos])}: the mask is keyed to another "
                "episode. Rebuild the masks with `dataset_tools/egodex_ghost_masks.py build`."
            )

    def _action_valid(
        self,
        sub: _Subset,
        pos: int,
        start: int,
        stride: int,
        action: torch.Tensor,
    ) -> torch.Tensor | None:
        """``[T, 59]``: the blank-channel mask, ANDed with the ghost-hand mask when there is one."""
        valid = self._pending_valid
        self._pending_valid = None
        if valid is None:
            raise RuntimeError(
                "no action_valid stashed for this sample. `_action_valid` was reached without a "
                "preceding `_build_raw_action`; emitting an all-ones default would unmask this "
                "member's permanently blank relative-arm block."
            )
        n_rows = int(action.shape[0])
        if valid.shape[1] != int(action.shape[1]):
            raise RuntimeError(
                f"stashed action_valid is {valid.shape[1]}-wide, action is {action.shape[1]}"
            )
        if valid.shape[0] < n_rows:
            raise RuntimeError(
                f"stashed action_valid has {valid.shape[0]} rows, action has {n_rows}"
            )
        valid = valid[:n_rows].copy()

        ghost = self._ghost_hand_validity(sub, pos, start, stride, n_rows)
        if ghost is not None:
            for side in SIDES:
                valid[:, _ABS_SLICE[side]] *= ghost[side]
                valid[:, _REL_HAND_SLICE[side]] *= ghost[side]
                valid[:, NATIVE_PINCH[side] : NATIVE_PINCH[side] + 1] *= ghost[side]
        return torch.from_numpy(valid)


__all__ = [
    "EGODEX_ACTION_DIM",
    "EGODEX_ALIGNED_DOMAIN",
    "EGODEX_TO_ROBOT_AXES",
    "EGODEX_NATIVE_DIM",
    "EGODEX_NATIVE_PINCH_DIM",
    "EgoDexAlignedDataset",
    "egodex_aligned_components",
    "egodex_pinch_aperture",
    "egodex_aligned_action_and_valid",
    "egodex_aligned_action_dim",
    "EPISODE_WRIST0",
    "SIDES",
]
