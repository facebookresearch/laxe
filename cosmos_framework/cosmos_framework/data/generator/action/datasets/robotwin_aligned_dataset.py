# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboTwin 2.0 (``lerobot/robotwin_unified``) in the aligned action layout, width 62."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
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
    ABS_SLICE,
    ALIGNED_DOMAIN,
    blank_unobserved_arm,
    NATIVE_SLICE,
    REL_DIM,
    REL_SLICE,
    relative_block,
    RelativeAnchor,
    RelativeBlock,
    shared_spec_blocks,
    SHARED_ACTION_DIM,
    action_valid,
)
from cosmos_framework.data.generator.action.datasets.aligned_gripper import (
    Direction,
    episode_intent,
    EpisodeIntentCache,
    intent_at,
)
from cosmos_framework.data.generator.action.datasets.robotwin_lerobot_dataset import (
    CAM_LEFT_WRIST,
    CAM_RIGHT_WRIST,
    NATIVE_JOINT_DIM,
    RoboTwinLeRobotDataset,
    SHARED_DIM_PER_ARM,
)
from cosmos_framework.data.generator.action.robotwin_fk import (
    fk_link6,
    fk_shared_block,
    N_ARM_JOINTS,
    urdf_path,
)
from cosmos_framework.data.generator.action.tool_frames import (
    ARX_ALOHA_AGILEX,
    ROT_ARX_LINK6,
    to_grip_centre,
    to_house_rotation,
)
from scipy.spatial.transform import Rotation

logger: logging.Logger = logging.getLogger(__name__)

MEMBER_NAME = "robotwin"
ALIGNED_DOMAIN_NAME: str = ALIGNED_DOMAIN[MEMBER_NAME]

ROBOTWIN_ACTION_DIM: int = SHARED_ACTION_DIM + NATIVE_JOINT_DIM

_FK_RIGHT: slice = slice(0, SHARED_DIM_PER_ARM)
_FK_LEFT: slice = slice(SHARED_DIM_PER_ARM, 2 * SHARED_DIM_PER_ARM)

NATIVE_LEFT_ARM: slice = slice(0, N_ARM_JOINTS)
NATIVE_LEFT_GRIPPER: int = N_ARM_JOINTS
NATIVE_RIGHT_ARM: slice = slice(N_ARM_JOINTS + 1, 2 * N_ARM_JOINTS + 1)
NATIVE_RIGHT_GRIPPER: int = 2 * N_ARM_JOINTS + 1

_WRIST_HIDES_ARM: dict[str, str] = {
    CAM_LEFT_WRIST: "right",
    CAM_RIGHT_WRIST: "left",
}

_NATIVE_ARM: dict[str, slice] = {
    "left": slice(SHARED_ACTION_DIM, SHARED_ACTION_DIM + N_ARM_JOINTS + 1),
    "right": slice(SHARED_ACTION_DIM + N_ARM_JOINTS + 1, SHARED_ACTION_DIM + NATIVE_JOINT_DIM),
}

GRIP_INTENT_RULE: Direction = Direction(eps=1e-3)
GRIP_INIT_CLOSURE: float = 0.5
GRIP_CHANNELS: tuple[int, int] = (ABS_LEFT_SLICE.stop - 1, ABS_RIGHT_SLICE.stop - 1)


def robotwin_episode_grip_intent(
    action14: np.ndarray, state0: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``([L, 2] int8 intent, [2] init)`` for ONE episode, LEFT then RIGHT."""
    act = np.asarray(action14, dtype=np.float64)
    st0 = np.asarray(state0, dtype=np.float64).reshape(-1)
    cols = (NATIVE_LEFT_GRIPPER, NATIVE_RIGHT_GRIPPER)
    init = np.asarray([1.0 - st0[c] >= GRIP_INIT_CLOSURE for c in cols], dtype=bool)
    out = np.stack(
        [
            episode_intent(
                1.0 - act[:, c], GRIP_INTENT_RULE, init=bool(i), x_prev=1.0 - st0[c]
            )
            for c, i in zip(cols, init)
        ],
        axis=1,
    )
    return out, init


_QUAT_ORDER = "xyzw"


def robotwin_aligned_components() -> list[Any]:
    """RoboTwin's 62 aligned-layout channels as ``ActionSpec`` components, in channel order."""
    return [
        *shared_spec_blocks(),
        Joint(n=N_ARM_JOINTS, label="arm_joint", prefix="left_native"),
        Gripper(prefix="left_native"),
        Joint(n=N_ARM_JOINTS, label="arm_joint", prefix="right_native"),
        Gripper(prefix="right_native"),
    ]


def _robotwin_house_poses(
    native: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``[T,14]`` joints -> ``{side: (pos[T,3], R_house[T,3,3])}`` in the FOOTPRINT frame."""
    joints = np.asarray(native, dtype=np.float64)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for side, arm in (("l", NATIVE_LEFT_ARM), ("r", NATIVE_RIGHT_ARM)):
        mats = fk_link6(side, joints[:, arm])
        pos = to_grip_centre(mats[:, :3, 3], mats[:, :3, :3], ARX_ALOHA_AGILEX)
        out[side] = (pos, to_house_rotation(mats[:, :3, :3], ROT_ARX_LINK6))
    return out


def robotwin_fk_poses(native: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``[T,14]`` joints -> ``{side: (pos[T,3] metres, quat_xyzw[T,4])}`` in the FOOTPRINT frame."""
    return {
        side: (pos, Rotation.from_matrix(rot).as_quat())
        for side, (pos, rot) in _robotwin_house_poses(native).items()
    }


def robotwin_abs_block(
    native: np.ndarray,
    grip_intent: np.ndarray | None = None,
    last_gripper_cmd: np.ndarray | None = None,
) -> np.ndarray:
    """``[T,14]`` joints -> ``[T,20]`` absolute block, **LEFT FIRST**."""
    fk = fk_shared_block(native)
    out = np.empty_like(fk)
    out[:, ABS_LEFT_SLICE] = fk[:, _FK_LEFT]
    out[:, ABS_RIGHT_SLICE] = fk[:, _FK_RIGHT]
    poses = _robotwin_house_poses(native)
    for side, block in (("l", ABS_LEFT_SLICE), ("r", ABS_RIGHT_SLICE)):
        pos, rot = poses[side]
        out[:, block.start : block.start + 3] = pos
        out[:, block.start + 3 : block.start + 6] = rot[:, :, 0]
        out[:, block.start + 6 : block.start + 9] = rot[:, :, 1]
    if grip_intent is None:
        grip = (out[:, list(GRIP_CHANNELS)] >= GRIP_INIT_CLOSURE).astype(out.dtype)
    else:
        grip = np.asarray(grip_intent, dtype=out.dtype).reshape(out.shape[0], 2)
    out[:, list(GRIP_CHANNELS)] = grip
    if last_gripper_cmd is not None:
        last = np.asarray(last_gripper_cmd, dtype=np.float64).reshape(2)
        out[0, list(GRIP_CHANNELS)] = (last >= 0.5).astype(out.dtype)
    return out


class RoboTwinAlignedDataset(RoboTwinLeRobotDataset):
    """``lerobot/robotwin_unified`` windows, 62-D aligned action plus 1-3 camera views."""

    def __init__(
        self,
        root: str,
        *,
        emit_action_valid: bool = True,
        label_fps: float | None = None,
        **kwargs: Any,
    ) -> None:
        """Every argument except ``emit_action_valid`` / ``label_fps`` goes to the parent reader."""
        self._mask_unobserved_arm = bool(kwargs.pop("mask_unobserved_arm", True))
        self._label_fps: float | None = None if label_fps is None else float(label_fps)
        urdf_path()
        super().__init__(root, **kwargs)
        self._emit_action_valid = bool(emit_action_valid)
        self._rel_valid_row: np.ndarray = self._probe_rel_valid_row()
        logger.info(
            "RoboTwin aligned: domain=%s id=%d width=%d emit_action_valid=%s",
            self._domain_name,
            self._domain_id,
            self.action_dim,
            self._emit_action_valid,
        )

    def _compute_idle_frames(self, action: torch.Tensor) -> int:
        """The base thresholds (per second, divided by the rate) at ``label_fps`` when it is set."""
        label = getattr(self, "_label_fps", None)
        if label is None:
            return super()._compute_idle_frames(action)
        stride_fps = self._fps
        self._fps = label
        try:
            return super()._compute_idle_frames(action)
        finally:
            self._fps = stride_fps

    @property
    def action_dim(self) -> int:
        return ROBOTWIN_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*robotwin_aligned_components())

    @classmethod
    def _stats_path(cls) -> Path:
        """This member's own aligned-layout stats file."""
        return normalizer_stats_dir() / "robotwin_aligned_stats.json"

    def _episode_start_row(self, row0: int) -> int:
        """Absolute row of the EPISODE's first frame, for the window starting at ``row0``."""
        slot = int(np.searchsorted(self._ep_starts, int(row0), side="right")) - 1
        if slot < 0:
            raise IndexError(
                f"row {row0} precedes the first kept episode start "
                f"{int(self._ep_starts[0])}; the window index and the episode index disagree."
            )
        start = int(self._ep_starts[slot])
        if int(self._row_episode[start]) != int(self._row_episode[row0]):
            raise ValueError(
                f"episode anchor lookup landed on row {start} (episode "
                f"{int(self._row_episode[start])}) for window row {row0} (episode "
                f"{int(self._row_episode[row0])}). The relative block would be anchored on a "
                "different episode."
            )
        return start

    def _episode_grip_intent(self, ep_start: int) -> tuple[np.ndarray, np.ndarray]:
        """The episode's ``([L, 2] intent, [2] init)``, cached per worker."""

        def build() -> tuple[np.ndarray, np.ndarray]:
            ep = int(self._row_episode[ep_start])
            stop = int(np.searchsorted(self._row_episode, ep, side="right"))
            return robotwin_episode_grip_intent(
                self._row_action[ep_start:stop], self._row_state[ep_start]
            )

        cache = getattr(self, "_grip_cache", None)
        if cache is None:
            cache = self._grip_cache = EpisodeIntentCache()
        return cache.get(int(ep_start), build)

    def _window_grip_intent(self, row0: int, ep_start: int) -> np.ndarray:
        """``[chunk_length + 1, 2]``: row 0 at ``row0 - 1``, row k at ``row0 + k*s - 1``."""
        c, init = self._episode_grip_intent(ep_start)
        f0 = int(row0) - int(ep_start)
        frames = [f0 - 1] + [
            f0 + k * self._frame_stride - 1 for k in range(1, self._chunk_length + 1)
        ]
        return np.stack(
            [intent_at(c[:, a], frames, init=bool(init[a])) for a in (0, 1)], axis=1
        )

    def _relative(self, native: np.ndarray, anchor_native: np.ndarray) -> RelativeBlock:
        """Channels ``[20:48]`` for one window, anchored on the EPISODE's first aligned pose."""
        anchor_row = np.asarray(anchor_native, dtype=np.float64).reshape(1, -1)
        window = np.asarray(native, dtype=np.float64)
        poses = robotwin_fk_poses(np.concatenate([anchor_row, window], axis=0))
        (left_pos, left_quat), (right_pos, right_quat) = poses["l"], poses["r"]
        return relative_block(
            window.shape[0],
            quat_order=_QUAT_ORDER,
            anchor=RelativeAnchor(
                left_pos=left_pos[0],
                left_quat=left_quat[0],
                right_pos=right_pos[0],
                right_quat=right_quat[0],
                left_joint=anchor_row[0, NATIVE_LEFT_ARM],
                right_joint=anchor_row[0, NATIVE_RIGHT_ARM],
            ),
            left_pos=left_pos[1:],
            left_quat=left_quat[1:],
            right_pos=right_pos[1:],
            right_quat=right_quat[1:],
            left_joint=window[:, NATIVE_LEFT_ARM],
            right_joint=window[:, NATIVE_RIGHT_ARM],
        )

    def _probe_rel_valid_row(self) -> np.ndarray:
        """The ``[28]`` per-channel validity of ``[20:48]``, taken from ``relative_block`` itself."""
        probe = np.zeros((1, NATIVE_JOINT_DIM), dtype=np.float64)
        return self._relative(probe, probe[0]).valid[0].copy()

    def _build_action(self, row0: int) -> torch.Tensor:
        """``[chunk_length + 1, 62]`` -- Case B, row 0 is the MEASURED state."""
        n = self._chunk_length
        s = self._frame_stride
        native = np.empty((n + 1, NATIVE_JOINT_DIM), dtype=np.float32)
        native[0] = self._row_state[row0]
        native[1:] = self._row_action[row0 + s - 1 : row0 + n * s : s]
        native64 = native.astype(np.float64)

        ep_start = self._episode_start_row(row0)
        anchor = self._row_state[ep_start]
        rel = self._relative(native64, anchor)
        if rel.left_joint_overflow is not None or rel.right_joint_overflow is not None:
            raise ValueError(
                "relative_block returned joint overflow for a 6-DoF arm, so this arm now has more "
                "than the shared block's joints and the surplus must be appended natively."
            )
        expected = np.broadcast_to(self._rel_valid_row, rel.valid.shape)
        if not np.array_equal(rel.valid, expected):
            raise ValueError(
                "the relative block's per-channel validity changed between samples; the cached "
                "action_valid template would describe channels the values did not fill."
            )

        out = np.empty((n + 1, ROBOTWIN_ACTION_DIM), dtype=np.float32)
        out[:, ABS_SLICE] = robotwin_abs_block(
            native64, grip_intent=self._window_grip_intent(row0, ep_start)
        )
        out[:, REL_SLICE] = rel.values
        out[:, NATIVE_SLICE] = native
        return torch.from_numpy(out).float()

    def _action_valid(
        self, n_rows: int, kept_keys: Sequence[str] | None = None
    ) -> torch.Tensor:
        """``[n_rows, 62]`` in ``{0,1}``: everything filled except the two joint pads."""
        valid = action_valid(
            rel_valid=np.broadcast_to(self._rel_valid_row, (n_rows, REL_DIM)),
            abs_left=True,
            abs_right=True,
            native_valid=np.ones((n_rows, NATIVE_JOINT_DIM), dtype=np.float32),
        )
        blanked = self._unobserved_arm(kept_keys)
        if blanked is not None:
            valid = blank_unobserved_arm(valid, blanked, native=_NATIVE_ARM[blanked])
        return torch.from_numpy(valid).float()

    def action_window(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``([chunk_length + 1, 62], [chunk_length + 1, 62])`` -- the ACTION-ONLY path."""
        episode_idx, row0, offset = self._resolve_index(int(idx))
        action = self._build_action(row0)
        kept = self._kept_keys(self._draw_views(episode_idx, offset))
        return action, self._action_valid(int(action.shape[0]), kept)

    def _unobserved_arm(self, kept_keys: Sequence[str] | None = None) -> str | None:
        """The arm this draw cannot see, or None."""
        if not self._mask_unobserved_arm:
            return None
        kept = (
            getattr(self, "_last_kept_keys", None) if kept_keys is None else kept_keys
        )
        if not kept or len(kept) != 1:
            return None
        return _WRIST_HIDES_ARM.get(kept[0])

    def _build_result(
        self,
        *,
        mode: str,
        video: torch.Tensor,
        action: torch.Tensor,
        ai_caption: str,
        **extras: Any,
    ) -> dict[str, Any]:
        """Attach ``action_valid`` sized to the FINAL action, then defer to the base builder."""
        if getattr(self, "_emit_action_valid", False) and "action_valid" not in extras:
            extras["action_valid"] = self._action_valid(int(action.shape[0]))
        label = getattr(self, "_label_fps", None)
        if label is not None:
            extras.setdefault(
                "conditioning_fps", torch.tensor(label, dtype=torch.float32)
            )
        return super()._build_result(
            mode=mode, video=video, action=action, ai_caption=ai_caption, **extras
        )
