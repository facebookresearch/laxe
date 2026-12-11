# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboCasa365 in the aligned action layout: 48 shared channels then 19 native, 67 total."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from cosmos_framework.data.generator.action.action_normalization import (
    load_action_stats as _load_action_stats_file,
)
from cosmos_framework.data.generator.action.action_spec import (
    ActionSpec,
    build_action_spec,
    Joint,
    Pos,
    Rot,
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    ABS_RIGHT_SLICE,
    aligned_stats_path,
    ALIGNED_DOMAIN,
    ALIGNED_WIDTH,
    GripSignal,
    REL_SLICE,
    relative_block,
    RelativeAnchor,
    shared_spec_blocks,
    SHARED_ACTION_DIM,
    action_valid,
)
from cosmos_framework.data.generator.action.datasets.robocasa365_lerobot_dataset import (
    _GRIPPER,
    _JAW_OPEN_M,
    _JAW_SHUT_M,
    _LEFT_FEATURE,
    _RIGHT_FEATURE,
    _S_BASE_POS,
    _S_BASE_QUAT,
    _S_EEF_POS,
    _S_EEF_QUAT,
    _S_GRIP,
    _WRIST_FEATURE,
    RoboCasa365LeRobotDataset,
)
from cosmos_framework.data.generator.action.latent_action_slots import build_encoder_slots
from cosmos_framework.data.generator.action.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.pose_utils import convert_rotation
from cosmos_framework.data.generator.action.tool_frames import (
    ROT_ROBOSUITE_HAND_BODY,
    to_house_quat,
    to_house_rot6d,
)

logger: logging.Logger = logging.getLogger(__name__)


ALIGNED_MEMBER: str = "robocasa365"
ALIGNED_STATS_NAME: str = "robocasa365"

ALIGNED_DOMAIN_NAME: str = ALIGNED_DOMAIN[ALIGNED_MEMBER]
ROBOCASA365_ACTION_DIM: int = ALIGNED_WIDTH[ALIGNED_DOMAIN_NAME]

# The command row minus its gripper: osc pos + rot6d (9), base x/y (2), base cos/sin yaw (2), mode (1).
_NATIVE_CMD_DIM: int = 14

_NATIVE_CMD_SLICE: slice = slice(SHARED_ACTION_DIM, SHARED_ACTION_DIM + _NATIVE_CMD_DIM)
_NATIVE_BASE_POSE_DIM: int = 4
_NATIVE_BASE_POSE_SLICE: slice = slice(
    _NATIVE_CMD_SLICE.stop, _NATIVE_CMD_SLICE.stop + _NATIVE_BASE_POSE_DIM
)
NATIVE_JAW_MEAS: int = _NATIVE_BASE_POSE_SLICE.stop
GRIP_CHANNEL: int = ABS_RIGHT_SLICE.stop - 1

_BASE_QUAT_Z: int = _S_BASE_QUAT.start + 2
_BASE_QUAT_W: int = _S_BASE_QUAT.start + 3


def robocasa365_aligned_components() -> list[Any]:
    """RoboCasa365's 67 aligned-layout channels as ``ActionSpec`` components."""
    return [
        *shared_spec_blocks(),
        Pos(prefix="osc"),
        Rot("rot6d", prefix="osc"),
        Pos(dim=2, prefix="base"),
        Joint(n=2, label="yaw", prefix="base"),
        Joint(n=1, label="mode", prefix="ctrl"),
        Pos(dim=2, prefix="base_achieved"),
        Joint(n=2, label="yaw", prefix="base_achieved"),
        GripSignal("native_jaw_meas"),
    ]


def robocasa365_house_quat(quat_xyzw: np.ndarray) -> np.ndarray:
    """``[N,4]`` robosuite ``eef_quat`` (the ``right_hand`` BODY, xyzw) -> the house grip-site frame."""
    return to_house_quat(np.atleast_2d(quat_xyzw), ROT_ROBOSUITE_HAND_BODY, "xyzw")


def robocasa_shared_block(state16: np.ndarray, grip_cmd: np.ndarray) -> torch.Tensor:
    """``[T, 16]`` observation.state + ``[T]`` gripper command -> ``[T, 10]`` pos, body rot6d, closure."""
    st = np.atleast_2d(np.asarray(state16, dtype=np.float64))
    r = convert_rotation(
        torch.from_numpy(st[:, _S_EEF_QUAT]).float(),
        input_format="quat_xyzw",
        output_format="rot6d",
    )
    g = (np.asarray(grip_cmd, dtype=np.float64).reshape(-1, 1) + 1.0) * 0.5
    return torch.cat(
        [torch.from_numpy(st[:, _S_EEF_POS]).float(), r, torch.from_numpy(g).float()],
        dim=-1,
    )


def robocasa365_aligned_shared(shared: np.ndarray) -> np.ndarray:
    """``[T, 10]`` shared block (grip-site pos, body rot6d, closure) -> channels ``[10:20]`` (house grip-site rot6d)."""
    out = np.array(shared, dtype=np.float64, copy=True)
    out[:, 3:9] = to_house_rot6d(out[:, 3:9], ROT_ROBOSUITE_HAND_BODY)
    return out


def robocasa_base_pose_block(state16: np.ndarray) -> np.ndarray:
    """``[T, 16]`` ``observation.state`` -> ``[T, 4]`` achieved base pose vs the WINDOW start."""
    st = np.atleast_2d(np.asarray(state16, dtype=np.float64))
    yaw = 2.0 * np.arctan2(st[:, _BASE_QUAT_Z], st[:, _BASE_QUAT_W])
    yaw0 = yaw[0]
    dxy = st[:, _S_BASE_POS][:, 0:2] - st[0, _S_BASE_POS][0:2]
    c0, s0 = np.cos(yaw0), np.sin(yaw0)
    dyaw = yaw - yaw0
    return np.stack(
        [
            c0 * dxy[:, 0] + s0 * dxy[:, 1],
            -s0 * dxy[:, 0] + c0 * dxy[:, 1],
            np.cos(dyaw),
            np.sin(dyaw),
        ],
        axis=-1,
    ).astype(np.float32)


def robocasa_jaw_closure(state16: np.ndarray) -> np.ndarray:
    """``[T, 16]`` ``observation.state`` -> ``[T]`` measured jaw closure, 0 = open rail, 1 = shut rail."""
    st = np.atleast_2d(np.asarray(state16, dtype=np.float32))
    width = torch.from_numpy(
        np.ascontiguousarray(st[:, _S_GRIP][:, 0] - st[:, _S_GRIP][:, 1])
    )
    g = 1.0 - 2.0 * (width - _JAW_SHUT_M) / (_JAW_OPEN_M - _JAW_SHUT_M)
    return ((g + 1.0) * 0.5).numpy().astype(np.float32)


def robocasa_grip_row0(prev_command: float | None) -> float:
    """Ch 19 row 0: the closure of the command issued at ``t0 - 1`` (+1 close / -1 open); 0 at reset."""
    if prev_command is None:
        return 0.0
    return float((float(prev_command) + 1.0) * 0.5)


class RoboCasa365AlignedDataset(RoboCasa365LeRobotDataset):
    """RoboCasa365 emitting the 67-channel aligned action and its ``action_valid``.

    The encoder slots keep the cameras the decoder's canvas shows (``match_encoder_views``).
    """

    _emit_action_valid: bool = True

    _MODE_TO_KEEP_VIEW: dict[str, tuple[bool, bool, bool]] = {
        "eye_in_hand": (True, False, False),
        "agentview_left": (False, True, False),
        "agentview_right": (False, False, True),
        "wrist_top": (True, True, True),
        "concat_view": (True, True, True),
    }

    def __init__(
        self, *args: Any, match_encoder_views: bool = True, **kwargs: Any
    ) -> None:
        self._aligned_rel_valid: np.ndarray | None = None
        super().__init__(*args, **kwargs)
        self._match_encoder_views = bool(match_encoder_views)
        self._cam_this_sample: str | None = None
        self._domain_name = ALIGNED_DOMAIN_NAME
        self._domain_id = get_domain_id(ALIGNED_DOMAIN_NAME)
        self._aligned_stats_file = aligned_stats_path(ALIGNED_STATS_NAME)

    def _normalizer_path(self):
        """The fitted stats file, ``$LAXE_ACTION_STATS_DIR/robocasa365_aligned_stats.json``."""
        return aligned_stats_path(ALIGNED_STATS_NAME)

    def load_action_stats(self) -> dict[str, torch.Tensor]:  # type: ignore[override]
        """The fitted aligned-layout stats, resolved per instance."""
        return {
            key: torch.from_numpy(value).float()
            for key, value in _load_action_stats_file(
                str(self._aligned_stats_file)
            ).items()
        }

    def _load_video_and_views(
        self, episode: Any, timestamps: Any, camera_mode: Any = None
    ):
        self._cam_this_sample = (
            self._camera_mode if camera_mode is None else str(camera_mode)
        )
        return super()._load_video_and_views(episode, timestamps, camera_mode)

    def _build_encoder_slots(
        self, frames_by_view: dict[str, torch.Tensor], episode_idx: int, start: int
    ) -> dict[str, Any]:
        """The encoder slots of the cameras this sample's canvas shows."""
        if not self._match_encoder_views:
            return super()._build_encoder_slots(frames_by_view, episode_idx, start)

        cam = self._cam_this_sample or self._camera_mode
        keep = self._MODE_TO_KEEP_VIEW.get(cam)
        if keep is None:
            raise ValueError(
                f"camera_mode={cam!r} has no encoder view mapping; every mode the decoder can "
                f"render needs one. Known: {sorted(self._MODE_TO_KEEP_VIEW)}."
            )
        n_aux_cams = 2 if int((self._latent_action or {}).get("num_aux_views", 0)) else 0
        override = list(keep) if n_aux_cams else None
        if override is not None and not any(override):
            raise AssertionError(f"mode {cam!r} maps to an empty view set")
        return build_encoder_slots(
            self._latent_action,
            frames_by_view,
            core_key=_WRIST_FEATURE,
            aux_keys=(_LEFT_FEATURE, _RIGHT_FEATURE) if n_aux_cams else (),
            camera_labels=self._encoder_camera_labels(),
            episode_idx=episode_idx,
            start=start,
            epoch=int(getattr(self, "_dp_epoch_hint", 0)),
            dataset_name="RoboCasa365Aligned",
            keep_view_override=override,
        )

    @property
    def action_dim(self) -> int:
        return ROBOCASA365_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*robocasa365_aligned_components())

    def _episode_start_row(self, start: int) -> int:
        """The flat row index of the first frame of the episode ``start`` belongs to."""
        k = int(np.searchsorted(self._ep_starts, start, side="right")) - 1
        if k < 0:
            raise ValueError(
                f"window start {start} precedes every episode start in _ep_starts "
                f"(first is {int(self._ep_starts[0])}). The relative block has no episode anchor."
            )
        row = int(self._ep_starts[k])
        if int(self._row_episode[row]) != int(self._row_episode[start]):
            raise RuntimeError(
                f"episode-anchor lookup disagrees with _row_episode: start={start} is in episode "
                f"{int(self._row_episode[start])} but _ep_starts[{k}]={row} is in episode "
                f"{int(self._row_episode[row])}. Anchoring on the wrong episode shifts [20:48] by "
                "a constant and produces a perfectly plausible trajectory."
            )
        return row

    def _episode_relative_anchor(self, start: int) -> RelativeAnchor:
        """The episode's first grip-site pose, the anchor of the relative block."""
        row = self._row_state[self._episode_start_row(start)]
        return RelativeAnchor(
            right_pos=np.asarray(row[_S_EEF_POS], dtype=np.float64),
            right_quat=robocasa365_house_quat(
                np.asarray(row[_S_EEF_QUAT], dtype=np.float64)
            )[0],
        )

    def _build_action_for_window(self, start: int) -> torch.Tensor:
        """``[chunk_length + 1, 67]``: the command row's shared and native channels, plus the
        relative, base-pose and jaw blocks."""
        native = super()._build_action_for_window(start)
        n = int(native.shape[0])
        st = np.asarray(self._row_state[start : start + n], dtype=np.float64)
        shared = robocasa_shared_block(st, native[:, 9].numpy())
        native_cmd = torch.cat([native[:, 0:9], native[:, 10:]], dim=-1)

        rel = relative_block(
            n,
            quat_order="xyzw",
            anchor=self._episode_relative_anchor(start),
            right_pos=st[:, _S_EEF_POS],
            right_quat=robocasa365_house_quat(st[:, _S_EEF_QUAT]),
        )
        self._aligned_rel_valid = rel.valid

        out = torch.zeros((n, ROBOCASA365_ACTION_DIM), dtype=torch.float32)
        out[:, ABS_RIGHT_SLICE] = torch.from_numpy(
            robocasa365_aligned_shared(shared.double().numpy())
        ).float()
        at_ep_start = bool(np.isin(start, self._ep_starts))
        out[0, GRIP_CHANNEL] = robocasa_grip_row0(
            None if at_ep_start else float(self._row_action[start - 1, _GRIPPER.start])
        )
        out[:, REL_SLICE] = torch.from_numpy(rel.values)
        out[:, _NATIVE_CMD_SLICE] = native_cmd
        out[:, _NATIVE_BASE_POSE_SLICE] = torch.from_numpy(robocasa_base_pose_block(st))
        out[:, NATIVE_JAW_MEAS] = torch.from_numpy(robocasa_jaw_closure(st))
        return out

    def action_window(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``idx``'s full ``(action [T, 67], action_valid [T, 67])``, no video decoded."""
        ep, start = self._index_window(idx)
        values = self._build_action_for_window(start)
        return values, self._aligned_action_valid(int(values.shape[0]))

    def _aligned_action_valid(self, n_rows: int) -> torch.Tensor:
        """``[T, 67]`` in ``{0, 1}``: 1 on every channel this member fills, 0 on the blanks."""
        rel_valid = self._aligned_rel_valid
        if rel_valid is None or int(rel_valid.shape[0]) < int(n_rows):
            raise RuntimeError(
                "action_valid was asked for before _build_action_for_window ran for this sample "
                f"(have {None if rel_valid is None else rel_valid.shape}, want {n_rows} rows). "
                "The mask is taken from the RelativeBlock that produced the values, so it cannot "
                "be built without it."
            )
        rel_valid = rel_valid[: int(n_rows)]
        return torch.from_numpy(
            action_valid(
                rel_valid=rel_valid,
                abs_left=False,
                abs_right=True,
                native_valid=np.ones(
                    (n_rows, ROBOCASA365_ACTION_DIM - SHARED_ACTION_DIM), dtype=np.float32
                ),
            )
        )

    def _build_result(
        self,
        *,
        mode: str,
        video: torch.Tensor,
        action: torch.Tensor,
        ai_caption: str,
        **extras: Any,
    ) -> dict[str, Any]:
        extras.setdefault("action_valid", self._aligned_action_valid(int(action.shape[0])))
        return super()._build_result(
            mode=mode,
            video=video,
            action=action,
            ai_caption=ai_caption,
            **extras,
        )


__all__ = [
    "ALIGNED_DOMAIN_NAME",
    "ALIGNED_MEMBER",
    "ALIGNED_STATS_NAME",
    "ROBOCASA365_ACTION_DIM",
    "RoboCasa365AlignedDataset",
    "robocasa365_aligned_components",
    "robocasa365_house_quat",
    "robocasa365_aligned_shared",
    "robocasa_base_pose_block",
]
