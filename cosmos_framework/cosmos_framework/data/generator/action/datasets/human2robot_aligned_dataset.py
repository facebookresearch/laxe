# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Human2Robot (paired human/robot tabletop manipulation, LeRobot v3) in the aligned action layout.

The action is 64 channels: the 48 shared channels (the single arm in the right-arm slot) and 16
native ones (the frame-wise relative pose and the arm joints). Every window is served twice, once
with the robot camera and once with the human camera, as two samples.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from cosmos_framework.data.generator.action.action_normalization import (
    load_action_stats as _load_action_stats_file,
    normalizer_stats_dir,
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
    ALIGNED_DOMAIN,
    NATIVE_SLICE,
    REL_SLICE,
    relative_block,
    RelativeAnchor,
    shared_spec_blocks,
    SHARED_ACTION_DIM,
    action_valid,
)
from cosmos_framework.data.generator.action.datasets.base_dataset import (
    ActionBaseDataset,
)
from cosmos_framework.data.generator.action.latent_action_prompt import as_plain_dict
from cosmos_framework.data.generator.action.latent_action_slots import (
    build_encoder_slots,
    choose_present_slots,
    truncate_to_clip,
)
from cosmos_framework.data.generator.action.pose_utils import (
    build_abs_pose_from_components,
    pose_abs_to_rel,
)
from cosmos_framework.data.generator.action.tool_frames import (
    ROT_XARM_FLANGE,
    to_grip_centre,
    to_house_rot6d,
    to_house_rotation,
    XARM_GRIPPER,
)
from cosmos_framework.utils import log
from scipy.spatial.transform import Rotation

logger: logging.Logger = logging.getLogger(__name__)

ROBOT_VIEW = "observation.images.robot_camera"
HUMAN_VIEW = "observation.images.human_camera"
_STATE_FEATURE = "observation.state"
JOINT_FEATURE = "observation.state.joint"

# The camera each sample shows: the robot performing the task, or a human performing it.
_VIEW_KEY_BY_CAMERA: dict[str, str] = {
    "robot_view": ROBOT_VIEW,
    "human_view": HUMAN_VIEW,
}

_CAMERA_DESCRIPTOR = "fixed camera looking down at the tabletop workspace"
_H2R_CAMERA_LABEL = _CAMERA_DESCRIPTOR[0].upper() + _CAMERA_DESCRIPTOR[1:]

_LAYOUT_SENTENCE: dict[str, str] = {
    "robot_view": (
        f"This video is from a single {_CAMERA_DESCRIPTOR}, with the robot performing the task."
    ),
    "human_view": (
        f"This video is from a single {_CAMERA_DESCRIPTOR}, with a human performing the task."
    ),
}

_PLAUSIBLE_FPS = (10, 32)

_EPISODE_FIRST_FRAME_INDEX = 0

_IDENTITY_ROT6D: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

H2R_NATIVE_POSE_DIM: int = 9
H2R_NATIVE_JOINT_DIM: int = 7
H2R_NATIVE_DIM: int = H2R_NATIVE_POSE_DIM + H2R_NATIVE_JOINT_DIM
H2R_ACTION_DIM: int = SHARED_ACTION_DIM + H2R_NATIVE_DIM

H2R_ALIGNED_NAME: str = "human2robot"
H2R_ALIGNED_DOMAIN: str = ALIGNED_DOMAIN["human2robot"]

DEFAULT_VIEW_HW: tuple[int, int] = (224, 400)


def clamped_episode_fps(fps: float) -> int:
    """The rate ``conditioning_fps`` reports for one episode: rounded, then clamped to 10..32."""
    return min(max(int(round(float(fps))), _PLAUSIBLE_FPS[0]), _PLAUSIBLE_FPS[1])


def _aligned_stats_path() -> Path:
    """The fitted stats file, ``$LAXE_ACTION_STATS_DIR/human2robot_aligned_stats.json``."""
    return normalizer_stats_dir() / f"{H2R_ALIGNED_NAME}_aligned_stats.json"


def h2r_shared_block(state7: np.ndarray) -> torch.Tensor:
    """Human2Robot ``[T, 7]`` ``observation.state`` -> ``[T, 10]`` flange pos + rot6d + closure."""
    st = np.atleast_2d(np.asarray(state7, dtype=np.float64))
    poses_abs = build_abs_pose_from_components(st[:, 0:3], st[:, 3:6], "euler_xyz")
    rot = np.asarray(poses_abs)[:, :3, :3]
    rot6d = np.concatenate([rot[:, :, 0], rot[:, :, 1]], axis=-1)
    closure = 1.0 - st[:, 6:7]
    return torch.from_numpy(
        np.concatenate([st[:, 0:3], rot6d, closure], axis=-1)
    ).float()


def human2robot_aligned_components() -> list[Any]:
    """The 64 aligned-layout channels as ``ActionSpec`` components."""
    return [
        *shared_spec_blocks(),
        Pos(prefix="native_rel"),
        Rot("rot6d", prefix="native_rel"),
        Joint(n=H2R_NATIVE_JOINT_DIM, label="arm_joint", prefix="right_native"),
    ]


def _quat_xyzw_from_poses(poses_abs: np.ndarray) -> np.ndarray:
    """``[T, 4]`` xyzw of the HOUSE rotation of ``[T, 4, 4]`` homogeneous poses."""
    rot = np.asarray(poses_abs, dtype=np.float64)[:, :3, :3]
    return Rotation.from_matrix(to_house_rotation(rot, ROT_XARM_FLANGE)).as_quat()


def h2r_aligned_action_and_valid(
    state: np.ndarray,
    *,
    anchor_state: np.ndarray,
    joint: np.ndarray | None,
    anchor_joint: np.ndarray | None,
    pose_convention: str = "backward_framewise",
) -> tuple[np.ndarray, np.ndarray]:
    """``(action[n, 64], action_valid[n, 64])`` from one window's raw columns."""
    state = np.asarray(state, dtype=np.float64)
    if state.ndim != 2 or state.shape[1] != 7:
        raise ValueError(f"state must have shape (n, 7); got {state.shape}")
    anchor = np.asarray(anchor_state, dtype=np.float64).reshape(-1)
    if anchor.shape != (7,):
        raise ValueError(f"anchor_state must have shape (7,); got {anchor.shape}")
    if (joint is None) != (anchor_joint is None):
        raise ValueError(
            "joint and anchor_joint must be given together or both omitted; a window with joints "
            "and no anchor would silently fall back to a WINDOW anchor for that block alone."
        )
    n_rows = state.shape[0]

    poses_abs = build_abs_pose_from_components(
        state[:, 0:3], state[:, 3:6], "euler_xyz"
    )
    anchor_pose = build_abs_pose_from_components(
        anchor[None, 0:3], anchor[None, 3:6], "euler_xyz"
    )
    grip_pos = to_grip_centre(
        state[:, 0:3], np.asarray(poses_abs)[:, :3, :3], XARM_GRIPPER
    )
    anchor_grip_pos = to_grip_centre(
        anchor[None, 0:3], np.asarray(anchor_pose)[:, :3, :3], XARM_GRIPPER
    )

    abs_right = h2r_shared_block(state).numpy()
    abs_right[:, 0:3] = grip_pos
    abs_right[:, 3:9] = to_house_rot6d(abs_right[:, 3:9], ROT_XARM_FLANGE)

    rel = relative_block(
        n_rows,
        quat_order="xyzw",
        anchor=RelativeAnchor(
            right_pos=anchor_grip_pos[0],
            right_quat=_quat_xyzw_from_poses(anchor_pose)[0],
            right_joint=None if anchor_joint is None else np.reshape(anchor_joint, -1),
        ),
        right_pos=grip_pos,
        right_quat=_quat_xyzw_from_poses(poses_abs),
        right_joint=joint,
    )
    if rel.right_joint_overflow is not None:
        raise ValueError(
            f"{rel.right_joint_overflow.shape[1]} joint(s) past the 7th have nowhere to go: the "
            "aligned width of 64 reserves no native slot for them. Widen the native tail deliberately."
        )

    rel_framewise = pose_abs_to_rel(
        poses_abs, rotation_format="rot6d", pose_convention=pose_convention
    )
    row0 = np.asarray([[0.0, 0.0, 0.0, *_IDENTITY_ROT6D]], dtype=rel_framewise.dtype)
    native_pose = np.concatenate([row0, rel_framewise], axis=0)
    native_joint = np.zeros((n_rows, H2R_NATIVE_JOINT_DIM))
    joint_valid = np.zeros((n_rows, H2R_NATIVE_JOINT_DIM), dtype=np.float32)
    if joint is not None:
        joints = np.asarray(joint, dtype=np.float64)
        filled = min(joints.shape[1], H2R_NATIVE_JOINT_DIM)
        native_joint[:, :filled] = joints[:, :filled]
        joint_valid[:, :filled] = 1.0
    native = np.concatenate([native_pose, native_joint], axis=1)

    action = np.zeros((n_rows, H2R_ACTION_DIM), dtype=np.float32)
    action[:, ABS_RIGHT_SLICE] = abs_right
    action[:, REL_SLICE] = rel.values
    action[:, NATIVE_SLICE] = native

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=False,
        abs_right=True,
        native_valid=np.concatenate(
            [np.ones((n_rows, H2R_NATIVE_POSE_DIM), dtype=np.float32), joint_valid],
            axis=1,
        ),
    )
    if valid.shape != action.shape:
        raise RuntimeError(
            f"action_valid {valid.shape} does not match action {action.shape}"
        )
    return action, valid


class Human2RobotAlignedDataset(ActionBaseDataset):
    """Human2Robot windows: the 64-channel action (``[chunk_length + 1, 64]``) and one camera view.

    Flat index ``2 * w`` is window ``w`` seen from the robot camera, ``2 * w + 1`` the same window
    from the human camera. The relative block is anchored on the episode's first frame.
    """

    def __init__(
        self,
        root: str,
        fps: float = 15.0,
        chunk_length: int = 16,
        mode: str = "wam",
        tolerance_s: float = 1e-3,
        action_normalization: str | None = None,
        sample_stride: int = 1,
        image_size: int = 256,
        view_hw: tuple[int, int] | None = DEFAULT_VIEW_HW,
        use_episode_fps: bool = True,
        min_episode_length: int = 0,
        split_views: bool = True,
        latent_action: dict | None = None,
    ) -> None:
        if not split_views:
            raise ValueError(
                f"{type(self).__name__} serves the robot and the human camera as separate "
                "samples; split_views must be True."
            )
        super().__init__(
            root=root,
            domain_name=H2R_ALIGNED_DOMAIN,
            fps=fps,
            chunk_length=chunk_length,
            mode=mode,
            pose_convention="backward_framewise",
            tolerance_s=tolerance_s,
            viewpoint="third_person_view",
            action_normalization=action_normalization,
            sample_stride=sample_stride,
        )
        self._camera_mode = "robot_view"
        self._image_size = int(image_size)
        self._view_hw: tuple[int, int] | None = (
            (int(view_hw[0]), int(view_hw[1])) if view_hw else None
        )
        self._use_episode_fps = bool(use_episode_fps)
        self._latent_action = as_plain_dict(latent_action)
        self._core_key = ROBOT_VIEW
        self._decode_keys = (ROBOT_VIEW, HUMAN_VIEW)
        self._dp_epoch_hint = 0
        self._ep_anchor: tuple[int, dict[str, Any]] | None = None
        self._pending_valid: np.ndarray | None = None
        self._emit_action_valid = True

        n_aux = int((self._latent_action or {}).get("num_aux_views", 0) or 0)
        if n_aux:
            raise ValueError(
                f"{type(self).__name__} has no auxiliary camera (the human and robot streams "
                f"are separate samples), but latent_action.num_aux_views={n_aux}. Set it to 0."
            )

        need = self._chunk_length + 1
        self._ep_index: list[int] = []
        self._ep_length: list[int] = []
        self._ep_fps: list[float] = []
        valid_cum: list[int] = []
        total = 0
        for ep_idx in sorted(self._episodes):
            row = self._episodes[ep_idx]
            length = int(row["length"])
            if length < max(need, int(min_episode_length)):
                continue
            n_windows = (length - need) // self._sample_stride + 1
            if n_windows <= 0:
                continue
            self._ep_index.append(ep_idx)
            self._ep_length.append(length)
            self._ep_fps.append(float(row.get("fps", self._fps)))
            total += n_windows
            valid_cum.append(total)
        if not self._ep_index:
            raise ValueError(
                f"{root}: no episode is long enough for chunk_length={chunk_length} "
                f"(needs {need} frames). Longest is "
                f"{max((int(r['length']) for r in self._episodes.values()), default=0)}."
            )
        self._valid_cum = np.asarray(valid_cum, dtype=np.int64)
        self._total_windows = total
        log.info(
            f"Human2Robot: {len(self._ep_index)}/{len(self._episodes)} episodes usable, "
            f"{total} windows"
        )

    @property
    def action_dim(self) -> int:
        return H2R_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*human2robot_aligned_components())

    @classmethod
    def _stats_path(cls) -> Path:
        return _aligned_stats_path()

    def _normalizer_path(self) -> Path:
        return _aligned_stats_path()

    def load_action_stats(self) -> dict[str, torch.Tensor]:  # type: ignore[override]
        """The fitted stats, resolved per instance."""
        return {
            key: torch.from_numpy(value).float()
            for key, value in _load_action_stats_file(str(_aligned_stats_path())).items()
        }

    def __len__(self) -> int:
        return 2 * self._total_windows

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """(start, length) per episode, for ActionIterableShuffleDataset."""
        blocks = []
        prev = 0
        for cum in self._valid_cum.tolist():
            blocks.append((2 * prev, 2 * (cum - prev)))
            prev = cum
        return blocks

    def __getitem__(self, idx: int) -> dict[str, Any]:
        window, which = divmod(int(idx), 2)
        self._camera_mode = "robot_view" if which == 0 else "human_view"
        self._core_key = ROBOT_VIEW if which == 0 else HUMAN_VIEW
        return self._build_item(window)

    def _locate(self, idx: int) -> tuple[int, int]:
        """Flat window index -> (position into ``_ep_index``, first frame)."""
        pos = int(np.searchsorted(self._valid_cum, idx, side="right"))
        prev = int(self._valid_cum[pos - 1]) if pos > 0 else 0
        return pos, (idx - prev) * self._sample_stride

    def _window_rows_at(self, idx: int) -> tuple[int, int, int, list[dict[str, Any]]]:
        """``(pos, start, ep_idx, rows)`` of window ``idx`` (also read by ``action_window``)."""
        pos, start = self._locate(idx)
        ep_idx = self._ep_index[pos]
        frames = self._episode_frames(ep_idx)
        stop = start + self._chunk_length + 1
        rows = frames[start:stop]
        if len(rows) != self._chunk_length + 1:
            raise IndexError(
                f"Human2Robot: short window at idx={idx} (episode {ep_idx}, "
                f"start={start}, got {len(rows)} of {self._chunk_length + 1})."
            )
        return pos, start, ep_idx, rows

    def _build_item(self, idx: int) -> dict[str, Any]:
        mode = self._choose_mode()
        pos, start, ep_idx, rows = self._window_rows_at(idx)
        episode = self._episodes[ep_idx]

        timestamps = [float(r["timestamp"]) for r in rows]
        video, frames_by_view = self._load_video_and_views(episode, timestamps)
        action = self._build_raw_action(rows)

        _t_clip, frames_by_view, action = truncate_to_clip(
            self._latent_action,
            frames_by_view,
            action,
            ep_idx,
            start,
            int(getattr(self, "_dp_epoch_hint", 0)),
        )
        if _t_clip < int(video.shape[0]):
            video = video[:_t_clip]
        task = self._tasks[int(rows[0]["task_index"])]
        ai_caption = random.choice(
            [p.strip() for p in task.split(" | ") if p.strip()] or [task]
        )

        extras: dict[str, Any] = {
            "view_framing_override": _LAYOUT_SENTENCE[self._camera_mode],
        }
        if self._latent_action is not None:
            extras["latent_action_present"] = torch.tensor(
                choose_present_slots(
                    self._latent_action, ep_idx, start, self._dp_epoch_hint
                ),
                dtype=torch.bool,
            )
            extras.update(
                build_encoder_slots(
                    self._latent_action,
                    frames_by_view,
                    core_key=self._core_key,
                    aux_keys=(),
                    camera_labels=[_H2R_CAMERA_LABEL],
                    episode_idx=ep_idx,
                    start=start,
                    epoch=self._dp_epoch_hint,
                    dataset_name="Human2Robot",
                )
            )

        result = self._build_result(
            mode=mode, video=video, action=action, ai_caption=ai_caption, **extras
        )
        if self._use_episode_fps:
            result["conditioning_fps"] = torch.tensor(
                clamped_episode_fps(self._ep_fps[pos]), dtype=torch.long
            )
        return result

    def _episode_frames(self, ep_idx: int) -> list[dict[str, Any]]:
        """Frame rows of one episode, read from its own parquet and cached by index.

        Also records the episode's first row, the anchor of the relative block.
        """
        cached = getattr(self, "_frames_cache", None)
        if cached is not None and cached[0] == ep_idx:
            rows = cached[1]
        else:
            import pyarrow.parquet as pq

            row = self._episodes[ep_idx]
            rel = self._info["data_path"].format(
                chunk_index=int(row["data/chunk_index"]),
                file_index=int(row["data/file_index"]),
            )
            rows = pq.read_table(self._root / rel).to_pylist()
            self._frames_cache = (ep_idx, rows)
        self._ep_anchor = (ep_idx, rows[0])
        return rows

    def _resize(self, frames: torch.Tensor) -> torch.Tensor:
        """Resize to ``view_hw`` when given, else to a square ``image_size``."""
        target = self._view_hw or (self._image_size, self._image_size)
        if frames.shape[-2:] == target:
            return frames
        return F.interpolate(
            frames,
            size=target,
            mode="bilinear",
            align_corners=False,
        )

    def _load_video_and_views(
        self, episode: dict[str, Any], timestamps: list[float]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """This sample's camera view, plus every decoded view for the encoder."""
        from lerobot.datasets.video_utils import decode_video_frames

        frames_by_view: dict[str, torch.Tensor] = {}
        for key in self._decode_keys:
            from_ts = float(episode.get(f"videos/{key}/from_timestamp", 0.0))
            frames = decode_video_frames(
                self._video_path(episode, key),
                [from_ts + ts for ts in timestamps],
                self._tolerance_s,
            )
            frames_by_view[key] = self._resize(frames)
        return frames_by_view[_VIEW_KEY_BY_CAMERA[self._camera_mode]], frames_by_view

    def _episode_anchor_row(self, window_rows: list[dict[str, Any]]) -> dict[str, Any]:
        """The episode's frame 0, checked against the window it is about to anchor."""
        if self._ep_anchor is None:
            raise RuntimeError(
                "no episode anchor recorded: `_build_raw_action` was reached without going "
                "through `_episode_frames`."
            )
        anchor = self._ep_anchor[1]
        if int(anchor["episode_index"]) != int(window_rows[0]["episode_index"]):
            raise RuntimeError(
                f"anchor is from episode {anchor['episode_index']} but the window is from "
                f"{window_rows[0]['episode_index']}."
            )
        if int(anchor["frame_index"]) != _EPISODE_FIRST_FRAME_INDEX:
            raise RuntimeError(
                f"anchor row has frame_index={anchor['frame_index']}, expected "
                f"{_EPISODE_FIRST_FRAME_INDEX}. The episode parquet is not in frame order."
            )
        return anchor

    def _build_raw_action(self, rows: list[dict[str, Any]]) -> torch.Tensor:
        """``[chunk_length + 1, 64]``, one row per observation frame."""
        anchor_row = self._episode_anchor_row(rows)
        state = np.asarray([r[_STATE_FEATURE] for r in rows], dtype=np.float64)
        anchor_state = np.asarray(anchor_row[_STATE_FEATURE], dtype=np.float64)

        has_joint = JOINT_FEATURE in rows[0] and JOINT_FEATURE in anchor_row
        joint = (
            np.asarray([r[JOINT_FEATURE] for r in rows], dtype=np.float64)
            if has_joint
            else None
        )
        anchor_joint = (
            np.asarray(anchor_row[JOINT_FEATURE], dtype=np.float64)
            if has_joint
            else None
        )

        action, valid = h2r_aligned_action_and_valid(
            state,
            anchor_state=anchor_state,
            joint=joint,
            anchor_joint=anchor_joint,
            pose_convention=self._pose_convention,
        )
        self._pending_valid = valid
        return torch.from_numpy(action)

    def action_window(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``([chunk_length + 1, 64], [chunk_length + 1, 64])`` of sample ``idx``, no video decoded."""
        _pos, _start, _ep_idx, rows = self._window_rows_at(int(idx) // 2)
        action = self._build_raw_action(rows)
        valid = self._pending_valid
        self._pending_valid = None
        return action, torch.from_numpy(valid).clone()

    def _build_result(
        self,
        *,
        mode: str,
        video: torch.Tensor,
        action: torch.Tensor,
        ai_caption: str,
        **extras: Any,
    ) -> dict[str, Any]:
        """Attach the ``[T, 64]`` mask built alongside this sample's action."""
        valid = self._pending_valid
        self._pending_valid = None
        if valid is None:
            raise RuntimeError(
                "no action_valid stashed for this sample: `_build_result` was reached without a "
                "preceding `_build_raw_action`."
            )
        if valid.shape[1] != action.shape[1]:
            raise RuntimeError(
                f"stashed action_valid is {valid.shape[1]}-wide, action is {action.shape[1]}"
            )
        extras.setdefault(
            "action_valid", torch.from_numpy(valid[: action.shape[0]]).clone()
        )
        return super()._build_result(
            mode=mode, video=video, action=action, ai_caption=ai_caption, **extras
        )


__all__ = [
    "clamped_episode_fps",
    "DEFAULT_VIEW_HW",
    "H2R_ACTION_DIM",
    "H2R_ALIGNED_DOMAIN",
    "H2R_ALIGNED_NAME",
    "H2R_NATIVE_DIM",
    "H2R_NATIVE_JOINT_DIM",
    "H2R_NATIVE_POSE_DIM",
    "h2r_shared_block",
    "h2r_aligned_action_and_valid",
    "Human2RobotAlignedDataset",
    "human2robot_aligned_components",
    "JOINT_FEATURE",
]
