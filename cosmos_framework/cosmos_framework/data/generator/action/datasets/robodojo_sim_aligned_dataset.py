# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboDojo SIM (``RoboDojo_ee_lerobot_v30_video``) in the aligned action layout."""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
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
    Schmitt,
)
from cosmos_framework.data.generator.action.datasets.base_dataset import (
    ActionBaseDataset,
)
from cosmos_framework.data.generator.action.tool_frames import (
    ARX_X5A,
    ROT_ARX_LINK6,
    to_grip_centre_quat,
    to_house_quat,
)
from scipy.spatial.transform import Rotation

logger: logging.Logger = logging.getLogger(__name__)

CAM_HIGH = "observation.images.cam_high"
CAM_LEFT_WRIST = "observation.images.cam_left_wrist"
CAM_RIGHT_WRIST = "observation.images.cam_right_wrist"

CORE_KEY: str = CAM_HIGH
AUX_KEYS: tuple[str, ...] = (CAM_LEFT_WRIST, CAM_RIGHT_WRIST)
ALL_VIDEO_KEYS: tuple[str, ...] = (CORE_KEY, *AUX_KEYS)

VIEW_PHRASE: dict[str, str] = {
    CAM_HIGH: "a fixed camera above and in front of the table, showing both arms and the whole workspace",
    CAM_LEFT_WRIST: "a camera mounted on the left arm's wrist, looking out along its gripper",
    CAM_RIGHT_WRIST: "a camera mounted on the right arm's wrist, looking out along its gripper",
}

_SINGLE_VIEWPOINT: dict[str, str] = {
    CAM_HIGH: "third_person_view",
    CAM_LEFT_WRIST: "wrist_view",
    CAM_RIGHT_WRIST: "wrist_view",
}

_WRIST_HIDES_ARM: dict[str, str] = {
    CAM_LEFT_WRIST: "right",
    CAM_RIGHT_WRIST: "left",
}

_ALIGNED_MEMBER: str = "robodojo_sim"
DOMAIN_NAME = "robodojo_sim_aligned"
ROBODOJO_SIM_STATS_NAME: str = "robodojo_sim"

_STATE_FEATURE = "observation.state"
_ACTION_FEATURE = "action"

RAW_DIM = 16
RAW_ARM_DIM = RAW_DIM // 2
_RAW_POS = slice(0, 3)
_RAW_QUAT = slice(3, 7)
_RAW_GRIP = 7

_RAW_POS_DIM: int = _RAW_POS.stop - _RAW_POS.start
_RAW_QUAT_DIM: int = _RAW_QUAT.stop - _RAW_QUAT.start
_RAW_GRIP_DIM: int = 1
if (
    _RAW_POS.start != 0
    or _RAW_QUAT.start != _RAW_POS.stop
    or _RAW_GRIP != _RAW_QUAT.stop
    or _RAW_POS_DIM + _RAW_QUAT_DIM + _RAW_GRIP_DIM != RAW_ARM_DIM
):
    raise AssertionError(
        f"pos{_RAW_POS}, quat{_RAW_QUAT} and grip[{_RAW_GRIP}] must tile the {RAW_ARM_DIM}-wide "
        "arm slice in that order; the native sub-block declaration assumes it"
    )
LEFT_RAW = slice(0, RAW_ARM_DIM)
RIGHT_RAW = slice(RAW_ARM_DIM, RAW_DIM)

ROBODOJO_SIM_ACTION_DIM = SHARED_ACTION_DIM + RAW_DIM

ROBODOJO_SIM_RELEASE_FALL: float = 0.25
GRIP_INTENT_RULE: Schmitt = Schmitt(on=0.15, off=0.10, fall=ROBODOJO_SIM_RELEASE_FALL)
GRIP_INIT_CLOSURE: float = 0.5
GRIP_CHANNELS: tuple[int, int] = (ABS_LEFT_SLICE.stop - 1, ABS_RIGHT_SLICE.stop - 1)

_NATIVE_ARM: dict[str, slice] = {
    "left": slice(SHARED_ACTION_DIM + LEFT_RAW.start, SHARED_ACTION_DIM + LEFT_RAW.stop),
    "right": slice(SHARED_ACTION_DIM + RIGHT_RAW.start, SHARED_ACTION_DIM + RIGHT_RAW.stop),
}

RIG_ORIGIN_WORLD: np.ndarray = np.array([0.0, -0.45, 0.765], dtype=np.float64)
_MOUNT_ROT_WXYZ: np.ndarray = np.array([0.707, 0.0, 0.0, 0.707], dtype=np.float64)

DEFAULT_VIEW_HW: tuple[int, int] = (288, 384)

_NEXT_STATE_TOL = 1e-3


AUX_ASPECT: float = 4 / 3


def _mount_rotation() -> Rotation:
    """``Rz(+90 deg)`` -- the arms' mount orientation, read from the vendored config's wxyz."""
    quat = _MOUNT_ROT_WXYZ / np.linalg.norm(_MOUNT_ROT_WXYZ)
    return Rotation.from_quat(quat[[1, 2, 3, 0]])


def robodojo_sim_aligned_components() -> list[Any]:
    """The 64 channels as ``ActionSpec`` components: the shared 48, then the native 16."""
    return [
        *shared_spec_blocks(),
        Joint(n=_RAW_POS_DIM, label="world_pos", prefix="left_native"),
        Joint(n=_RAW_QUAT_DIM, label="world_quat", prefix="left_native"),
        Gripper(prefix="left_native"),
        Joint(n=_RAW_POS_DIM, label="world_pos", prefix="right_native"),
        Joint(n=_RAW_QUAT_DIM, label="world_quat", prefix="right_native"),
        Gripper(prefix="right_native"),
    ]


def to_rig_frame(
    pos_world: np.ndarray, quat_world_wxyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``[N,3]`` + ``[N,4]`` world poses -> the shared rig frame, quaternion still **wxyz**."""
    pos = np.asarray(pos_world, dtype=np.float64)
    quat = np.asarray(quat_world_wxyz, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"pos_world must be [N,3]; got {pos.shape}")
    if quat.ndim != 2 or quat.shape[1] != 4 or quat.shape[0] != pos.shape[0]:
        raise ValueError(
            f"quat_world_wxyz must be [{pos.shape[0]},4]; got {quat.shape}"
        )

    inv = _mount_rotation().inv()
    pos_rig = inv.apply(pos - RIG_ORIGIN_WORLD[None, :])
    rot_rig = inv * Rotation.from_quat(quat[:, [1, 2, 3, 0]])
    quat_rig_xyzw = rot_rig.as_quat()
    return pos_rig, quat_rig_xyzw[:, [3, 0, 1, 2]]


def grip_pose_rig(
    pos_world: np.ndarray, quat_world_wxyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`to_rig_frame`, then the recorded ``ee_link`` (X5A ``link6``) moved to the house tool frame."""
    pos_rig, quat_rig = to_rig_frame(pos_world, quat_world_wxyz)
    return (
        to_grip_centre_quat(pos_rig, quat_rig, ARX_X5A, "wxyz"),
        to_house_quat(quat_rig, ROT_ARX_LINK6, "wxyz"),
    )


def abs_arm_block(
    pos_rig: np.ndarray, quat_rig_wxyz: np.ndarray, openness: np.ndarray
) -> np.ndarray:
    """One arm's ``[N, 10]`` absolute block: ``pos(3) + rot6d(6) + closure(1)``."""
    pos = np.asarray(pos_rig, dtype=np.float64)
    quat = np.asarray(quat_rig_wxyz, dtype=np.float64)
    grip = np.asarray(openness, dtype=np.float64).reshape(-1, 1)
    matrix = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    rot6d = np.concatenate([matrix[:, :, 0], matrix[:, :, 1]], axis=-1)
    return np.concatenate([pos, rot6d, 1.0 - grip], axis=-1).astype(np.float32)


def robodojo_sim_episode_grip_intent(
    action16: np.ndarray, state0: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``([L, 2] int8 intent, [2] init)`` for ONE episode, LEFT then RIGHT, on ``x = 1 - g``."""
    act = np.asarray(action16, dtype=np.float64)
    st0 = np.asarray(state0, dtype=np.float64).reshape(-1)
    cols = (LEFT_RAW.start + _RAW_GRIP, RIGHT_RAW.start + _RAW_GRIP)
    init = np.asarray([1.0 - st0[c] >= GRIP_INIT_CLOSURE for c in cols], dtype=bool)
    out = np.stack(
        [
            episode_intent(1.0 - act[:, c], GRIP_INTENT_RULE, init=bool(i))
            for c, i in zip(cols, init)
        ],
        axis=1,
    )
    return out, init


def build_robodojo_sim_aligned_action(
    rows16: np.ndarray,
    episode_first_state16: np.ndarray,
    grip_intent: np.ndarray | None = None,
    last_gripper_cmd: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(action [n_rows, 64], action_valid [n_rows, 64])`` from raw rows plus the episode anchor."""
    rows = np.asarray(rows16, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != RAW_DIM:
        raise ValueError(f"rows16 must be [n_rows, {RAW_DIM}]; got {rows.shape}")
    n_rows = int(rows.shape[0])
    anchor_raw = np.asarray(episode_first_state16, dtype=np.float64).reshape(-1)
    if anchor_raw.shape != (RAW_DIM,):
        raise ValueError(
            f"episode_first_state16 must have shape ({RAW_DIM},); got {anchor_raw.shape}"
        )

    sides: dict[str, dict[str, np.ndarray]] = {}
    for side, raw in (("left", LEFT_RAW), ("right", RIGHT_RAW)):
        arm = rows[:, raw]
        pos, quat = grip_pose_rig(arm[:, _RAW_POS], arm[:, _RAW_QUAT])
        anchor_arm = anchor_raw[raw][None, :]
        anchor_pos, anchor_quat = grip_pose_rig(
            anchor_arm[:, _RAW_POS], anchor_arm[:, _RAW_QUAT]
        )
        sides[side] = {
            "pos": pos,
            "quat": quat,
            "grip": arm[:, _RAW_GRIP],
            "anchor_pos": anchor_pos[0],
            "anchor_quat": anchor_quat[0],
        }

    rel = relative_block(
        n_rows,
        quat_order="wxyz",
        anchor=RelativeAnchor(
            left_pos=sides["left"]["anchor_pos"],
            left_quat=sides["left"]["anchor_quat"],
            right_pos=sides["right"]["anchor_pos"],
            right_quat=sides["right"]["anchor_quat"],
        ),
        left_pos=sides["left"]["pos"],
        left_quat=sides["left"]["quat"],
        right_pos=sides["right"]["pos"],
        right_quat=sides["right"]["quat"],
        left_joint=None,
        right_joint=None,
    )

    out = np.zeros((n_rows, ROBODOJO_SIM_ACTION_DIM), dtype=np.float32)
    out[:, ABS_LEFT_SLICE] = abs_arm_block(
        sides["left"]["pos"], sides["left"]["quat"], sides["left"]["grip"]
    )
    out[:, ABS_RIGHT_SLICE] = abs_arm_block(
        sides["right"]["pos"], sides["right"]["quat"], sides["right"]["grip"]
    )
    if grip_intent is None:
        mid = 0.5 * (GRIP_INTENT_RULE.on + GRIP_INTENT_RULE.off)
        intent = (out[:, list(GRIP_CHANNELS)] >= mid).astype(np.float32)
    else:
        intent = np.asarray(grip_intent, dtype=np.float32).reshape(n_rows, 2)
    out[:, list(GRIP_CHANNELS)] = intent
    if last_gripper_cmd is not None:
        last = np.asarray(last_gripper_cmd, dtype=np.float64).reshape(2)
        out[0, list(GRIP_CHANNELS)] = (last >= 0.5).astype(np.float32)
    out[:, REL_SLICE] = rel.values
    out[:, NATIVE_SLICE] = rows.astype(np.float32)

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=True,
        abs_right=True,
        native_valid=np.ones((n_rows, RAW_DIM), dtype=np.float32),
    )
    return out, valid


class RoboDojoSimAlignedDataset(ActionBaseDataset):
    """``RoboDojo_ee_lerobot_v30_video`` windows: 64-D aligned action plus 1-3 camera views."""

    _emit_action_valid: bool = True

    def __init__(
        self,
        root: str,
        *,
        fps: float = 25.0,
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
        latent_action: dict | None = None,
    ) -> None:
        from cosmos_framework.data.generator.action.view_composite import VIEW_POLICIES

        if view_policy not in VIEW_POLICIES:
            raise ValueError(
                f"view_policy must be one of {VIEW_POLICIES}, got {view_policy!r}"
            )
        if view_policy == "single_core_or_all" and ALL_VIDEO_KEYS[0] != CORE_KEY:
            raise AssertionError(
                f"view_policy='single_core_or_all' pins camera index 0, but ALL_VIDEO_KEYS[0] is "
                f"{ALL_VIDEO_KEYS[0]!r}, not CORE_KEY {CORE_KEY!r}."
            )
        super().__init__(
            root=root,
            domain_name=DOMAIN_NAME,
            fps=fps,
            chunk_length=chunk_length,
            mode=mode,
            pose_convention=pose_convention,
            tolerance_s=tolerance_s,
            viewpoint="concat_view",
            action_normalization=action_normalization,
            sample_stride=sample_stride,
        )
        self._view_hw = (int(view_hw[0]), int(view_hw[1]))
        self._view_policy = view_policy
        self._p_single_view = float(p_single_view)
        self._match_encoder_views = bool(match_encoder_views)
        self._mask_unobserved_arm = bool(mask_unobserved_arm)
        self._latent_action = latent_action
        self._resolve_frame_stride()
        self._check_video_keys()
        self._check_latent_action_cfg()
        self._build_index(min_episode_length)
        self._patch_decoder_cache()

    def _resolve_frame_stride(self) -> None:
        """The declared fps must divide the source's, and the ratio becomes the FRAME stride."""
        source_fps = float(self._info.get("fps", 0.0))
        if not source_fps:
            self._frame_stride = 1
            self._source_dt = self._dt
            return
        ratio = source_fps / self._fps
        stride = int(round(ratio))
        if stride < 1 or abs(ratio - stride) > 1e-6:
            raise ValueError(
                f"fps={self._fps} but {self._root}/meta/info.json records {source_fps}, and "
                f"{source_fps}/{self._fps} = {ratio:.6f} is not a positive integer. No fixed frame "
                "stride reproduces the target rate, so the decoder would be asked for frames off "
                "the source grid."
            )
        self._frame_stride = stride
        self._source_dt = 1.0 / source_fps

    def _check_video_keys(self) -> None:
        """Every camera must carry its OWN ``file_index``, or cameras resolve to one mp4."""
        probe = next(iter(self._episodes.values()))
        missing = [k for k in ALL_VIDEO_KEYS if f"videos/{k}/file_index" not in probe]
        if missing:
            raise ValueError(
                f"{self._root}: meta/episodes carries no per-camera file_index for {missing}. "
                "Without it every camera falls back to data/file_index and the wrist views decode "
                "frames from a different episode."
            )
        for key in ALL_VIDEO_KEYS:
            if key not in self._info.get("features", {}):
                raise ValueError(
                    f"{self._root}: meta/info.json has no feature {key!r}."
                )

    def _check_latent_action_cfg(self) -> None:
        if self._latent_action is None:
            return
        n_aux = int(self._latent_action.get("num_aux_views", 0))
        if n_aux not in (0, 2 * len(AUX_KEYS)):
            raise ValueError(
                f"latent_action.num_aux_views={n_aux}; RoboDojo has {len(AUX_KEYS)} auxiliary "
                f"cameras, so the only coherent values are 0 and {2 * len(AUX_KEYS)}."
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
        hw = self._latent_action.get("frame_hw")
        if hw is not None and (int(hw[0]), int(hw[1])) != self._view_hw:
            raise ValueError(
                f"latent_action.frame_hw={tuple(hw)} but this dataset holds views at "
                f"{self._view_hw}. The tokenizer sizes the encoder's view from frame_hw, so a stale "
                "value shows the encoder a different crop than the decoder renders."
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
        except ImportError:  # pragma: no cover - the helper is present in this tree
            return
        _patch_decoder_cache()

    def _build_index(self, min_episode_length: int) -> None:
        """Load the two 16-wide columns once and build the compact per-episode window index."""
        index_parts, episode_parts, task_parts, state_parts, action_parts = (
            [],
            [],
            [],
            [],
            [],
        )
        for path in sorted((self._root / "data").glob("chunk-*/file-*.parquet")):
            table = pq.read_table(
                path,
                columns=[
                    "index",
                    "episode_index",
                    "task_index",
                    _STATE_FEATURE,
                    _ACTION_FEATURE,
                ],
            )
            index_parts.append(table["index"].to_numpy())
            episode_parts.append(table["episode_index"].to_numpy())
            task_parts.append(table["task_index"].to_numpy())
            state_parts.append(
                np.asarray(table[_STATE_FEATURE].to_pylist(), dtype=np.float32)
            )
            action_parts.append(
                np.asarray(table[_ACTION_FEATURE].to_pylist(), dtype=np.float32)
            )
        if not index_parts:
            raise FileNotFoundError(
                f"No data parquet found under {self._root / 'data'}."
            )

        order = np.argsort(np.concatenate(index_parts).astype(np.int64), kind="stable")
        self._row_episode = np.concatenate(episode_parts).astype(np.int64)[order]
        self._row_task = np.concatenate(task_parts).astype(np.int64)[order]
        self._row_state = np.concatenate(state_parts, axis=0)[order]
        self._row_action = np.concatenate(action_parts, axis=0)[order]
        self._check_action_is_next_state()

        if not np.all(np.diff(self._row_episode) >= 0):
            raise ValueError(
                "episode_index is not non-decreasing after sorting by frame index."
            )
        ep_vals, ep_starts, ep_counts = np.unique(
            self._row_episode, return_index=True, return_counts=True
        )
        keep = ep_counts >= max(min_episode_length, self._chunk_length + 1)
        if not keep.any():
            raise ValueError(f"{self._root}: every episode was filtered out.")
        self._ep_vals = ep_vals.astype(np.int64)[keep]
        self._ep_starts = ep_starts.astype(np.int64)[keep]
        counts = ep_counts.astype(np.int64)[keep]
        span = self._chunk_length * self._frame_stride
        raw_windows = np.maximum(0, counts - span)
        strided_windows = np.where(
            raw_windows > 0,
            (raw_windows + self._sample_stride - 1) // self._sample_stride,
            0,
        )
        self._valid_cum = np.cumsum(strided_windows).astype(np.int64)
        logger.info(
            "Loaded RoboDojo-sim root=%s view_hw=%s fps=%s frame_stride=%d episodes=%d (of %d) "
            "windows=%d",
            self._root,
            self._view_hw,
            self._fps,
            self._frame_stride,
            len(self._ep_vals),
            len(ep_vals),
            self.__len__(),
        )

    def _check_action_is_next_state(self) -> None:
        """Pin ``action[t] == state[t+1]``, the identity the Case-B ``-1`` shift rests on."""
        n = len(self._row_episode)
        if n < 3:
            return
        cols = [
            c
            for base in (0, RAW_ARM_DIM)
            for c in (base, base + 1, base + 2, base + _RAW_GRIP)
        ]
        rng = np.random.default_rng(0)
        probe = rng.choice(n - 1, size=min(20_000, n - 1), replace=False)
        probe = probe[self._row_episode[probe] == self._row_episode[probe + 1]]
        if (
            probe.size == 0
        ):  # pragma: no cover - only for a one-frame-per-episode corpus
            return
        gap = float(
            np.abs(
                self._row_action[np.ix_(probe, cols)]
                - self._row_state[np.ix_(probe + 1, cols)]
            ).max()
        )
        if gap > _NEXT_STATE_TOL:
            logger.warning(
                "RoboDojo-sim: action[t] != state[t+1] on the position/gripper columns (max |diff| "
                "%.3e over %d sampled frames, tolerance %.1e). The documented identity does not "
                "hold; the Case-B conditioning row and the command rows may describe different "
                "signals, and the -1 shift in `_build_action` is then wrong by one step.",
                gap,
                probe.size,
                _NEXT_STATE_TOL,
            )

    def __len__(self) -> int:
        return int(self._valid_cum[-1]) if self._valid_cum.size else 0

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """Per-episode ``(start, length)`` blocks over the flat index."""
        blocks: list[tuple[int, int]] = []
        prev = 0
        for cum in np.asarray(self._valid_cum).tolist():
            cum = int(cum)
            if cum > prev:
                blocks.append((prev, cum - prev))
            prev = cum
        return blocks

    @property
    def action_dim(self) -> int:
        return ROBODOJO_SIM_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*robodojo_sim_aligned_components())

    @classmethod
    def _stats_path(cls) -> Path:
        """``normalizer_stats/robodojo_sim_aligned_stats.json``."""
        from cosmos_framework.data.generator.action.datasets.aligned_action import (
            aligned_stats_path,
        )

        return aligned_stats_path(ROBODOJO_SIM_STATS_NAME)

    def _resolve_index(self, idx: int) -> tuple[int, int, int, int]:
        """Flat index -> ``(episode_value, window_start_row, frame_offset, episode_start_row)``."""
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(f"index {idx} out of range for {len(self)} windows")
        slot = int(np.searchsorted(self._valid_cum, idx, side="right"))
        prev = int(self._valid_cum[slot - 1]) if slot else 0
        offset = (idx - prev) * self._sample_stride
        ep_start = int(self._ep_starts[slot])
        return int(self._ep_vals[slot]), ep_start + offset, offset, ep_start

    def _raw_case_b_rows(self, row0: int) -> np.ndarray:
        """``[chunk_length + 1, 16]`` raw rows: measured state, then the SHIFTED commands."""
        n = self._chunk_length
        s = self._frame_stride
        rows = np.empty((n + 1, RAW_DIM), dtype=np.float32)
        rows[0] = self._row_state[row0]
        rows[1:] = self._row_action[row0 + s - 1 : row0 + n * s : s]
        return rows

    def _episode_grip_intent(self, ep_start: int) -> tuple[np.ndarray, np.ndarray]:
        """The episode's ``([L, 2] intent, [2] init)``, cached per worker."""

        def build() -> tuple[np.ndarray, np.ndarray]:
            ep = int(self._row_episode[ep_start])
            stop = int(np.searchsorted(self._row_episode, ep, side="right"))
            return robodojo_sim_episode_grip_intent(
                self._row_action[ep_start:stop], self._row_state[ep_start]
            )

        cache = getattr(self, "_grip_cache", None)
        if cache is None:
            cache = self._grip_cache = EpisodeIntentCache()
        return cache.get(int(ep_start), build)

    def window_grip_intent(self, row0: int, ep_start: int) -> np.ndarray:
        """``[chunk_length + 1, 2]``: row 0 at ``row0 - 1``, row k at ``row0 + k*stride - 1``."""
        c, init = self._episode_grip_intent(ep_start)
        f0 = int(row0) - int(ep_start)
        s = self._frame_stride
        frames = [f0 - 1] + [f0 + k * s - 1 for k in range(1, self._chunk_length + 1)]
        return np.stack(
            [intent_at(c[:, a], frames, init=bool(init[a])) for a in (0, 1)], axis=1
        )

    def _build_action(
        self, row0: int, ep_start: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``([chunk_length + 1, 64], [chunk_length + 1, 64])`` -- the action and its valid mask."""
        values, valid = build_robodojo_sim_aligned_action(
            self._raw_case_b_rows(row0),
            self._row_state[ep_start],
            grip_intent=self.window_grip_intent(row0, ep_start),
        )
        return torch.from_numpy(values), torch.from_numpy(valid)

    def _decode_views(
        self, episode: dict[str, Any], offset: int
    ) -> dict[str, torch.Tensor]:
        """One ``[T, C, H, W]`` float tensor in [0,1] per camera, resized to ``view_hw``."""
        from lerobot.datasets.video_utils import decode_video_frames

        step = self._frame_stride
        timestamps = [
            (offset + i * step) * self._source_dt for i in range(self._chunk_length + 1)
        ]
        views: dict[str, torch.Tensor] = {}
        for key in ALL_VIDEO_KEYS:
            from_ts = float(episode.get(f"videos/{key}/from_timestamp", 0.0))
            frames = decode_video_frames(
                self._video_path(episode, key),
                [from_ts + ts for ts in timestamps],
                self._tolerance_s,
            )
            views[key] = self._resize(frames)
        return views

    def _resize(self, frames: torch.Tensor) -> torch.Tensor:
        target_h, target_w = self._view_hw
        if int(frames.shape[-2]) == target_h and int(frames.shape[-1]) == target_w:
            return frames
        return F.interpolate(
            frames, size=(target_h, target_w), mode="bilinear", align_corners=False
        )

    def _draw_views(self, episode_idx: int, offset: int) -> tuple[bool, ...]:
        from cosmos_framework.data.generator.action.view_composite import (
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

    def _unobserved_arm(self, kept_keys: Sequence[str]) -> str | None:
        """The arm this draw cannot see, or None."""
        if not self._mask_unobserved_arm or len(kept_keys) != 1:
            return None
        return _WRIST_HIDES_ARM.get(kept_keys[0])

    def _blank_drawn_arm(
        self, action_valid: torch.Tensor, kept_keys: Sequence[str]
    ) -> torch.Tensor:
        """``action_valid`` without the arm this draw cannot see."""
        blanked = self._unobserved_arm(kept_keys)
        if blanked is None:
            return action_valid
        return torch.from_numpy(
            blank_unobserved_arm(
                action_valid.numpy(), blanked, native=_NATIVE_ARM[blanked]
            )
        )

    def action_window(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``([chunk_length + 1, 64], [chunk_length + 1, 64])`` -- the ACTION-ONLY path."""
        episode_idx, row0, offset, ep_start = self._resolve_index(int(idx))
        action, action_valid = self._build_action(row0, ep_start)
        keep = self._draw_views(episode_idx, offset)
        kept_keys = [k for k, on in zip(ALL_VIDEO_KEYS, keep) if on]
        return action, self._blank_drawn_arm(action_valid, kept_keys)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from cosmos_framework.data.generator.action.latent_action_slots import truncate_to_clip
        from cosmos_framework.data.generator.action.view_composite import (
            composite_views,
        )

        episode_idx, row0, offset, ep_start = self._resolve_index(int(idx))
        episode = self._episodes[episode_idx]
        action, action_valid = self._build_action(row0, ep_start)
        views = self._decode_views(episode, offset)

        _t_clip, views, action = truncate_to_clip(
            self._latent_action,
            views,
            action,
            episode_idx,
            offset,
            int(getattr(self, "_dp_epoch_hint", 0)),
        )
        action_valid = action_valid[: action.shape[0]]

        keep = self._draw_views(episode_idx, offset)
        kept_keys = [k for k, on in zip(ALL_VIDEO_KEYS, keep) if on]
        action_valid = self._blank_drawn_arm(action_valid, kept_keys)
        video = composite_views(
            views[kept_keys[0]],
            [views[k] for k in kept_keys[1:]],
            aux_aspect=AUX_ASPECT,
        )

        extras: dict[str, Any] = {
            "additional_view_description": layout_sentence_for(kept_keys),
            "action_valid": action_valid,
        }
        extras.update(self._encoder_extras(views, keep, episode_idx, offset))
        result = self._build_result(
            mode=self._choose_mode(),
            video=video,
            action=action,
            ai_caption=self._caption(episode, row0),
            **extras,
        )
        result["viewpoint"] = (
            "concat_view" if len(kept_keys) > 1 else _SINGLE_VIEWPOINT[kept_keys[0]]
        )
        return result

    def _caption(self, episode: dict[str, Any], row0: int) -> str:
        """The episode's own instruction, falling back to ``tasks.parquet``."""
        tasks = episode.get("tasks")
        if tasks is not None and len(tasks):
            return str(random.choice(list(tasks)))
        return self._tasks.get(int(self._row_task[row0]), "")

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
        from cosmos_framework.data.generator.action.latent_action_slots import (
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
        out.update(
            build_encoder_slots(
                self._latent_action,
                views,
                core_key=CORE_KEY,
                aux_keys=AUX_KEYS,
                camera_labels=[VIEW_PHRASE[k] for k in ALL_VIDEO_KEYS],
                episode_idx=episode_idx,
                start=offset,
                epoch=epoch,
                dataset_name="robodojo_sim",
                keep_view_override=list(keep) if self._match_encoder_views else None,
            )
        )
        return out


def layout_sentence_for(kept_keys: Sequence[str]) -> str:
    """The decoder's description of the composite it is actually being shown."""
    if len(kept_keys) == 1:
        return f"A single view from {VIEW_PHRASE[kept_keys[0]]}."
    top, rest = kept_keys[0], list(kept_keys[1:])
    if len(rest) == 1:
        return f"The top row is {VIEW_PHRASE[top]}. The bottom row is {VIEW_PHRASE[rest[0]]}."
    joined = (
        " The bottom row contains two horizontally concatenated views: on the left, {a}; on the "
        "right, {b}."
    )
    return f"The top row is {VIEW_PHRASE[top]}." + joined.format(
        a=VIEW_PHRASE[rest[0]], b=VIEW_PHRASE[rest[1]]
    )
