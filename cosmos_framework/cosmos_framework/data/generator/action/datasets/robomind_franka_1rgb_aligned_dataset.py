# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboMIND ``franka_1rgb`` in the aligned action layout -- 56 channels, single arm in RIGHT."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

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
    Pos,
    Rot,
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    ABS_RIGHT_SLICE,
    ALIGNED_WIDTH,
    blank_pose_channels,
    GripSignal,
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
    Schmitt,
    SCHMITT_RELEASE_FALL,
)
from cosmos_framework.data.generator.action.datasets.droid_aligned_dataset import (
    droid_shared_block,
    grip_channel,
)
from cosmos_framework.data.generator.action.datasets.robomind_franka_dataset import (
    DEFAULT_VIEW_HW,
    RoboMINDFrankaDataset,
)
from cosmos_framework.data.generator.action.latent_action_prompt import as_plain_dict
from cosmos_framework.data.generator.action.latent_action_slots import (
    build_encoder_slots,
    choose_present_slots,
    truncate_to_clip,
)
from cosmos_framework.data.generator.action.domain_utils import (
    EMBODIMENT_TO_RAW_ACTION_DIM,
    get_domain_id,
)
from cosmos_framework.data.generator.action.pose_utils import (
    compute_idle_frames,
    convert_rotation,
)

logger: logging.Logger = logging.getLogger(__name__)

_STATE_EE_FEATURE = "observation.states.end_effector"
_STATE_JOINT_FEATURE = "observation.states.joint_position"
_ACTION_JOINT_FEATURE = "actions.joint_position"

_CAMERA_LABEL = "Fixed third-person camera looking down at the Franka workspace"

_ARM_JOINTS = 7
_GRIPPER_COL = _ARM_JOINTS

_NATIVE_BLOCK_WIDTHS: tuple[tuple[str, int], ...] = (
    ("native_joint", _ARM_JOINTS),
    ("native_gripper", 1),
)

NATIVE_DIM: int = sum(width for _, width in _NATIVE_BLOCK_WIDTHS)

ROBOMIND_FRANKA_1RGB_ALIGNED_DOMAIN: str = "robomind_franka_1rgb_aligned"
ROBOMIND_FRANKA_1RGB_ACTION_DIM: int = SHARED_ACTION_DIM + NATIVE_DIM

ALIGNED_NAME: str = "robomind_franka_1rgb"
_NORMALIZER_DIR = normalizer_stats_dir()

_POSE_DIM: int = ACTION_BLOCK_BOUNDS["left_rot"][1] - ACTION_BLOCK_BOUNDS["left_pos"][0]
_POS_DIM: int = ACTION_BLOCK_BOUNDS["left_pos"][1] - ACTION_BLOCK_BOUNDS["left_pos"][0]

_ANCHOR_CACHE_MAX = 4096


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
NATIVE_GRIPPER: int = NATIVE_BOUNDS["native_gripper"][0]
GRIP_CHANNEL: int = ABS_RIGHT_SLICE.stop - 1

GRIP_INTENT_RULE: Schmitt = Schmitt(on=0.20, off=0.10, fall=SCHMITT_RELEASE_FALL)
GRIP_INIT_CLOSURE: float = 0.15


def robomind_franka_1rgb_aligned_components() -> list[Any]:
    """This member's 56 aligned-layout channels as ``ActionSpec`` components."""
    return [
        *shared_spec_blocks(),
        Joint(n=_NATIVE_BLOCK_WIDTHS[0][1], label="joint", prefix="native"),
        GripSignal("native_gripper"),
    ]


def robomind_franka_episode_grip_intent(
    command: np.ndarray, measured0: float, rule: Schmitt = GRIP_INTENT_RULE
) -> tuple[np.ndarray, bool]:
    """``([L] int8 intent, init)`` for ONE episode from its commanded closure ``joint_position[7]``."""
    init = float(measured0) >= GRIP_INIT_CLOSURE
    return episode_intent(np.asarray(command, dtype=np.float64), rule, init=init), init


def aligned_stats_path() -> Path:
    """The stats file this member normalises against."""
    return _NORMALIZER_DIR / f"{ALIGNED_NAME}_aligned_stats.json"


def check_robomind_franka_1rgb_aligned_registration() -> int:
    """Return the domain id, refusing to construct against a half-applied registration."""
    domain_id = get_domain_id(ROBOMIND_FRANKA_1RGB_ALIGNED_DOMAIN)
    for table_name, table in (
        ("domain_utils.EMBODIMENT_TO_RAW_ACTION_DIM", EMBODIMENT_TO_RAW_ACTION_DIM),
        ("aligned_action.ALIGNED_WIDTH", ALIGNED_WIDTH),
    ):
        if ROBOMIND_FRANKA_1RGB_ALIGNED_DOMAIN not in table:
            raise RuntimeError(
                f"{ROBOMIND_FRANKA_1RGB_ALIGNED_DOMAIN!r} is missing from {table_name}. Add "
                f'"{ROBOMIND_FRANKA_1RGB_ALIGNED_DOMAIN}": {ROBOMIND_FRANKA_1RGB_ACTION_DIM},'
            )
        if table[ROBOMIND_FRANKA_1RGB_ALIGNED_DOMAIN] != ROBOMIND_FRANKA_1RGB_ACTION_DIM:
            raise RuntimeError(
                f"{table_name}[{ROBOMIND_FRANKA_1RGB_ALIGNED_DOMAIN!r}] is "
                f"{table[ROBOMIND_FRANKA_1RGB_ALIGNED_DOMAIN]} but this member emits "
                f"{ROBOMIND_FRANKA_1RGB_ACTION_DIM} channels. At inference the served action is "
                "unpadded to the table's width, so the disagreement drops a trailing block "
                "silently."
            )
    return domain_id


def franka_grip_pose(ee6: np.ndarray) -> np.ndarray:
    """``[T, 6]`` RoboMIND franka flange pose -> ``[T, 9]`` grip-site ``pos + rot6d``, float64."""
    ee = np.atleast_2d(np.asarray(ee6, dtype=np.float64))
    if ee.shape[1] != 6:
        raise ValueError(f"ee6 must be [T, 6]; got {ee.shape}")
    filler = np.zeros(ee.shape[0], dtype=np.float64)
    return droid_shared_block(ee, filler).numpy()[:, :_POSE_DIM].astype(np.float64)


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


def _require(array: Any, shape: tuple[int, ...], name: str) -> None:
    values = np.asarray(array)
    if values.shape != shape:
        raise ValueError(f"{name} must have shape {shape}; got {values.shape}")
    if not np.all(np.isfinite(np.asarray(values, dtype=np.float64))):
        raise ValueError(f"{name} contains non-finite values")


def robomind_franka_1rgb_aligned_action(
    *,
    ee6: np.ndarray,
    gripper: np.ndarray,
    measured_joint: np.ndarray,
    native_joint: np.ndarray,
    anchor_ee6: np.ndarray,
    anchor_joint: np.ndarray,
    grip_intent: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble one sample: ``(action [T, 56], action_valid [T, 56])``, both float32."""
    ee = np.asarray(ee6, dtype=np.float64)
    n_rows = int(ee.shape[0])
    _require(ee, (n_rows, 6), "ee6")
    grip = np.asarray(gripper, dtype=np.float64).reshape(-1)
    _require(grip, (n_rows,), "gripper")
    _require(measured_joint, (n_rows, _ARM_JOINTS), "measured_joint")
    _require(native_joint, (n_rows, _ARM_JOINTS), "native_joint")
    _require(anchor_ee6, (6,), "anchor_ee6")
    _require(anchor_joint, (_ARM_JOINTS,), "anchor_joint")

    shared = droid_shared_block(ee, grip).numpy().astype(np.float32)
    pos, quat = _pose_to_pos_quat(shared[:, :_POSE_DIM])
    anchor_pose = franka_grip_pose(np.asarray(anchor_ee6, dtype=np.float64)[None, :])
    anchor_pos, anchor_quat = _pose_to_pos_quat(anchor_pose)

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
    if (
        rel.right_joint_overflow is not None
    ):  # pragma: no cover - a Panda has seven joints
        raise ValueError(
            "the RoboMIND franka reported more than seven joints, so the relative arm block "
            "overflowed. That cannot happen on a Franka Panda; the joint column is the wrong one "
            "-- `observation.states.joint_position` is [j0..j6, gripper] and the gripper must be "
            "sliced off before it gets here."
        )

    action = np.zeros((n_rows, ROBOMIND_FRANKA_1RGB_ACTION_DIM), dtype=np.float32)
    action[:, ABS_RIGHT_SLICE] = shared
    if grip_intent is None:
        mid = 0.5 * (GRIP_INTENT_RULE.on + GRIP_INTENT_RULE.off)
        action[:, GRIP_CHANNEL] = (grip >= mid).astype(np.float32)
    else:
        intent = np.asarray(grip_intent, dtype=np.float32).reshape(-1)
        _require(intent, (n_rows,), "grip_intent")
        action[:, GRIP_CHANNEL] = intent
    action[:, REL_SLICE] = rel.values
    action[:, NATIVE_JOINT_SLICE] = np.asarray(native_joint, dtype=np.float32)
    action[:, NATIVE_GRIPPER] = shared[:, -1]

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=False,
        abs_right=True,
        native_valid=np.ones((n_rows, NATIVE_DIM), dtype=np.float32),
    )
    return blank_pose_channels(action, valid, sides=("right",), parts=("pos",))


def robomind_franka_1rgb_episode_window(
    ee6: np.ndarray,
    state_joint: np.ndarray,
    cmd_joint: np.ndarray,
    offset: int,
    n_rows: int,
    frame_stride: int = 1,
    *,
    episode_intent: tuple[np.ndarray, bool] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One window of ONE episode -- the reader's and the stats row source's single path."""
    offset, n_rows, stride = int(offset), int(n_rows), int(frame_stride)
    ee_ep = np.asarray(ee6, dtype=np.float64)
    state_ep = np.asarray(state_joint, dtype=np.float64)
    cmd_ep = np.asarray(cmd_joint, dtype=np.float64)
    rows = offset + stride * np.arange(n_rows)
    state = state_ep[rows]
    cmd = cmd_ep[rows[:-1]]
    c, init = (
        robomind_franka_episode_grip_intent(
            cmd_ep[:, _GRIPPER_COL], float(state_ep[0, _GRIPPER_COL])
        )
        if episode_intent is None
        else episode_intent
    )
    frames = [offset - 1] + [offset + (k - 1) * stride for k in range(1, n_rows)]
    return robomind_franka_1rgb_aligned_action(
        ee6=ee_ep[rows],
        gripper=grip_channel(
            float(state[0, _GRIPPER_COL]), cmd[:, _GRIPPER_COL], n_rows
        ),
        measured_joint=state[:, :_ARM_JOINTS],
        native_joint=np.concatenate(
            [state[:1, :_ARM_JOINTS], cmd[:, :_ARM_JOINTS]], axis=0
        )[:n_rows],
        anchor_ee6=ee_ep[0],
        anchor_joint=state_ep[0, :_ARM_JOINTS],
        grip_intent=intent_at(c, frames, init=init),
    )


def idle_view_components() -> list[Any]:
    """The spec :func:`idle_view` is scored against -- 17 channels, right arm only."""
    return [
        Pos(prefix="right"),
        Rot("rot6d", prefix="right"),
        Gripper(prefix="right"),
        Joint(n=_ARM_JOINTS, label="joint", prefix="native"),
    ]


def idle_view(action: np.ndarray) -> np.ndarray:
    """``[T, 56]`` aligned action -> ``[T, 17]`` in the convention ``compute_idle_frames`` expects."""
    act = np.asarray(action, dtype=np.float64)
    if act.ndim != 2 or act.shape[1] != ROBOMIND_FRANKA_1RGB_ACTION_DIM:
        raise ValueError(
            f"action must be [T, {ROBOMIND_FRANKA_1RGB_ACTION_DIM}]; got {act.shape}"
        )
    n_rows = act.shape[0]
    right = act[:, ABS_RIGHT_SLICE]

    pos = right[:, :_POS_DIM]
    dpos = np.zeros_like(pos)
    dpos[1:] = pos[1:] - pos[:-1]

    rot = np.asarray(
        convert_rotation(
            right[:, _POS_DIM:_POSE_DIM], input_format="rot6d", output_format="matrix"
        ),
        dtype=np.float64,
    ).reshape(n_rows, 3, 3)
    drot = np.zeros((n_rows, 3, 3), dtype=np.float64)
    drot[0] = np.eye(3)
    if n_rows > 1:
        drot[1:] = np.einsum("nji,njk->nik", rot[:-1], rot[1:])
    drot6d = np.concatenate([drot[:, :, 0], drot[:, :, 1]], axis=-1)

    grip = act[:, NATIVE_GRIPPER : NATIVE_GRIPPER + 1]
    native = act[:, NATIVE_JOINT_SLICE]
    return np.concatenate([dpos, drot6d, grip, native], axis=-1).astype(np.float32)


class RoboMINDFranka1RGBAlignedDataset(RoboMINDFrankaDataset):
    """RoboMIND ``franka_1rgb`` emitting the 56-channel aligned action plus a per-channel mask."""

    _ALIGNED_NAME = ALIGNED_NAME

    def __init__(
        self,
        root: str,
        *,
        view_hw: tuple[int, int] = DEFAULT_VIEW_HW,
        latent_action: dict | None = None,
        **kwargs: Any,
    ) -> None:
        viewpoint = kwargs.pop("viewpoint", "third_person_view")
        if viewpoint != "third_person_view":
            raise ValueError(
                f"RoboMIND franka_1rgb declares exactly one camera "
                f"(observation.images.camera_top), so viewpoint={viewpoint!r} is undefined for "
                "it. Only 'third_person_view' is supported. franka_3rgb is the 3-camera "
                "collection -- see franka_1rgb_vs_3rgb_schema_report()."
            )
        kwargs.setdefault("action_normalization", None)
        kwargs["embodiment_type"] = "robomind-franka"
        super().__init__(root=root, viewpoint=viewpoint, view_hw=view_hw, **kwargs)
        self._latent_action = as_plain_dict(latent_action)
        self._core_key = self._image_features["top"]
        self._aux_keys: tuple[str, ...] = ()
        self._dp_epoch_hint = 0
        self._restamp_aligned_identity()
        self._emit_action_valid = True
        self._row_episode_cache: np.ndarray | None = None
        self._ep_start_cache: dict[int, int] | None = None
        self._window_starts_cache: np.ndarray | None = None
        self._anchor_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _restamp_aligned_identity(self) -> None:
        self._domain_name = ROBOMIND_FRANKA_1RGB_ALIGNED_DOMAIN
        self._domain_id = check_robomind_franka_1rgb_aligned_registration()
        self._aligned_stats_file = aligned_stats_path()
        self._embodiment_type_aligned = ROBOMIND_FRANKA_1RGB_ALIGNED_DOMAIN

    @property
    def action_dim(self) -> int:
        return ROBOMIND_FRANKA_1RGB_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*robomind_franka_1rgb_aligned_components())

    @classmethod
    def _stats_path(cls) -> Path:
        return aligned_stats_path()

    def load_action_stats(self) -> dict[str, torch.Tensor]:
        """This member's aligned-layout stats, not the parent reader's embodiment-specific file."""
        from cosmos_framework.data.generator.action.action_normalization import (
            load_action_stats,
        )

        return {
            key: torch.from_numpy(value).float()
            for key, value in load_action_stats(str(aligned_stats_path())).items()
        }

    @property
    def _row_episode(self) -> np.ndarray:
        """``[n_rows]`` episode index per flat row, built once per worker."""
        if self._row_episode_cache is None:
            self._row_episode_cache = np.asarray(
                [int(row["episode_index"]) for row in self._rows], dtype=np.int64
            )
        return self._row_episode_cache

    @property
    def _ep_starts(self) -> dict[int, int]:
        """``episode_index -> flat row index of that episode's FIRST frame``."""
        if self._ep_start_cache is None:
            episodes, starts = np.unique(self._row_episode, return_index=True)
            self._ep_start_cache = {
                int(ep): int(start) for ep, start in zip(episodes, starts)
            }
        return self._ep_start_cache

    @property
    def _window_starts(self) -> np.ndarray:
        """Every legal window-start row: inside ONE episode, with ``chunk_length + 1`` frames."""
        if self._window_starts_cache is None:
            _values, first, counts = np.unique(
                self._row_episode, return_index=True, return_counts=True
            )
            span = self._chunk_length * self._frame_stride
            starts = [
                np.arange(begin, begin + count - span, self._sample_stride)
                for begin, count in zip(first.tolist(), counts.tolist())
            ]
            self._window_starts_cache = (
                np.concatenate(starts) if starts else np.zeros(0, dtype=np.int64)
            )
            dropped = int(np.sum(counts <= span))
            if dropped:
                logger.info(
                    "robomind franka_1rgb: %d of %d episodes are shorter than %d frames and "
                    "contribute no window",
                    dropped,
                    len(_values),
                    span + 1,
                )
        return self._window_starts_cache

    def __len__(self) -> int:
        """Only in-episode windows, so this is below the parent's flat count."""
        return int(self._window_starts.shape[0])

    def _episode_anchor(self, episode_index: int) -> tuple[np.ndarray, np.ndarray]:
        """``(ee6[6], joint[7])`` at the EPISODE's first frame."""
        cached = self._anchor_cache.get(int(episode_index))
        if cached is not None:
            return cached
        start = self._ep_starts.get(int(episode_index))
        if start is None:  # pragma: no cover - every row carries a known episode
            raise KeyError(
                f"episode_index {episode_index} has no first row in the flat table"
            )
        row = self._rows[start]
        anchor = (
            np.asarray(row[_STATE_EE_FEATURE], dtype=np.float64).reshape(-1),
            np.asarray(row[_STATE_JOINT_FEATURE], dtype=np.float64).reshape(-1)[
                :_ARM_JOINTS
            ],
        )
        if (
            len(self._anchor_cache) >= _ANCHOR_CACHE_MAX
        ):  # pragma: no cover - 46 episodes
            self._anchor_cache.clear()
        self._anchor_cache[int(episode_index)] = anchor
        return anchor

    def _episode_grip_intent(self, episode_index: int) -> tuple[np.ndarray, bool]:
        """The episode's ``([L] intent, init)`` at the source rate, cached per worker."""

        def build() -> tuple[np.ndarray, bool]:
            start = self._ep_starts[int(episode_index)]
            stop = start
            while stop < len(self._rows) and int(
                self._rows[stop]["episode_index"]
            ) == int(episode_index):
                stop += 1
            rows = self._rows[start:stop]
            command = np.asarray(
                [
                    np.asarray(r[_ACTION_JOINT_FEATURE]).reshape(-1)[_GRIPPER_COL]
                    for r in rows
                ],
                dtype=np.float64,
            )
            measured0 = float(
                np.asarray(rows[0][_STATE_JOINT_FEATURE]).reshape(-1)[_GRIPPER_COL]
            )
            return robomind_franka_episode_grip_intent(command, measured0)

        cache = getattr(self, "_grip_cache", None)
        if cache is None:
            cache = self._grip_cache = EpisodeIntentCache()
        return cache.get(int(episode_index), build)

    def _episode_arrays(
        self, episode_index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The episode's ``(ee6 [L, 6], state joints [L, 8], commanded joints [L, 8])`` float64, cached per worker."""

        def build() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            start = self._ep_starts[int(episode_index)]
            stop = start
            while stop < len(self._rows) and int(
                self._rows[stop]["episode_index"]
            ) == int(episode_index):
                stop += 1
            rows = self._rows[start:stop]
            ee6, state_joint, cmd_joint = (
                np.asarray([r[feature] for r in rows], dtype=np.float64)
                for feature in (
                    _STATE_EE_FEATURE,
                    _STATE_JOINT_FEATURE,
                    _ACTION_JOINT_FEATURE,
                )
            )
            return ee6, state_joint, cmd_joint

        cache = getattr(self, "_episode_array_cache", None)
        if cache is None:
            cache = self._episode_array_cache = EpisodeIntentCache(maxsize=256)
        return cache.get(int(episode_index), build)

    def window_grip_intent(self, row_idx: int, episode_index: int) -> np.ndarray:
        """``[chunk_length + 1]``: row 0 at ``t0 - 1``, row k at ``t0 + (k - 1) * stride``."""
        c, init = self._episode_grip_intent(episode_index)
        f0 = int(row_idx) - self._ep_starts[int(episode_index)]
        s = int(self._frame_stride)
        frames = [f0 - 1] + [f0 + (k - 1) * s for k in range(1, self._chunk_length + 1)]
        return intent_at(c, frames, init=init)

    def _compute_idle_frames(self, action: torch.Tensor) -> int:
        """Score a right-arm-only, framewise view."""
        view = idle_view(
            action.detach().cpu().numpy() if torch.is_tensor(action) else action
        )
        return compute_idle_frames(
            view,
            build_action_spec(*idle_view_components()),
            eps_t=5e-3 / self._fps,
            eps_r=np.deg2rad(1.5) / self._fps,
            eps_g=1e-2,
            joint_threshold=5e-3 / self._fps,
            min_streak=3,
        )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        mode = self._choose_mode()
        row_idx = int(self._window_starts[int(idx)])
        n_rows = self._chunk_length + 1
        observation_rows = self._window_rows(row_idx)
        if len(observation_rows) < n_rows:  # pragma: no cover - guarded by __len__
            raise IndexError(
                f"index {idx} yields {len(observation_rows)} rows, need {n_rows}"
            )

        episode_index = int(observation_rows[0]["episode_index"])
        episode = self._episodes[episode_index]
        task = self._tasks[int(observation_rows[0]["task_index"])]
        ai_caption = random.choice(
            [part.strip() for part in task.split(" | ") if part.strip()] or [task]
        )

        video = self._load_single_video(episode, observation_rows)

        values, valid = robomind_franka_1rgb_episode_window(
            *self._episode_arrays(episode_index),
            row_idx - self._ep_starts[episode_index],
            n_rows,
            self._frame_stride,
            episode_intent=self._episode_grip_intent(episode_index),
        )
        action = torch.from_numpy(values)
        action_valid = torch.from_numpy(valid)

        offset = row_idx - self._ep_starts[episode_index]
        _t_clip, _views, action = truncate_to_clip(
            self._latent_action,
            {self._core_key: video},
            action,
            episode_index,
            offset,
            self._dp_epoch_hint,
        )
        video = _views[self._core_key]
        action_valid = action_valid[: int(action.shape[0])]

        extras: dict[str, Any] = {"action_valid": action_valid}
        if self._latent_action is not None:
            extras["latent_action_present"] = torch.tensor(
                choose_present_slots(
                    self._latent_action, episode_index, offset, self._dp_epoch_hint
                ),
                dtype=torch.bool,
            )
            extras.update(
                build_encoder_slots(
                    self._encoder_cfg(),
                    {self._core_key: video},
                    core_key=self._core_key,
                    aux_keys=self._aux_keys,
                    camera_labels=[_CAMERA_LABEL],
                    episode_idx=episode_index,
                    start=offset,
                    epoch=self._dp_epoch_hint,
                    dataset_name="RoboMINDFranka1RGB",
                )
            )

        return self._build_result(
            mode=mode,
            video=video,
            action=action,
            ai_caption=ai_caption,
            **extras,
        )

    def _encoder_cfg(self) -> dict[str, Any]:
        """The encoder config for THIS sample, ``num_aux_views`` DERIVED from our own cameras."""
        return {
            **(self._latent_action or {}),
            "num_aux_views": 2 * len(self._aux_keys),
        }


__all__ = [
    "ALIGNED_NAME",
    "NATIVE_DIM",
    "NATIVE_JOINT_SLICE",
    "ROBOMIND_FRANKA_1RGB_ACTION_DIM",
    "ROBOMIND_FRANKA_1RGB_ALIGNED_DOMAIN",
    "RoboMINDFranka1RGBAlignedDataset",
    "check_robomind_franka_1rgb_aligned_registration",
    "franka_grip_pose",
    "idle_view",
    "idle_view_components",
    "robomind_franka_1rgb_episode_window",
    "robomind_franka_1rgb_aligned_action",
    "robomind_franka_1rgb_aligned_components",
    "aligned_stats_path",
]
