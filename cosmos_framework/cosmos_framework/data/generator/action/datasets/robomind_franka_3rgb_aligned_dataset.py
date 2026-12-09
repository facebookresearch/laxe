# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboMIND ``franka_3rgb`` in the aligned action layout -- 56 channels, single arm in RIGHT."""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from cosmos_framework.data.generator.action.action_normalization import (
    load_action_stats as _load_action_stats_file,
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
from cosmos_framework.data.generator.action.datasets.aligned_gripper import (
    episode_intent,
    EpisodeIntentCache,
    intent_at,
    Schmitt,
    SCHMITT_RELEASE_FALL,
)
from cosmos_framework.data.generator.action.datasets.cosmos3_action_lerobot import (
    ActionSpec,
    build_action_spec,
    Joint,
)
from cosmos_framework.data.generator.action.datasets.robomind_franka_dataset import (
    _ACTION_FEATURE,
    _STATE_FEATURE,
    DEFAULT_VIEW_HW,
    RoboMINDFrankaDataset,
)
from cosmos_framework.data.generator.action.latent_action_slots import truncate_to_clip
from cosmos_framework.data.generator.action.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.pose_utils import convert_rotation
from cosmos_framework.data.generator.action.tool_frames import (
    ROBOMIND_FRANKA_3RGB_ROBOTIQ_2F85,
    ROBOTIQ_ON_FLANGE_ROT_DEG,
)
from cosmos_framework.data.generator.action.view_composite import (
    choose_view_subset,
    composite_views,
    label_for,
    PANEL_HW,
    VIEW_POLICIES,
)
from scipy.spatial.transform import Rotation

logger: logging.Logger = logging.getLogger(__name__)

_JOINT_STATE_FEATURE: str = "observation.states.joint_position"

_N_ARM_JOINTS: int = 7
_GRIPPER_COLUMN: int = 7

CAM_ASPECT: dict[str, float] = {"top": 16 / 9, "left": 4 / 3, "right": 4 / 3}

VIEW_NAMES: tuple[str, ...] = tuple(CAM_ASPECT)

AUX_NAMES: tuple[str, ...] = VIEW_NAMES[1:]

VIEW_PHRASE: dict[str, str] = {
    "top": "a third-person camera above the single-arm Franka robot, looking down at the workspace",
    "left": "a camera looking at the scene from the left side",
    "right": "a camera looking at the scene from the right side",
}

ALL_VIEWS_SENTENCE: str = (
    "The top row shows a third-person perspective looking towards the single-arm "
    "Franka robot from above. The bottom-left view looks at the scene from the left "
    "side, and the bottom-right view looks at the scene from the right side."
)

_SINGLE_VIEWPOINT: dict[str, str] = dict.fromkeys(VIEW_NAMES, "third_person_view")

TOOL_ROT_DEG: float = -ROBOTIQ_ON_FLANGE_ROT_DEG
TOOL_OFFSET_M: np.ndarray = np.array(
    ROBOMIND_FRANKA_3RGB_ROBOTIQ_2F85.offset, dtype=np.float64
)

_NATIVE_BLOCK_WIDTHS: tuple[tuple[str, int], ...] = (
    ("native_joint", _N_ARM_JOINTS),
    ("native_gripper", 1),
)

NATIVE_DIM: int = sum(width for _, width in _NATIVE_BLOCK_WIDTHS)
ROBOMIND_FRANKA_3RGB_ACTION_DIM: int = SHARED_ACTION_DIM + NATIVE_DIM

MEMBER_KEY: str = "robomind_franka_3rgb"
ROBOMIND_FRANKA_3RGB_ALIGNED_DOMAIN: str = ALIGNED_DOMAIN.get(
    MEMBER_KEY, f"{MEMBER_KEY}_aligned"
)
ROBOMIND_FRANKA_3RGB_STATS_FILENAME: str = (
    f"{ROBOMIND_FRANKA_3RGB_ALIGNED_DOMAIN}_stats.json"
)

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
NATIVE_GRIPPER: int = NATIVE_BOUNDS["native_gripper"][0]
GRIP_CHANNEL: int = ABS_RIGHT_SLICE.stop - 1

GRIP_INTENT_RULE: Schmitt = Schmitt(on=0.20, off=0.10, fall=SCHMITT_RELEASE_FALL)
GRIP_INIT_CLOSURE: float = 0.15

_ANCHOR_CACHE_MAX: int = 8192


def robomind_franka_3rgb_aligned_components() -> list[Any]:
    """This member's 56 aligned-layout channels as ``ActionSpec`` components."""
    return [
        *shared_spec_blocks(),
        Joint(n=_N_ARM_JOINTS, label="joint", prefix="native"),
        GripSignal("native_gripper"),
    ]


def robomind_franka_3rgb_episode_grip_intent(
    command: np.ndarray, measured0: float
) -> tuple[np.ndarray, bool]:
    """``([L] int8 intent, init)`` for ONE episode from its commanded closure ``joint_position[7]``."""
    init = float(robomind_gripper_closure(measured0)) >= GRIP_INIT_CLOSURE
    x = robomind_gripper_closure(np.asarray(command, dtype=np.float64))
    return episode_intent(x, GRIP_INTENT_RULE, init=init), init


def layout_sentence_for(kept: Sequence[str]) -> str:
    """The decoder's description of the composite it is ACTUALLY being shown."""
    if len(kept) == len(VIEW_NAMES):
        return ALL_VIEWS_SENTENCE
    if len(kept) == 1:
        return f"A single view from {VIEW_PHRASE[kept[0]]}."
    return (
        f"The top row is {VIEW_PHRASE[kept[0]]}. "
        f"The bottom row is {VIEW_PHRASE[kept[1]]}."
    )


def _rot_z(deg: float) -> np.ndarray:
    """Rotation of ``deg`` about z, as a ``[3, 3]`` matrix."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def robomind_grip_pose(ee6: np.ndarray) -> np.ndarray:
    """``[T, 6]`` ``end_effector`` (flange, xyz + extrinsic-xyz Euler) -> ``[T, 9]`` grip-site."""
    ee = np.atleast_2d(np.asarray(ee6, dtype=np.float64))
    if ee.shape[-1] != 6:
        raise ValueError(f"ee6 must be [T, 6]; got {ee.shape}")
    r_flange = Rotation.from_euler("xyz", ee[:, 3:6]).as_matrix()
    r_grip = r_flange @ _rot_z(TOOL_ROT_DEG)
    p_grip = ee[:, :3] + np.einsum("nij,j->ni", r_flange, TOOL_OFFSET_M)
    rot6d = np.concatenate([r_grip[:, :, 0], r_grip[:, :, 1]], axis=-1)
    return np.concatenate([p_grip, rot6d], axis=-1)


def robomind_gripper_closure(raw: np.ndarray | float) -> np.ndarray:
    """``joint_position[:, 7]`` -> gripper CLOSURE in ``[0, 1]``, 0 = open and 1 = closed."""
    return np.clip(np.asarray(raw, dtype=np.float64), 0.0, 1.0)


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


def robomind_franka_3rgb_aligned_action(
    *,
    grip_pose: np.ndarray,
    gripper: np.ndarray,
    native_joint: np.ndarray,
    measured_joint: np.ndarray,
    anchor_pose: np.ndarray,
    anchor_joint: np.ndarray,
    grip_intent: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble one sample: ``(action [T, 56], action_valid [T, 56])``, both float32."""
    pose = np.asarray(grip_pose, dtype=np.float64)
    n_rows = int(pose.shape[0])
    _require(pose, (n_rows, _POSE_DIM), "grip_pose")
    grip = np.asarray(gripper, dtype=np.float64).reshape(-1)
    _require(grip, (n_rows,), "gripper")
    _require(native_joint, (n_rows, _N_ARM_JOINTS), "native_joint")
    _require(measured_joint, (n_rows, _N_ARM_JOINTS), "measured_joint")
    _require(anchor_pose, (_POSE_DIM,), "anchor_pose")
    _require(anchor_joint, (_N_ARM_JOINTS,), "anchor_joint")

    pos, quat = _pose_to_pos_quat(pose)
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
    if (
        rel.right_joint_overflow is not None
    ):  # pragma: no cover - a Panda has seven joints
        raise ValueError(
            "the relative arm block overflowed seven joints. RoboMIND's franka_3rgb is a 7-DoF "
            "Panda plus one gripper column; the joint column is the wrong column."
        )

    action = np.zeros((n_rows, ROBOMIND_FRANKA_3RGB_ACTION_DIM), dtype=np.float32)
    closure = robomind_gripper_closure(grip).astype(np.float32)
    action[:, ABS_RIGHT_SLICE] = np.concatenate(
        [pose, closure.reshape(-1, 1)], axis=-1
    ).astype(np.float32)
    if grip_intent is None:
        mid = 0.5 * (GRIP_INTENT_RULE.on + GRIP_INTENT_RULE.off)
        action[:, GRIP_CHANNEL] = (closure >= mid).astype(np.float32)
    else:
        intent = np.asarray(grip_intent, dtype=np.float32).reshape(-1)
        _require(intent, (n_rows,), "grip_intent")
        action[:, GRIP_CHANNEL] = intent
    action[:, REL_SLICE] = rel.values
    action[:, NATIVE_JOINT_SLICE] = np.asarray(native_joint, dtype=np.float32)
    action[:, NATIVE_GRIPPER] = closure

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=False,
        abs_right=True,
        native_valid=np.ones((n_rows, NATIVE_DIM), dtype=np.float32),
    )
    return action, valid


def robomind_franka_3rgb_episode_window(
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
        robomind_franka_3rgb_episode_grip_intent(
            cmd_ep[:, _GRIPPER_COLUMN], float(state_ep[0, _GRIPPER_COLUMN])
        )
        if episode_intent is None
        else episode_intent
    )
    frames = [offset - 1] + [offset + (k - 1) * stride for k in range(1, n_rows)]
    return robomind_franka_3rgb_aligned_action(
        grip_pose=robomind_grip_pose(ee_ep[rows]),
        gripper=grip_channel(
            robomind_gripper_closure(state[0, _GRIPPER_COLUMN]),
            robomind_gripper_closure(cmd[:, _GRIPPER_COLUMN]),
            n_rows,
        ),
        native_joint=np.concatenate(
            [state[:1, :_N_ARM_JOINTS], cmd[:, :_N_ARM_JOINTS]], axis=0
        )[:n_rows],
        measured_joint=state[:, :_N_ARM_JOINTS],
        anchor_pose=robomind_grip_pose(ee_ep[:1])[0],
        anchor_joint=state_ep[0, :_N_ARM_JOINTS],
        grip_intent=intent_at(c, frames, init=init),
    )


class RoboMINDFranka3RGBAlignedDataset(RoboMINDFrankaDataset):
    """RoboMIND ``franka_3rgb`` emitting the 56-channel aligned action plus ``action_valid``."""

    AUX_ASPECT: float = 4 / 3

    SLOTS_ARE_DECODER_TILES: bool = True

    _ALIGNED_NAME = MEMBER_KEY

    def __init__(
        self,
        root: str,
        *args: Any,
        action_normalization: str | None = None,
        view_hw: tuple[int, int] = DEFAULT_VIEW_HW,
        view_policy: str = "all",
        p_single_view: float = 0.5,
        match_encoder_views: bool = True,
        latent_action: dict | None = None,
        **kwargs: Any,
    ) -> None:
        if view_policy not in VIEW_POLICIES:
            raise ValueError(
                f"view_policy must be one of {VIEW_POLICIES}, got {view_policy!r}"
            )
        kwargs.pop("embodiment_type", None)
        super().__init__(
            root,
            *args,
            embodiment_type="robomind-franka",
            action_normalization=action_normalization,
            view_hw=view_hw,
            **kwargs,
        )
        if tuple(self._image_features) != VIEW_NAMES:
            raise AssertionError(
                f"the parent's camera order is {tuple(self._image_features)}, not {VIEW_NAMES}. "
                "Index 0 must be the core (`camera_top`), and CAM_ASPECT is keyed by these names."
            )
        self._view_policy = view_policy
        self._p_single_view = float(p_single_view)
        self._match_encoder_views = bool(match_encoder_views)
        self._latent_action = latent_action
        self._check_latent_action_cfg()
        self._restamp_aligned_identity()
        self._emit_action_valid = True
        self._window_starts_cache: np.ndarray | None = None
        self._ep_starts_cache: dict[int, int] | None = None
        self._anchor_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._pending_action_valid: torch.Tensor | None = None

    def _check_latent_action_cfg(self) -> None:
        """Everything about the latent-action config that can be decided before the first sample."""
        cfg = self._latent_action
        if cfg is None:
            return
        if self._viewpoint != "concat_view":
            raise ValueError(
                f"{MEMBER_KEY}: latent_action needs viewpoint='concat_view'; got "
                f"{self._viewpoint!r}. The single-video branch decodes one camera and emits no "
                "encoder slots, so this member's rank would skip the encoder's collectives on those "
                "samples while every other rank runs them -- a hang, not an error."
            )
        want_aux = 2 * len(AUX_NAMES)
        n_aux = int(cfg.get("num_aux_views", 0) or 0)
        if n_aux != want_aux:
            raise ValueError(
                f"latent_action.num_aux_views={n_aux}, but {MEMBER_KEY} always has exactly "
                f"{len(AUX_NAMES)} auxiliary cameras ({', '.join(AUX_NAMES)}), so the only "
                f"coherent value is {want_aux}. This dataset does not READ the number -- it "
                "derives its own from AUX_NAMES -- but `text_tokenizer` still sizes the per-camera "
                "`present` keys from it, so a wrong value here mispairs cameras to prompt channels."
            )
        if self._view_policy == "uniform_cardinality":
            raise ValueError(
                f"{MEMBER_KEY}: view_policy='uniform_cardinality' cannot feed the latent action encoder. "
                "It draws strict subsets (2 of 3 cameras), which have no canonical decoder tiling "
                "-- the panel would land in slot 1 and the prompt would reserve a tile's tokens "
                "for it. Use 'single_or_all', 'single_core_or_all' or 'all'."
            )
        if self._match_encoder_views and n_aux and not cfg.get("per_view_drop"):
            raise ValueError(
                f"{MEMBER_KEY}: match_encoder_views=True needs latent_action.per_view_drop=True. "
                "The prompt schema groups every auxiliary camera into ONE channel otherwise, so it "
                "renders all the aux views or none while the pixels follow the per-camera draw -- "
                "a run/image count mismatch that only surfaces in the encoder's forward."
            )
        if self.SLOTS_ARE_DECODER_TILES and not cfg.get("frame_hw"):
            raise ValueError(
                f"{MEMBER_KEY}: latent_action.frame_hw is unset. This dataset ships per-sample "
                "`encoder_slot_tiles`, so its value is not used, but the key must be present or "
                "`text_tokenizer` skips the interval view-sizing block and resizes by the "
                "`*_max_pixels` path instead."
            )
        cfg_frames = cfg.get("num_frames")
        if cfg_frames is not None and int(cfg_frames) != self._chunk_length + 1:
            raise ValueError(
                f"latent_action.num_frames={int(cfg_frames)} but chunk_length="
                f"{self._chunk_length} yields {self._chunk_length + 1} observation frames. "
                "Nothing else cross-checks these two, and they disagree only inside the first "
                "forward."
            )

    def _restamp_aligned_identity(self) -> None:
        """Stamp the aligned-layout domain and stats file."""
        name = ROBOMIND_FRANKA_3RGB_ALIGNED_DOMAIN
        self._domain_name = name
        self._domain_id = get_domain_id(name)
        self._aligned_stats_file = self._normalizer_path()
        if hasattr(self, "_embodiment_type"):
            self._embodiment_type = name

    def _normalizer_path(self) -> Path:
        return normalizer_stats_dir() / ROBOMIND_FRANKA_3RGB_STATS_FILENAME

    @classmethod
    def _stats_path(cls) -> Path:
        return normalizer_stats_dir() / ROBOMIND_FRANKA_3RGB_STATS_FILENAME

    def load_action_stats(self) -> dict[str, torch.Tensor]:
        """This instance's aligned-layout stats file, not the parent's embodiment-specific one."""
        return {
            key: torch.from_numpy(value).float()
            for key, value in _load_action_stats_file(
                str(self._aligned_stats_file)
            ).items()
        }

    @property
    def action_dim(self) -> int:
        return ROBOMIND_FRANKA_3RGB_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*robomind_franka_3rgb_aligned_components())

    @property
    def _ep_starts(self) -> dict[int, int]:
        """``episode_index -> the row of its first frame`` in ``self._rows``."""
        if self._ep_starts_cache is None:
            episodes = np.asarray(
                [int(row["episode_index"]) for row in self._rows], dtype=np.int64
            )
            values, first = np.unique(episodes, return_index=True)
            self._ep_starts_cache = {
                int(v): int(i) for v, i in zip(values.tolist(), first.tolist())
            }
        return self._ep_starts_cache

    @property
    def _window_starts(self) -> np.ndarray:
        """Every legal window-start row: inside one episode, with ``chunk_length + 1`` frames."""
        if self._window_starts_cache is None:
            episodes = np.asarray(
                [int(row["episode_index"]) for row in self._rows], dtype=np.int64
            )
            values, first, counts = np.unique(
                episodes, return_index=True, return_counts=True
            )
            span = self._chunk_length * self._frame_stride
            need = span + 1
            starts = [
                np.arange(begin, begin + count - span, self._sample_stride)
                for begin, count in zip(first.tolist(), counts.tolist())
            ]
            self._window_starts_cache = (
                np.concatenate(starts) if starts else np.zeros(0, dtype=np.int64)
            )
            dropped = int(np.sum(counts < need))
            if dropped:
                logger.info(
                    "robomind franka_3rgb: %d of %d episodes are shorter than %d frames and "
                    "contribute no window",
                    dropped,
                    len(values),
                    need,
                )
        return self._window_starts_cache

    def __len__(self) -> int:
        return int(self._window_starts.shape[0])

    def _episode_anchor(self, episode_index: int) -> tuple[np.ndarray, np.ndarray]:
        """``(pose9, joint7)`` for one episode, from its FIRST row."""
        cached = self._anchor_cache.get(episode_index)
        if cached is not None:
            return cached
        row = self._rows[self._ep_starts[episode_index]]
        ee6 = np.asarray(row[_STATE_FEATURE], dtype=np.float64).reshape(1, -1)
        joint = np.asarray(row[_JOINT_STATE_FEATURE], dtype=np.float64).reshape(-1)
        anchor = (robomind_grip_pose(ee6)[0], joint[:_N_ARM_JOINTS])
        if len(self._anchor_cache) < _ANCHOR_CACHE_MAX:
            self._anchor_cache[episode_index] = anchor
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
                    np.asarray(r[_ACTION_FEATURE]).reshape(-1)[_GRIPPER_COLUMN]
                    for r in rows
                ],
                dtype=np.float64,
            )
            measured0 = float(
                np.asarray(rows[0][_JOINT_STATE_FEATURE]).reshape(-1)[_GRIPPER_COLUMN]
            )
            return robomind_franka_3rgb_episode_grip_intent(command, measured0)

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
                for feature in (_STATE_FEATURE, _JOINT_STATE_FEATURE, _ACTION_FEATURE)
            )
            return ee6, state_joint, cmd_joint

        cache = getattr(self, "_episode_array_cache", None)
        if cache is None:
            cache = self._episode_array_cache = EpisodeIntentCache(maxsize=256)
        return cache.get(int(episode_index), build)

    def window_grip_intent(
        self, row_idx: int, episode_index: int, n_rows: int
    ) -> np.ndarray:
        """``[n_rows]``: row 0 at ``t0 - 1``, row k at ``t0 + (k - 1) * stride``."""
        c, init = self._episode_grip_intent(episode_index)
        f0 = int(row_idx) - self._ep_starts[int(episode_index)]
        s = int(self._frame_stride)
        frames = [f0 - 1] + [f0 + (k - 1) * s for k in range(1, n_rows)]
        return intent_at(c, frames, init=init)

    def _aligned_rows(
        self, observation_rows: list[dict[str, Any]], row_idx: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(action [n, 56], action_valid [n, 56])`` for one already-sliced window."""
        n = len(observation_rows)
        if row_idx is not None:
            episode_index = int(self._rows[int(row_idx)]["episode_index"])
            return robomind_franka_3rgb_episode_window(
                *self._episode_arrays(episode_index),
                int(row_idx) - self._ep_starts[episode_index],
                n,
                self._frame_stride,
                episode_intent=self._episode_grip_intent(episode_index),
            )
        ee6 = np.asarray(
            [row[_STATE_FEATURE] for row in observation_rows], dtype=np.float64
        )
        state_joint = np.asarray(
            [row[_JOINT_STATE_FEATURE] for row in observation_rows], dtype=np.float64
        )
        cmd_joint = np.asarray(
            [row[_ACTION_FEATURE] for row in observation_rows[: n - 1]],
            dtype=np.float64,
        )

        grip_pose = robomind_grip_pose(ee6)
        gripper = grip_channel(
            robomind_gripper_closure(state_joint[0, _GRIPPER_COLUMN]),
            robomind_gripper_closure(cmd_joint[:, _GRIPPER_COLUMN]),
            n,
        )
        native_joint = np.concatenate(
            [state_joint[:1, :_N_ARM_JOINTS], cmd_joint[:, :_N_ARM_JOINTS]], axis=0
        )[:n]
        episode_index = int(observation_rows[0]["episode_index"])
        anchor_pose, anchor_joint = self._episode_anchor(episode_index)
        return robomind_franka_3rgb_aligned_action(
            grip_pose=grip_pose,
            gripper=gripper,
            native_joint=native_joint,
            measured_joint=state_joint[:, :_N_ARM_JOINTS],
            anchor_pose=anchor_pose,
            anchor_joint=anchor_joint,
        )

    def _draw_views(self, episode_index: int, offset: int) -> tuple[bool, ...]:
        """One flag per camera of :data:`VIEW_NAMES`, for this sample."""
        return choose_view_subset(
            self._view_policy,
            len(VIEW_NAMES),
            episode_idx=int(episode_index),
            start=int(offset),
            epoch=int(getattr(self, "_dp_epoch_hint", 0)),
            p_single=self._p_single_view,
        )

    def _panel_hw(self, name: str) -> tuple[int, int]:
        """The full-size panel for the camera that landed in SLOT 0 of this draw."""
        if name == VIEW_NAMES[0]:
            return self._view_hw
        return PANEL_HW[label_for(CAM_ASPECT[name])]

    def _resize_to(self, frames: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        """``[T, C, h, w]`` -> ``[T, C, *hw]``; a no-op when already there."""
        height, width = hw
        if tuple(frames.shape[-2:]) == (height, width):
            return frames
        return torch.nn.functional.interpolate(
            frames, size=(height, width), mode="bilinear", align_corners=False
        )

    def _composite_for(
        self,
        frames: dict[str, torch.Tensor],
        kept: tuple[str, ...],
    ) -> torch.Tensor:
        """Render exactly the cameras ``kept``: slot 0 as the panel, the rest tiled underneath."""
        return composite_views(
            self._resize_to(frames[kept[0]], self._panel_hw(kept[0])),
            [frames[name] for name in kept[1:]],
            aux_aspect=self.AUX_ASPECT if len(kept) > 1 else None,
        )

    def _encoder_slot_sizes(
        self, kept: Sequence[str]
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """``(panel_hw, tile_hw)`` THIS draw renders, from the compositor's OWN helper."""
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            aux_row_height,
        )

        panel = self._panel_hw(kept[0])
        k = len(kept) - 1
        if k <= 0:
            return panel, panel
        row_h = aux_row_height(panel[0], panel[1], k, self.AUX_ASPECT)
        return panel, (int(row_h), int(panel[1] // k))

    @staticmethod
    def _blank_like(frames: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        """A ``[T, C, h, w]`` stand-in for a camera the ENCODER was told not to look at."""
        return frames.new_zeros((1, frames.shape[1], int(hw[0]), int(hw[1]))).expand(
            frames.shape[0], -1, -1, -1
        )

    def _encoder_extras(
        self,
        frames: dict[str, torch.Tensor],
        keep: tuple[bool, ...],
        episode_index: int,
        offset: int,
        *,
        kept: tuple[str, ...],
    ) -> dict[str, Any]:
        """The ``encoder_*`` keys, or none at all."""
        if self._latent_action is None:
            return {}
        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            build_encoder_slots,
            choose_present_slots,
        )

        epoch = int(getattr(self, "_dp_epoch_hint", 0))
        panel_name = kept[0]
        panel_hw, tile_hw = self._encoder_slot_sizes(kept)
        withheld: set[str] = (
            {name for name, on in zip(VIEW_NAMES, keep) if not on}
            if self._match_encoder_views
            else set()
        )
        encoder_views = frames
        uniform = {
            name: (
                self._blank_like(view, panel_hw if name == panel_name else tile_hw)
                if name in withheld
                else self._resize_to(view, panel_hw if name == panel_name else tile_hw)
            )
            for name, view in encoder_views.items()
        }
        out: dict[str, Any] = {
            "latent_action_present": torch.tensor(
                choose_present_slots(self._latent_action, episode_index, offset, epoch),
                dtype=torch.bool,
            ),
        }
        aux_keys = tuple(AUX_NAMES)
        encoder_cfg = {**self._latent_action, "num_aux_views": 2 * len(aux_keys)}
        out.update(
            build_encoder_slots(
                encoder_cfg,
                uniform,
                core_key=VIEW_NAMES[0],
                aux_keys=aux_keys,
                camera_labels=[VIEW_PHRASE[name] for name in VIEW_NAMES],
                episode_idx=episode_index,
                start=offset,
                epoch=epoch,
                dataset_name=MEMBER_KEY,
                keep_view_override=list(keep) if self._match_encoder_views else None,
                slots_are_decoder_tiles=self.SLOTS_ARE_DECODER_TILES,
            )
        )
        return out

    def __getitem__(self, idx: int) -> dict[str, Any]:
        mode = self._choose_mode()
        row_idx = int(self._window_starts[int(idx)])
        observation_rows = self._window_rows(row_idx)

        episode_index = int(observation_rows[0]["episode_index"])
        episode = self._episodes[episode_index]
        task = self._tasks[int(observation_rows[0]["task_index"])]
        ai_caption = random.choice(
            [part.strip() for part in task.split(" | ") if part.strip()] or [task]
        )

        values, valid = self._aligned_rows(observation_rows, row_idx)
        action = torch.from_numpy(values)
        action_valid = torch.from_numpy(valid)

        extras: dict[str, Any] = {}
        kept: tuple[str, ...] = ()
        if self._viewpoint == "concat_view":
            offset = row_idx - self._ep_starts[episode_index]
            frames = self._decode_views(episode, observation_rows)
            _t_clip, frames, action = truncate_to_clip(
                self._latent_action,
                frames,
                action,
                episode_index,
                offset,
                int(getattr(self, "_dp_epoch_hint", 0)),
            )
            action_valid = action_valid[: action.shape[0]]
            keep = self._draw_views(episode_index, offset)
            kept = tuple(name for name, on in zip(VIEW_NAMES, keep) if on)
            video = self._composite_for(frames, kept)
            extras["additional_view_description"] = layout_sentence_for(kept)
            extras.update(
                self._encoder_extras(frames, keep, episode_index, offset, kept=kept)
            )
        else:
            video = self._load_single_video(episode, observation_rows)

        self._pending_action_valid = action_valid
        result = self._build_result(
            mode=mode,
            video=video,
            action=action,
            ai_caption=ai_caption,
            **extras,
        )
        if len(kept) == 1:
            result["viewpoint"] = _SINGLE_VIEWPOINT[kept[0]]
        return result

    def _build_result(self, **kw: Any) -> dict[str, Any]:
        valid = self._pending_action_valid
        if valid is None:  # pragma: no cover - __getitem__ always sets it first
            raise RuntimeError("_build_result called before __getitem__ built the mask")
        self._pending_action_valid = None
        kw["action_valid"] = valid
        return super()._build_result(**kw)


__all__ = [
    "ALL_VIEWS_SENTENCE",
    "AUX_NAMES",
    "CAM_ASPECT",
    "VIEW_NAMES",
    "VIEW_PHRASE",
    "layout_sentence_for",
    "NATIVE_BOUNDS",
    "NATIVE_DIM",
    "NATIVE_JOINT_SLICE",
    "MEMBER_KEY",
    "ROBOMIND_FRANKA_3RGB_ACTION_DIM",
    "ROBOMIND_FRANKA_3RGB_ALIGNED_DOMAIN",
    "ROBOMIND_FRANKA_3RGB_STATS_FILENAME",
    "RoboMINDFranka3RGBAlignedDataset",
    "TOOL_OFFSET_M",
    "TOOL_ROT_DEG",
    "robomind_franka_3rgb_episode_window",
    "robomind_franka_3rgb_aligned_action",
    "robomind_franka_3rgb_aligned_components",
    "robomind_grip_pose",
    "robomind_gripper_closure",
]
