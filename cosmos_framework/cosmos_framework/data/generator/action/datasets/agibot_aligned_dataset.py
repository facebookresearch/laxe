# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""AgiBot (HumanGen ``agibot_data``, robot_type ``a2d``) in the aligned action layout."""

from __future__ import annotations

import logging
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
    Joint,
)
from cosmos_framework.data.generator.action.datasets.agibotworld_beta_lerobot_dataset import (
    _HAND_LEFT_KEY as CAM_HAND_LEFT,
    _HAND_RIGHT_KEY as CAM_HAND_RIGHT,
    _HEAD_KEY as CAM_HEAD,
    AgiBotWorldBetaLeRobotDataset,
    ALL_VIDEO_KEYS,
    AUX_ASPECT,
    DEFAULT_VIEW_HW,
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    ABS_LEFT_SLICE,
    ABS_RIGHT_SLICE,
    ABS_SLICE,
    ALIGNED_DOMAIN,
    blank_unobserved_arm,
    NATIVE_SLICE,
    REL_SLICE,
    relative_block,
    RelativeAnchor,
    RelativeBlock,
    shared_spec_blocks,
    SHARED_ACTION_DIM,
    action_valid,
    ACTION_BLOCK_BOUNDS,
)
from cosmos_framework.data.generator.action.datasets.base_dataset import (
    ActionBaseDataset,
)
from cosmos_framework.data.generator.action.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.pose_utils import convert_rotation
from cosmos_framework.data.generator.action.tool_frames import (
    AGIBOT_OMNIPICKER,
    ROT_AGIBOT_END_LINK,
    to_grip_centre_quat,
    to_house_quat,
)
from cosmos_framework.data.generator.action.view_composite import (
    choose_view_subset,
    composite_views,
    VIEW_POLICIES,
)

logger: logging.Logger = logging.getLogger(__name__)


MEMBER_NAME: str = "agibot"

ALIGNED_DOMAIN_NAME: str = ALIGNED_DOMAIN.get(MEMBER_NAME, "agibot_aligned")


_END_POS_KEY = "observation.states.end.position"
_END_ROT_KEY = "observation.states.end.orientation"
_EFFECTOR_KEY = "observation.states.effector.position"
_JOINT_KEY = "observation.states.joint.position"
_WAIST_KEY = "observation.states.waist.position"
_HEAD_KEY = "observation.states.head.position"

_ACT_END_POS_KEY = "actions.end.position"
_ACT_END_ROT_KEY = "actions.end.orientation"
_ACT_EFFECTOR_KEY = "actions.effector.position"
_ACT_JOINT_KEY = "actions.joint.position"
_ACT_WAIST_KEY = "actions.waist.position"
_ACT_HEAD_KEY = "actions.head.position"

LEFT: int = 0
RIGHT: int = 1

N_ARM_JOINTS: int = 7
NATIVE_JOINT_DIM: int = 2 * N_ARM_JOINTS
NATIVE_EFFECTOR_DIM: int = 2
NATIVE_WAIST_DIM: int = 2
NATIVE_HEAD_DIM: int = 2

_NATIVE_WIDTHS: tuple[tuple[str, int], ...] = (
    ("native_joint", NATIVE_JOINT_DIM),
    ("native_effector", NATIVE_EFFECTOR_DIM),
    ("native_waist", NATIVE_WAIST_DIM),
    ("native_head", NATIVE_HEAD_DIM),
)
NATIVE_DIM: int = sum(w for _, w in _NATIVE_WIDTHS)


def _native_bounds() -> dict[str, slice]:
    out: dict[str, slice] = {}
    start = 0
    for label, width in _NATIVE_WIDTHS:
        out[label] = slice(start, start + width)
        start += width
    return out


NATIVE_BOUNDS: dict[str, slice] = _native_bounds()
NATIVE_JOINT: slice = NATIVE_BOUNDS["native_joint"]
NATIVE_EFFECTOR: slice = NATIVE_BOUNDS["native_effector"]
NATIVE_WAIST: slice = NATIVE_BOUNDS["native_waist"]
NATIVE_HEAD: slice = NATIVE_BOUNDS["native_head"]

JOINT_LEFT: slice = slice(0, N_ARM_JOINTS)
JOINT_RIGHT: slice = slice(N_ARM_JOINTS, NATIVE_JOINT_DIM)

AGIBOT_ACTION_DIM: int = SHARED_ACTION_DIM + NATIVE_DIM

QUAT_ORDER: str = "xyzw"


GRIPPER_STATE_MIN: tuple[float, float] = (31.68000030517578, 31.288888931274414)
GRIPPER_STATE_MAX: tuple[float, float] = (124.75714111328125, 124.62857055664062)


def gripper_closure_from_state(raw: np.ndarray) -> np.ndarray:
    """``[T, 2]`` raw ``states.effector.position`` -> ``[T, 2]`` closure in ``[0, 1]``."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != NATIVE_EFFECTOR_DIM:
        raise ValueError(f"expected [T, 2] effector state; got {raw.shape}")
    lo = np.asarray(GRIPPER_STATE_MIN, dtype=np.float64)
    hi = np.asarray(GRIPPER_STATE_MAX, dtype=np.float64)
    return np.clip((raw - lo) / (hi - lo), 0.0, 1.0)


GRIP_INTENT_THRESHOLD: float = 0.5


def gripper_closure_from_command(cmd: np.ndarray) -> np.ndarray:
    """``[T, 2]`` ``actions.effector.position`` -> ``[T, 2]`` closure in ``[0, 1]``."""
    cmd = np.asarray(cmd, dtype=np.float64)
    if cmd.ndim != 2 or cmd.shape[1] != NATIVE_EFFECTOR_DIM:
        raise ValueError(f"expected [T, 2] effector command; got {cmd.shape}")
    return np.clip(cmd, 0.0, 1.0)


CORE_KEY: str = CAM_HEAD

if ALL_VIDEO_KEYS[0] != CORE_KEY:
    raise AssertionError(
        f"CORE_KEY is {CORE_KEY!r} but the parent reader's ALL_VIDEO_KEYS starts with {ALL_VIDEO_KEYS[0]!r}; the "
        "encoder's core slot and the decoder's top panel would be different cameras."
    )
AUX_KEYS: tuple[str, ...] = tuple(ALL_VIDEO_KEYS[1:])

VIEW_PHRASE: dict[str, str] = {
    CAM_HEAD: "the robot's head-mounted camera, looking down at the workspace with both arms in frame",
    CAM_HAND_LEFT: "a camera mounted on the left hand, looking out along its gripper",
    CAM_HAND_RIGHT: "a camera mounted on the right hand, looking out along its gripper",
}

_SINGLE_VIEWPOINT: dict[str, str] = {
    CAM_HEAD: "ego_view",
    CAM_HAND_LEFT: "wrist_view",
    CAM_HAND_RIGHT: "wrist_view",
}

_WRIST_HIDES_ARM: dict[str, str] = {
    CAM_HAND_LEFT: "right",
    CAM_HAND_RIGHT: "left",
}

if not set(_WRIST_HIDES_ARM) < set(ALL_VIDEO_KEYS):
    raise AssertionError(
        f"the wrist keys {sorted(_WRIST_HIDES_ARM)} are not a strict subset of the parent reader's "
        f"ALL_VIDEO_KEYS {list(ALL_VIDEO_KEYS)}; the arm mask cannot match a draw."
    )


def _native_arm_spans() -> dict[str, tuple[slice, ...]]:
    """Each arm's NATIVE channels, in ABSOLUTE indices: ``left -> ([48:55], [62:63])``."""
    joints0 = SHARED_ACTION_DIM + NATIVE_JOINT.start
    grip0 = SHARED_ACTION_DIM + NATIVE_EFFECTOR.start
    return {
        side: (
            slice(joints0 + joints.start, joints0 + joints.stop),
            slice(grip0 + arm, grip0 + arm + 1),
        )
        for side, joints, arm in (
            ("left", JOINT_LEFT, LEFT),
            ("right", JOINT_RIGHT, RIGHT),
        )
    }


_NATIVE_ARM: dict[str, tuple[slice, ...]] = _native_arm_spans()


def layout_sentence_for(kept_keys: tuple[str, ...]) -> str:
    """The decoder's description of the composite it is ACTUALLY being shown."""
    if len(kept_keys) == 1:
        return f"A single view from {VIEW_PHRASE[kept_keys[0]]}."
    top, rest = kept_keys[0], list(kept_keys[1:])
    if len(rest) == 1:
        return f"The top row is {VIEW_PHRASE[top]}. The bottom row is {VIEW_PHRASE[rest[0]]}."
    return (
        f"The top row is {VIEW_PHRASE[top]}. The bottom row contains two horizontally "
        f"concatenated views: on the left, {VIEW_PHRASE[rest[0]]}; on the right, "
        f"{VIEW_PHRASE[rest[1]]}."
    )


def agibot_aligned_components() -> list[Any]:
    """AgiBot's 68 aligned-layout channels as ``ActionSpec`` components, in channel order."""
    return [
        *shared_spec_blocks(),
        Joint(n=NATIVE_JOINT_DIM, label="joint", prefix="native"),
        Joint(n=NATIVE_EFFECTOR_DIM, label="effector", prefix="native"),
        Joint(n=NATIVE_WAIST_DIM, label="waist", prefix="native"),
        Joint(n=NATIVE_HEAD_DIM, label="head", prefix="native"),
    ]


def agibot_abs_block(
    end_pos: np.ndarray, end_quat: np.ndarray, closure: np.ndarray
) -> np.ndarray:
    """``[T,2,3]`` + ``[T,2,4]`` xyzw + ``[T,2]`` closure -> ``[T,20]`` absolute block, LEFT FIRST."""
    end_pos = np.asarray(end_pos, dtype=np.float64)
    end_quat = np.asarray(end_quat, dtype=np.float64)
    closure = np.asarray(closure, dtype=np.float64)
    n_rows = end_pos.shape[0]
    if end_pos.shape != (n_rows, 2, 3):
        raise ValueError(f"end_pos must be [T,2,3]; got {end_pos.shape}")
    if end_quat.shape != (n_rows, 2, 4):
        raise ValueError(f"end_quat must be [T,2,4]; got {end_quat.shape}")
    if closure.shape != (n_rows, 2):
        raise ValueError(f"closure must be [T,2]; got {closure.shape}")

    out = np.zeros((n_rows, ACTION_BLOCK_BOUNDS["right_gripper"][1]), dtype=np.float64)
    for arm, arm_slice, grip_label in (
        (LEFT, ABS_LEFT_SLICE, "left_gripper"),
        (RIGHT, ABS_RIGHT_SLICE, "right_gripper"),
    ):
        rot6d = np.asarray(
            convert_rotation(end_quat[:, arm, :], f"quat_{QUAT_ORDER}", "rot6d"),
            dtype=np.float64,
        )
        block = np.concatenate(
            [end_pos[:, arm, :], rot6d, closure[:, arm : arm + 1]], axis=-1
        )
        if block.shape[1] != arm_slice.stop - arm_slice.start:
            raise ValueError(
                f"assembled {block.shape[1]} channels for the {grip_label.split('_')[0]} arm but "
                f"its absolute block is {arm_slice.stop - arm_slice.start} wide"
            )
        out[:, arm_slice] = block
    return out


def agibot_native_block(
    joint: np.ndarray, closure: np.ndarray, waist: np.ndarray, head: np.ndarray
) -> np.ndarray:
    """``[T,14]`` + ``[T,2]`` + ``[T,2]`` + ``[T,2]`` -> the ``[T,20]`` native tail."""
    out = np.zeros((np.asarray(joint).shape[0], NATIVE_DIM), dtype=np.float64)
    for arr, dst, name in (
        (joint, NATIVE_JOINT, "joint"),
        (closure, NATIVE_EFFECTOR, "effector closure"),
        (waist, NATIVE_WAIST, "waist"),
        (head, NATIVE_HEAD, "head"),
    ):
        arr = np.asarray(arr, dtype=np.float64)
        width = dst.stop - dst.start
        if arr.ndim != 2 or arr.shape != (out.shape[0], width):
            raise ValueError(
                f"{name} must be [{out.shape[0]}, {width}]; got {arr.shape}"
            )
        out[:, dst] = arr
    return out


def agibot_relative_block(
    *,
    end_pos: np.ndarray,
    end_quat: np.ndarray,
    joint: np.ndarray,
    anchor_end_pos: np.ndarray,
    anchor_end_quat: np.ndarray,
    anchor_joint: np.ndarray,
) -> RelativeBlock:
    """Channels ``[20:48]``, anchored on the EPISODE's first aligned pose."""
    end_pos = np.asarray(end_pos, dtype=np.float64)
    end_quat = np.asarray(end_quat, dtype=np.float64)
    joint = np.asarray(joint, dtype=np.float64)
    a_pos = np.asarray(anchor_end_pos, dtype=np.float64).reshape(2, 3)
    a_quat = np.asarray(anchor_end_quat, dtype=np.float64).reshape(2, 4)
    a_joint = np.asarray(anchor_joint, dtype=np.float64).reshape(NATIVE_JOINT_DIM)
    return relative_block(
        end_pos.shape[0],
        quat_order=QUAT_ORDER,
        anchor=RelativeAnchor(
            left_pos=a_pos[LEFT],
            left_quat=a_quat[LEFT],
            right_pos=a_pos[RIGHT],
            right_quat=a_quat[RIGHT],
            left_joint=a_joint[JOINT_LEFT],
            right_joint=a_joint[JOINT_RIGHT],
        ),
        left_pos=end_pos[:, LEFT, :],
        left_quat=end_quat[:, LEFT, :],
        right_pos=end_pos[:, RIGHT, :],
        right_quat=end_quat[:, RIGHT, :],
        left_joint=joint[:, JOINT_LEFT],
        right_joint=joint[:, JOINT_RIGHT],
    )


def agibot_grip_centre(end_pos: np.ndarray, end_quat: np.ndarray) -> np.ndarray:
    """``[T,2,3]`` stored end-link positions + ``[T,2,4]`` xyzw -> ``[T,2,3]`` grip centres."""
    pos = np.asarray(end_pos, dtype=np.float64)
    quat = np.asarray(end_quat, dtype=np.float64)
    out = np.empty_like(pos)
    for arm in (LEFT, RIGHT):
        out[:, arm, :] = to_grip_centre_quat(
            pos[:, arm, :], quat[:, arm, :], AGIBOT_OMNIPICKER, QUAT_ORDER
        )
    return out


def agibot_house_quat(end_quat: np.ndarray) -> np.ndarray:
    """``[T,2,4]`` stored end-link quaternions (xyzw) -> the house grip-site frame, both arms."""
    quat = np.asarray(end_quat, dtype=np.float64)
    out = np.empty_like(quat)
    for arm in (LEFT, RIGHT):
        out[:, arm, :] = to_house_quat(quat[:, arm, :], ROT_AGIBOT_END_LINK, QUAT_ORDER)
    return out


def agibot_aligned_action(
    *,
    end_pos: np.ndarray,
    end_quat: np.ndarray,
    closure: np.ndarray,
    joint: np.ndarray,
    waist: np.ndarray,
    head: np.ndarray,
    anchor_end_pos: np.ndarray,
    anchor_end_quat: np.ndarray,
    anchor_joint: np.ndarray,
    grip_intent: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble one ``[T, 68]`` aligned action and its ``[T, 68]`` ``action_valid``."""
    end_pos = agibot_grip_centre(end_pos, end_quat)
    anchor_end_pos = agibot_grip_centre(
        np.reshape(anchor_end_pos, (1, 2, 3)), np.reshape(anchor_end_quat, (1, 2, 4))
    )[0]
    end_quat = agibot_house_quat(end_quat)
    anchor_end_quat = agibot_house_quat(np.reshape(anchor_end_quat, (1, 2, 4)))[0]
    rel = agibot_relative_block(
        end_pos=end_pos,
        end_quat=end_quat,
        joint=joint,
        anchor_end_pos=anchor_end_pos,
        anchor_end_quat=anchor_end_quat,
        anchor_joint=anchor_joint,
    )
    if rel.left_joint_overflow is not None or rel.right_joint_overflow is not None:
        raise ValueError(
            "relative_block returned joint overflow; this arm now has more than "
            f"{N_ARM_JOINTS} joints and the surplus must be appended natively."
        )
    native = agibot_native_block(joint, closure, waist, head)
    n_rows = native.shape[0]

    out = np.zeros((n_rows, AGIBOT_ACTION_DIM), dtype=np.float32)
    if grip_intent is None:
        grip_intent = (
            np.asarray(closure, dtype=np.float64) >= GRIP_INTENT_THRESHOLD
        ).astype(np.float64)
    out[:, ABS_SLICE] = agibot_abs_block(end_pos, end_quat, grip_intent)
    out[:, REL_SLICE] = rel.values
    out[:, NATIVE_SLICE] = native

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=True,
        abs_right=True,
        native_valid=np.ones((n_rows, NATIVE_DIM), dtype=np.float32),
    )
    if valid.shape != out.shape:
        raise ValueError(
            f"action {out.shape} and action_valid {valid.shape} disagree; the mask would be "
            "broadcast against the tensor it is supposed to describe."
        )
    return out, valid


def _stack(rows: list[dict[str, Any]], key: str, shape: tuple[int, ...]) -> np.ndarray:
    """``[len(rows), *shape]`` float64 from one column of a list of LeRobot frame dicts."""
    flat = np.asarray(
        [np.asarray(row[key], dtype=np.float64).reshape(-1) for row in rows]
    )
    return flat.reshape((len(rows), *shape))


class AgiBotAlignedDataset(AgiBotWorldBetaLeRobotDataset):
    """AgiBot windows with a 68-D aligned Case-B action, and 1 or 3 camera views."""

    def __init__(
        self,
        root: str,
        *,
        emit_action_valid: bool = True,
        view_policy: str = "all",
        p_single_view: float = 0.5,
        mask_unobserved_arm: bool = True,
        match_encoder_views: bool = True,
        latent_action: dict | None = None,
        **kwargs: Any,
    ) -> None:
        """Every argument except the six named ones is forwarded to the parent reader untouched."""
        if view_policy not in VIEW_POLICIES:
            raise ValueError(
                f"view_policy must be one of {VIEW_POLICIES}, got {view_policy!r}"
            )
        if view_policy == "single_core_or_all" and ALL_VIDEO_KEYS[0] != CORE_KEY:
            raise AssertionError(
                f"view_policy='single_core_or_all' pins camera index 0, but ALL_VIDEO_KEYS[0] is "
                f"{ALL_VIDEO_KEYS[0]!r}, not CORE_KEY {CORE_KEY!r}."
            )
        self._match_encoder_views = bool(match_encoder_views)
        self._latent_action = latent_action
        self._check_latent_action_cfg(
            str(kwargs.get("viewpoint", "concat_view")),
            int(kwargs.get("chunk_length", 16)),
        )
        super().__init__(root, **kwargs)
        self._restamp_aligned_identity()
        self._emit_action_valid = bool(emit_action_valid)
        self._view_policy = view_policy
        self._p_single_view = float(p_single_view)
        self._mask_unobserved_arm = bool(mask_unobserved_arm)
        logger.info(
            "AgiBot aligned: domain=%s id=%d width=%d emit_action_valid=%s view_policy=%s "
            "latent_action=%s",
            self._domain_name,
            self._domain_id,
            self.action_dim,
            self._emit_action_valid,
            self._view_policy,
            self._latent_action is not None,
        )

    def _check_latent_action_cfg(self, viewpoint: str, chunk_length: int) -> None:
        """What the latent-action config must satisfy for THIS member, checked before the index is built."""
        if self._latent_action is None:
            return
        if viewpoint != "concat_view":
            raise ValueError(
                f"viewpoint={viewpoint!r} with latent_action on: only 'concat_view' decodes all "
                f"{len(ALL_VIDEO_KEYS)} cameras, and the encoder's slot layout names every one of "
                "them. Under 'ego_view' the parent reader decodes the head alone, so two of the three slots would "
                "be filled from frames that were never read."
            )
        n_aux = int(self._latent_action.get("num_aux_views", 0) or 0)
        if self._match_encoder_views and not n_aux:
            raise ValueError(
                f"latent_action.num_aux_views=0 asks for a core-only slot layout, but this member "
                f"has {len(AUX_KEYS)} auxiliary camera(s) and match_encoder_views=True needs one "
                "slot per camera to express the decoder's draw. Set num_aux_views to any nonzero "
                f"value (the operative count is resolved per sample as {2 * len(AUX_KEYS)}), or "
                "pass match_encoder_views=False to run the encoder on the core alone."
            )
        if (
            self._match_encoder_views
            and n_aux
            and not self._latent_action.get("per_view_drop")
        ):
            raise ValueError(
                "match_encoder_views=True needs latent_action.per_view_drop=True: the prompt schema "
                "groups every auxiliary camera into one channel otherwise, so it renders all the "
                "aux views or none while the pixels follow the per-camera draw -- a run/image count "
                "mismatch that only surfaces inside the encoder's forward, after allocation."
            )
        cfg_frames = self._latent_action.get("num_frames")
        if cfg_frames is not None and int(cfg_frames) != chunk_length + 1:
            raise ValueError(
                f"latent_action.num_frames={int(cfg_frames)} but chunk_length={chunk_length} yields "
                f"{chunk_length + 1} observation frames. Nothing else cross-checks these two, and "
                "they disagree only inside the first forward."
            )

    def _restamp_aligned_identity(self) -> None:
        """Set this instance's domain to the aligned-layout domain."""
        self._domain_name = ALIGNED_DOMAIN_NAME
        self._domain_id = get_domain_id(ALIGNED_DOMAIN_NAME)

    @property
    def action_dim(self) -> int:
        return AGIBOT_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*agibot_aligned_components())

    @classmethod
    def _stats_path(cls) -> Path:
        """This member's own aligned-layout stats file."""
        return normalizer_stats_dir() / "agibot_aligned_stats.json"

    def _compute_idle_frames(self, action: torch.Tensor) -> int:
        """The base idle rule; the parent reader's override assumes its own channel layout."""
        return ActionBaseDataset._compute_idle_frames(self, action)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """The parent reader's sample path; this sample's per-camera frames are released afterwards."""
        try:
            return super().__getitem__(idx)
        finally:
            self._last_views = None

    def _draw_views(self, episode_idx: int, start: int) -> tuple[bool, ...]:
        """Which cameras THIS window shows, keyed on ``(episode, frame, epoch)``."""
        return choose_view_subset(
            self._view_policy,
            len(ALL_VIDEO_KEYS),
            episode_idx=int(episode_idx),
            start=int(start),
            epoch=int(getattr(self, "_dp_epoch_hint", 0)),
            p_single=self._p_single_view,
        )

    def _load_video(
        self, episode: dict[str, Any], observation_rows: list[dict[str, Any]]
    ) -> torch.Tensor:
        """The drawn cameras, composited -- core at full size, the rest tiled underneath."""
        if self._viewpoint != "concat_view":
            self._last_kept_keys: tuple[str, ...] = (CORE_KEY,)
            return super()._load_video(episode, observation_rows)

        episode_idx = int(observation_rows[0]["episode_index"])
        start = int(observation_rows[0]["frame_index"])
        keep = self._draw_views(episode_idx, start)
        kept = tuple(key for key, on in zip(ALL_VIDEO_KEYS, keep) if on)
        if not kept:
            raise ValueError(f"the view draw kept no camera: {keep!r}")
        self._last_kept_keys = kept
        self._last_keep: tuple[bool, ...] = tuple(bool(v) for v in keep)
        self._last_window: tuple[int, int] = (episode_idx, start)
        if self._latent_action is not None:
            views = {
                key: self._resize(
                    self._load_video_key(episode, observation_rows, key), self._view_hw
                )
                for key in ALL_VIDEO_KEYS
            }
            self._last_views: dict[str, torch.Tensor] | None = views
            return composite_views(
                views[kept[0]], [views[k] for k in kept[1:]], aux_aspect=AUX_ASPECT
            )
        if len(kept) == len(ALL_VIDEO_KEYS):
            return super()._load_video(episode, observation_rows)
        frames = [
            self._resize(
                self._load_video_key(episode, observation_rows, key), self._view_hw
            )
            for key in kept
        ]
        return composite_views(frames[0], frames[1:], aux_aspect=AUX_ASPECT)

    def _unobserved_arm(self) -> str | None:
        """The arm this sample's draw cannot see, or None."""
        kept = getattr(self, "_last_kept_keys", ())
        if not self._mask_unobserved_arm or len(kept) != 1:
            return None
        return _WRIST_HIDES_ARM.get(kept[0])

    def _blank_unobserved_arm(self, valid: torch.Tensor) -> torch.Tensor:
        """``action_valid`` with the arm this draw cannot see dropped from the loss."""
        side = self._unobserved_arm()
        if side is None:
            return valid
        out = valid.numpy()
        for span in _NATIVE_ARM[side]:
            out = blank_unobserved_arm(out, side, native=span)
        return torch.from_numpy(out)

    def _episode_anchor_row(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """The episode's frame-0 row for the window ``rows``."""
        episode_id = int(rows[0]["episode_index"])
        anchor = self._rows_by_episode[episode_id][0]
        if int(anchor["episode_index"]) != episode_id:
            raise ValueError(
                f"episode anchor lookup returned episode {int(anchor['episode_index'])} for a "
                f"window in episode {episode_id}; the relative block would be anchored on a "
                "different episode."
            )
        if int(anchor["frame_index"]) != 0:
            raise ValueError(
                f"episode {episode_id}'s first indexed row has frame_index "
                f"{int(anchor['frame_index'])}, not 0, so it is not the episode's first frame."
            )
        return anchor

    def _build_fk_action(
        self, rows: list[dict[str, Any]]
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """``[chunk_length + 1, 68]`` Case-B action: row 0 the measured state, rows 1.. the commands."""
        anchor = self._episode_anchor_row(rows)
        head_rows, tail_rows = rows[:1], rows[1:]

        end_pos = np.concatenate(
            [
                _stack(head_rows, _END_POS_KEY, (2, 3)),
                _stack(tail_rows, _ACT_END_POS_KEY, (2, 3)),
            ]
        )
        end_quat = np.concatenate(
            [
                _stack(head_rows, _END_ROT_KEY, (2, 4)),
                _stack(tail_rows, _ACT_END_ROT_KEY, (2, 4)),
            ]
        )
        joint = np.concatenate(
            [
                _stack(head_rows, _JOINT_KEY, (NATIVE_JOINT_DIM,)),
                _stack(tail_rows, _ACT_JOINT_KEY, (NATIVE_JOINT_DIM,)),
            ]
        )
        waist = np.concatenate(
            [
                _stack(head_rows, _WAIST_KEY, (NATIVE_WAIST_DIM,)),
                _stack(tail_rows, _ACT_WAIST_KEY, (NATIVE_WAIST_DIM,)),
            ]
        )
        head = np.concatenate(
            [
                _stack(head_rows, _HEAD_KEY, (NATIVE_HEAD_DIM,)),
                _stack(tail_rows, _ACT_HEAD_KEY, (NATIVE_HEAD_DIM,)),
            ]
        )
        closure = np.concatenate(
            [
                gripper_closure_from_state(
                    _stack(head_rows, _EFFECTOR_KEY, (NATIVE_EFFECTOR_DIM,))
                ),
                gripper_closure_from_command(
                    _stack(tail_rows, _ACT_EFFECTOR_KEY, (NATIVE_EFFECTOR_DIM,))
                ),
            ]
        )

        grip_intent = (
            gripper_closure_from_command(
                _stack(rows, _ACT_EFFECTOR_KEY, (NATIVE_EFFECTOR_DIM,))
            )
            >= GRIP_INTENT_THRESHOLD
        ).astype(np.float64)

        action, valid = agibot_aligned_action(
            end_pos=end_pos,
            end_quat=end_quat,
            closure=closure,
            grip_intent=grip_intent,
            joint=joint,
            waist=waist,
            head=head,
            anchor_end_pos=_stack([anchor], _END_POS_KEY, (2, 3))[0],
            anchor_end_quat=_stack([anchor], _END_ROT_KEY, (2, 4))[0],
            anchor_joint=_stack([anchor], _JOINT_KEY, (NATIVE_JOINT_DIM,))[0],
        )
        self._pending_action_valid = torch.from_numpy(valid).float()
        return torch.from_numpy(action).float(), {}

    def action_window(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``([chunk_length + 1, 68], [chunk_length + 1, 68])`` of sample ``idx`` -- ACTION ONLY."""
        action, _extras = self._build_fk_action(self._observation_rows_at(int(idx)))
        return action, self._pending_action_valid

    def _build_result(
        self,
        *,
        mode: str,
        video: torch.Tensor,
        action: torch.Tensor,
        ai_caption: str,
        **extras: Any,
    ) -> dict[str, Any]:
        """Cut the clip, attach ``action_valid`` and the ``encoder_*`` keys, then defer to the base."""
        kept: tuple[str, ...] = getattr(self, "_last_kept_keys", ())
        action, video = self._truncate_to_clip(action, video)
        pending = getattr(self, "_pending_action_valid", None)
        if (
            getattr(self, "_emit_action_valid", False)
            and "action_valid" not in extras
            and pending is not None
        ):
            extras["action_valid"] = self._blank_unobserved_arm(
                pending[: int(action.shape[0])]
            )
        extras.update(self._encoder_extras())
        describe = (
            0 < len(kept) < len(ALL_VIDEO_KEYS) and self._viewpoint == "concat_view"
        )
        if describe:
            extras["additional_view_description"] = layout_sentence_for(kept)
        result = super()._build_result(
            mode=mode, video=video, action=action, ai_caption=ai_caption, **extras
        )
        if describe:
            result["viewpoint"] = (
                "concat_view" if len(kept) > 1 else _SINGLE_VIEWPOINT[kept[0]]
            )
        return result

    def _truncate_to_clip(
        self, action: torch.Tensor, video: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cut this sample to the drawn ``T``, in ONE place, for the encoder and the decoder alike."""
        if self._latent_action is None:
            return action, video
        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            truncate_to_clip,
        )

        episode_idx, start = self._require_window()
        t_clip, views, action = truncate_to_clip(
            self._latent_action,
            self._require_views(),
            action,
            episode_idx,
            start,
            int(getattr(self, "_dp_epoch_hint", 0)),
        )
        self._last_views = views
        return action, video[:t_clip]

    def _require_views(self) -> dict[str, torch.Tensor]:
        """The per-camera frames :meth:`_load_video` stashed for THIS sample."""
        views = getattr(self, "_last_views", None)
        if views is None:
            raise RuntimeError(
                "latent_action is on but no per-camera views were stashed for this sample. "
                "`_build_result` was reached without `_load_video` running first, so the encoder "
                "would be built from the PREVIOUS window's frames."
            )
        return views

    def _require_window(self) -> tuple[int, int]:
        """The ``(episode_index, frame_index)`` key :meth:`_load_video` stashed for THIS sample."""
        window = getattr(self, "_last_window", None)
        if window is None:
            raise RuntimeError(
                "latent_action is on but no window key was stashed for this sample; every keyed "
                "draw below would re-roll on the previous window."
            )
        return window

    def _encoder_extras(self) -> dict[str, Any]:
        """The ``encoder_*`` keys, or none at all."""
        if self._latent_action is None:
            return {}
        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            build_encoder_slots,
            choose_present_slots,
        )

        episode_idx, start = self._require_window()
        epoch = int(getattr(self, "_dp_epoch_hint", 0))
        encoder_cfg = self._latent_action
        if int(encoder_cfg.get("num_aux_views", 0) or 0):
            encoder_cfg = {**encoder_cfg, "num_aux_views": 2 * len(AUX_KEYS)}
        out: dict[str, Any] = {
            "latent_action_present": torch.tensor(
                choose_present_slots(self._latent_action, episode_idx, start, epoch),
                dtype=torch.bool,
            ),
        }
        out.update(
            build_encoder_slots(
                encoder_cfg,
                self._require_views(),
                core_key=CORE_KEY,
                aux_keys=AUX_KEYS,
                camera_labels=[VIEW_PHRASE[k] for k in ALL_VIDEO_KEYS],
                episode_idx=episode_idx,
                start=start,
                epoch=epoch,
                dataset_name=MEMBER_NAME,
                keep_view_override=(
                    list(self._last_keep) if self._match_encoder_views else None
                ),
            )
        )
        return out


__all__ = [
    "AGIBOT_ACTION_DIM",
    "ALL_VIDEO_KEYS",
    "AgiBotAlignedDataset",
    "AUX_ASPECT",
    "AUX_KEYS",
    "CAM_HAND_LEFT",
    "CAM_HAND_RIGHT",
    "CAM_HEAD",
    "CORE_KEY",
    "DEFAULT_VIEW_HW",
    "GRIPPER_STATE_MAX",
    "GRIPPER_STATE_MIN",
    "JOINT_LEFT",
    "JOINT_RIGHT",
    "LEFT",
    "MEMBER_NAME",
    "NATIVE_DIM",
    "NATIVE_EFFECTOR",
    "NATIVE_HEAD",
    "NATIVE_JOINT",
    "NATIVE_JOINT_DIM",
    "NATIVE_WAIST",
    "QUAT_ORDER",
    "RIGHT",
    "ALIGNED_DOMAIN_NAME",
    "VIEW_PHRASE",
    "agibot_abs_block",
    "agibot_native_block",
    "agibot_relative_block",
    "agibot_aligned_action",
    "agibot_aligned_components",
    "gripper_closure_from_command",
    "gripper_closure_from_state",
    "layout_sentence_for",
]
