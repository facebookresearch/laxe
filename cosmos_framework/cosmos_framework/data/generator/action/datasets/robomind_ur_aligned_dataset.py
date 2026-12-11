# Copyright (c) Meta Platforms, Inc. and affiliates.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""RoboMIND UR5e emitting the 55-wide aligned action, Case B."""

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
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    ABS_RIGHT_SLICE,
    ALIGNED_WIDTH,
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
    SCHMITT_RELEASE_FALL,
)
from cosmos_framework.data.generator.action.datasets.robomind_ur_dataset import (
    _IMAGE_FEATURE,
    DEFAULT_VIEW_HW,
    RoboMINDURDataset,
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
from cosmos_framework.data.generator.action.tool_frames import (
    ROT_UR5E_DH6,
    to_grip_centre,
    to_house_rotation,
    UR5E_ROBOTIQ_2F85,
)
from scipy.spatial.transform import Rotation

_CAMERA_LABEL = "Fixed third-person camera looking down at the UR5e workspace"

logger: logging.Logger = logging.getLogger(__name__)

_ACTION_JOINT_FEATURE = "actions.joint_position"
_STATE_JOINT_FEATURE = "observation.states.joint_position"

UR_ARM_JOINTS: int = 6
UR_GRIPPER_COL: int = 6

GRIP_INTENT_RULE: Schmitt = Schmitt(on=0.20, off=0.10, fall=SCHMITT_RELEASE_FALL)
GRIP_INIT_CLOSURE: float = 0.15
GRIP_CHANNEL: int = ABS_RIGHT_SLICE.stop - 1

ROBOMIND_UR_NATIVE_DIM: int = UR_ARM_JOINTS + 1
ROBOMIND_UR_ALIGNED_DOMAIN: str = "robomind_ur_aligned"
ROBOMIND_UR_ACTION_DIM: int = SHARED_ACTION_DIM + ROBOMIND_UR_NATIVE_DIM

UR5E_DH_A: tuple[float, ...] = (0.0, -0.425, -0.3922, 0.0, 0.0, 0.0)
UR5E_DH_D: tuple[float, ...] = (0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996)
UR5E_DH_ALPHA: tuple[float, ...] = (np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0)

TOOL_Z_OFFSET_M: float = 0.17362

_NORMALIZER_DIR = normalizer_stats_dir()


def _aligned_stats_path() -> Path:
    """The aligned-layout stats file."""
    return _NORMALIZER_DIR / "robomind_ur_aligned_stats.json"


def check_robomind_ur_aligned_registration() -> int:
    """Return the domain id, refusing to construct against a half-applied registration."""
    domain_id = get_domain_id(ROBOMIND_UR_ALIGNED_DOMAIN)
    for table_name, table in (
        ("domain_utils.EMBODIMENT_TO_RAW_ACTION_DIM", EMBODIMENT_TO_RAW_ACTION_DIM),
        ("aligned_action.ALIGNED_WIDTH", ALIGNED_WIDTH),
    ):
        if ROBOMIND_UR_ALIGNED_DOMAIN not in table:
            raise RuntimeError(
                f"{ROBOMIND_UR_ALIGNED_DOMAIN!r} is missing from {table_name}. Add "
                f'"{ROBOMIND_UR_ALIGNED_DOMAIN}": {ROBOMIND_UR_ACTION_DIM},'
            )
        if table[ROBOMIND_UR_ALIGNED_DOMAIN] != ROBOMIND_UR_ACTION_DIM:
            raise RuntimeError(
                f"{table_name}[{ROBOMIND_UR_ALIGNED_DOMAIN!r}] is "
                f"{table[ROBOMIND_UR_ALIGNED_DOMAIN]} but this member emits "
                f"{ROBOMIND_UR_ACTION_DIM} channels. At inference the served action is "
                "unpadded to the table's width, so the disagreement drops a trailing block."
            )
    return domain_id


def robomind_ur_native_components() -> list[Any]:
    """The 7 native channels, split by KIND: 6 arm joints, then 1 gripper."""
    return [
        Joint(n=UR_ARM_JOINTS, label="joint", prefix="native"),
        Gripper(prefix="native"),
    ]


def robomind_ur_aligned_components() -> list[Any]:
    """The 55 aligned-layout channels as ``ActionSpec`` components."""
    return [*shared_spec_blocks(), *robomind_ur_native_components()]


def _dh_transform(theta: np.ndarray, d: float, a: float, alpha: float) -> np.ndarray:
    """``[n, 4, 4]`` standard Denavit-Hartenberg link transform."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    out = np.zeros(theta.shape + (4, 4), dtype=np.float64)
    out[..., 0, 0] = ct
    out[..., 0, 1] = -st * ca
    out[..., 0, 2] = st * sa
    out[..., 0, 3] = a * ct
    out[..., 1, 0] = st
    out[..., 1, 1] = ct * ca
    out[..., 1, 2] = -ct * sa
    out[..., 1, 3] = a * st
    out[..., 2, 1] = sa
    out[..., 2, 2] = ca
    out[..., 2, 3] = d
    out[..., 3, 3] = 1.0
    return out


def ur5e_flange_pose(arm_q: np.ndarray) -> np.ndarray:
    """``[n, 4, 4]`` flange pose in the UR base frame from ``[n, 6]`` joint angles in radians."""
    q = np.asarray(arm_q, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != UR_ARM_JOINTS:
        raise ValueError(f"arm_q must have shape (n, {UR_ARM_JOINTS}); got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("arm_q contains non-finite values")
    pose = np.tile(np.eye(4, dtype=np.float64), (q.shape[0], 1, 1))
    for i in range(UR_ARM_JOINTS):
        pose = pose @ _dh_transform(
            q[:, i], UR5E_DH_D[i], UR5E_DH_A[i], UR5E_DH_ALPHA[i]
        )
    return pose


def robomind_ur_aligned_pose(
    joint: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(pos[n,3], rot6d[n,6], quat_xyzw[n,4])`` -- the grip-centre pose in the UR base frame."""
    q = np.asarray(joint, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] < UR_ARM_JOINTS:
        raise ValueError(f"joint must have shape (n, >={UR_ARM_JOINTS}); got {q.shape}")
    flange = ur5e_flange_pose(q[:, :UR_ARM_JOINTS])
    rot_m = flange[:, :3, :3]
    tcp = flange[:, :3, 3] + rot_m[:, :, 2] * TOOL_Z_OFFSET_M
    pos = to_grip_centre(tcp, rot_m, UR5E_ROBOTIQ_2F85)
    house = to_house_rotation(rot_m, ROT_UR5E_DH6)
    rot6d = np.concatenate([house[:, :, 0], house[:, :, 1]], axis=-1)
    return pos, rot6d, Rotation.from_matrix(house).as_quat()


def robomind_ur_grip_closure(joint: np.ndarray) -> np.ndarray:
    """``[n]`` gripper closure in ``[0, 1]``, 0 = open -- the raw column, clipped."""
    q = np.asarray(joint, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] <= UR_GRIPPER_COL:
        raise ValueError(f"joint must have shape (n, >{UR_GRIPPER_COL}); got {q.shape}")
    return np.clip(q[:, UR_GRIPPER_COL], 0.0, 1.0)


def robomind_ur_episode_grip_intent(
    command_joint: np.ndarray, measured_joint0: np.ndarray
) -> tuple[np.ndarray, bool]:
    """``([L] int8 intent, init)`` for ONE episode from its ``actions.joint_position`` rows."""
    x = robomind_ur_grip_closure(command_joint)
    m0 = robomind_ur_grip_closure(np.reshape(measured_joint0, (1, -1)))
    init = float(m0[0]) >= GRIP_INIT_CLOSURE
    return episode_intent(x, GRIP_INTENT_RULE, init=init), init


def robomind_ur_shift_native(
    row_action: np.ndarray, start: int, ep_start: int, n_rows: int
) -> np.ndarray:
    """``[n_rows, 7]`` raw commands, shifted so row t is the command that PRODUCED pose t."""
    if n_rows < 1:
        raise ValueError(f"n_rows must be >= 1; got {n_rows}")
    if start < ep_start:
        raise ValueError(f"start {start} precedes its episode's first frame {ep_start}")
    first = start - 1
    if first >= ep_start:
        return np.asarray(row_action[first : first + n_rows], dtype=np.float64)
    rows = np.asarray(row_action[ep_start : ep_start + n_rows - 1], dtype=np.float64)
    return np.concatenate([rows[:1], rows], axis=0)


def robomind_ur_window(
    row_joint: np.ndarray,
    start: int,
    ep_start: int,
    n_rows: int,
    *,
    grip_intent: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One window's ``(action, action_valid)`` -- the reader's and the stats row source's one path."""
    nat = robomind_ur_shift_native(row_joint, start, ep_start, n_rows)
    return robomind_ur_aligned_action_and_valid(
        nat,
        nat,
        anchor_joint=np.asarray(row_joint[ep_start]),
        grip_intent=grip_intent,
    )


def robomind_ur_episode_window(
    command_joint: np.ndarray,
    measured_joint0: np.ndarray,
    offset: int,
    n_rows: int,
    *,
    episode_intent: tuple[np.ndarray, bool] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One window of ONE episode -- the reader's and the stats row source's single path."""
    c, init = (
        robomind_ur_episode_grip_intent(command_joint, measured_joint0)
        if episode_intent is None
        else episode_intent
    )
    grip = intent_at(c, [int(offset) - 1 + k for k in range(int(n_rows))], init=init)
    return robomind_ur_window(
        command_joint, int(offset), 0, int(n_rows), grip_intent=grip
    )


def robomind_ur_aligned_action_and_valid(
    joint: np.ndarray,
    native_action: np.ndarray,
    *,
    anchor_joint: np.ndarray,
    grip_intent: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(action[n, 55], action_valid[n, 55])`` from one window's raw columns."""
    q = np.asarray(joint, dtype=np.float64)
    nat = np.asarray(native_action, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != ROBOMIND_UR_NATIVE_DIM:
        raise ValueError(
            f"joint must have shape (n, {ROBOMIND_UR_NATIVE_DIM}); got {q.shape}"
        )
    if nat.shape != (q.shape[0], ROBOMIND_UR_NATIVE_DIM):
        raise ValueError(
            f"native_action must have shape ({q.shape[0]}, "
            f"{ROBOMIND_UR_NATIVE_DIM}); got {nat.shape}"
        )
    anchor = np.asarray(anchor_joint, dtype=np.float64).reshape(1, -1)
    if anchor.shape != (1, ROBOMIND_UR_NATIVE_DIM):
        raise ValueError(
            f"anchor_joint must have shape ({ROBOMIND_UR_NATIVE_DIM},); "
            f"got {anchor.shape[1:]}"
        )
    n_rows = q.shape[0]

    pos, _rot6d, quat = robomind_ur_aligned_pose(q)
    anchor_pos, _, anchor_quat = robomind_ur_aligned_pose(anchor)

    rel = relative_block(
        n_rows,
        quat_order="xyzw",
        anchor=RelativeAnchor(
            right_pos=anchor_pos[0],
            right_quat=anchor_quat[0],
            right_joint=anchor[0, :UR_ARM_JOINTS],
        ),
        right_pos=pos,
        right_quat=quat,
        right_joint=q[:, :UR_ARM_JOINTS],
    )

    action = np.zeros((n_rows, ROBOMIND_UR_ACTION_DIM), dtype=np.float32)
    action[:, REL_SLICE] = rel.values
    action[:, NATIVE_SLICE] = nat
    if grip_intent is None:
        mid = 0.5 * (GRIP_INTENT_RULE.on + GRIP_INTENT_RULE.off)
        intent = (robomind_ur_grip_closure(nat) >= mid).astype(np.float32)
    else:
        intent = np.asarray(grip_intent, dtype=np.float32).reshape(-1)
        if intent.shape != (n_rows,):
            raise ValueError(
                f"grip_intent must have shape ({n_rows},); got {intent.shape}"
            )
    action[:, GRIP_CHANNEL] = intent

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=False,
        abs_right=False,
        native_valid=np.ones((n_rows, ROBOMIND_UR_NATIVE_DIM), dtype=np.float32),
    )
    valid[:, GRIP_CHANNEL] = 1.0
    if valid.shape != action.shape:
        raise RuntimeError(
            f"action_valid {valid.shape} does not match action {action.shape}"
        )
    return action, valid


class RoboMINDURAlignedDataset(RoboMINDURDataset):
    """RoboMIND UR5e emitting the 55-wide aligned action, Case B (``[chunk_length + 1, 55]``)."""

    def __init__(
        self, *args: Any, latent_action: dict | None = None, **kwargs: Any
    ) -> None:
        kwargs.setdefault("action_normalization", None)
        super().__init__(*args, **kwargs)
        self._latent_action = as_plain_dict(latent_action)
        self._core_key = _IMAGE_FEATURE
        self._aux_keys: tuple[str, ...] = ()
        self._dp_epoch_hint = 0
        check_robomind_ur_aligned_registration()
        self._restamp_aligned_identity()
        self._row_joint, self._row_episode = self._read_joint_columns()
        self._ep_starts, self._win_ep, self._win_start = self._build_window_index()
        self._emit_action_valid = True
        self._pending_valid: np.ndarray | None = None

    @staticmethod
    def _init_mujoco() -> tuple[None, None, int]:
        """No MuJoCo model -- this member's FK is :func:`ur5e_flange_pose`."""
        return None, None, -1

    def _restamp_aligned_identity(self) -> None:
        """Set the aligned-layout domain and stats file on the parent reader's fields."""
        self._domain_name = ROBOMIND_UR_ALIGNED_DOMAIN
        self._domain_id = get_domain_id(ROBOMIND_UR_ALIGNED_DOMAIN)
        self._aligned_stats_file = _aligned_stats_path()
        if hasattr(self, "_embodiment_type"):
            self._embodiment_type = ROBOMIND_UR_ALIGNED_DOMAIN

    @classmethod
    def _stats_path(cls) -> Path:
        return _aligned_stats_path()

    def _normalizer_path(self) -> Path:
        return _aligned_stats_path()

    @property
    def action_dim(self) -> int:
        return ROBOMIND_UR_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*robomind_ur_aligned_components())

    def _read_joint_columns(self) -> tuple[np.ndarray, np.ndarray]:
        """``([N, 7] float64, [N] int64)`` -- the command column and each row's episode."""
        rows = self._rows
        joint = np.asarray(
            [row[_ACTION_JOINT_FEATURE] for row in rows], dtype=np.float64
        )
        episode = np.asarray(
            [int(row["episode_index"]) for row in rows], dtype=np.int64
        )
        if joint.ndim != 2 or joint.shape[1] != ROBOMIND_UR_NATIVE_DIM:
            raise ValueError(
                f"{_ACTION_JOINT_FEATURE} must be {ROBOMIND_UR_NATIVE_DIM}-wide; "
                f"got {joint.shape}"
            )
        return joint, episode

    def _build_window_index(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(ep_starts, win_ep, win_start)`` for every window that fits inside one episode."""
        _, starts = np.unique(self._row_episode, return_index=True)
        starts = np.sort(starts.astype(np.int64))
        stops = np.append(starts[1:], len(self._row_episode))
        need = self._chunk_length + 1
        win_ep: list[int] = []
        win_start: list[int] = []
        for ep, (lo, hi) in enumerate(zip(starts.tolist(), stops.tolist())):
            for s in range(lo, hi - need + 1, self._sample_stride):
                win_ep.append(ep)
                win_start.append(s)
        if not win_start:
            logger.warning(
                "no episode in %s is at least %d frames long; the dataset is empty",
                self._root,
                need,
            )
        return (
            starts,
            np.asarray(win_ep, dtype=np.int64),
            np.asarray(win_start, dtype=np.int64),
        )

    def __len__(self) -> int:
        return int(self._win_start.size)

    def _episode_grip_intent(self, ep_idx: int) -> tuple[np.ndarray, bool]:
        """The episode's ``([L] intent, init)``, cached per worker."""

        def build() -> tuple[np.ndarray, bool]:
            lo = int(self._ep_starts[ep_idx])
            hi = (
                int(self._ep_starts[ep_idx + 1])
                if ep_idx + 1 < len(self._ep_starts)
                else len(self._row_episode)
            )
            measured0 = np.asarray(
                self._rows[lo][_STATE_JOINT_FEATURE], dtype=np.float64
            ).reshape(-1)
            return robomind_ur_episode_grip_intent(self._row_joint[lo:hi], measured0)

        cache = getattr(self, "_grip_cache", None)
        if cache is None:
            cache = self._grip_cache = EpisodeIntentCache()
        return cache.get(int(ep_idx), build)

    def window_grip_intent(self, start: int, ep_idx: int, n_rows: int) -> np.ndarray:
        """``[n_rows]``: row 0 at ``start - 1``, row k at ``start + k - 1`` (the native rows)."""
        c, init = self._episode_grip_intent(ep_idx)
        f0 = int(start) - int(self._ep_starts[ep_idx])
        return intent_at(c, [f0 - 1 + k for k in range(n_rows)], init=init)

    def _encoder_cfg(self) -> dict[str, Any]:
        """The encoder config for THIS sample, ``num_aux_views`` DERIVED from our own cameras."""
        return {
            **(self._latent_action or {}),
            "num_aux_views": 2 * len(self._aux_keys),
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        mode = self._choose_mode()
        idx = int(idx)
        start = int(self._win_start[idx])
        ep_idx = int(self._win_ep[idx])
        ep_start = int(self._ep_starts[ep_idx])
        n_rows = self._chunk_length + 1
        stop = start + n_rows

        observation_rows = self._rows[start:stop]
        episode = self._episodes[int(observation_rows[0]["episode_index"])]
        task = self._tasks[int(observation_rows[0]["task_index"])]
        ai_caption = random.choice(
            [part.strip() for part in task.split(" | ") if part.strip()] or [task]
        )
        video = self._load_video(episode, observation_rows)

        ep_stop = (
            int(self._ep_starts[ep_idx + 1])
            if ep_idx + 1 < len(self._ep_starts)
            else len(self._row_episode)
        )
        action_np, valid = robomind_ur_episode_window(
            self._row_joint[ep_start:ep_stop],
            np.asarray(self._rows[ep_start][_STATE_JOINT_FEATURE], dtype=np.float64),
            start - ep_start,
            n_rows,
            episode_intent=self._episode_grip_intent(ep_idx),
        )
        action = torch.from_numpy(action_np)

        offset = start - ep_start
        _t_clip, _views, action = truncate_to_clip(
            self._latent_action,
            {_IMAGE_FEATURE: video},
            action,
            ep_idx,
            offset,
            self._dp_epoch_hint,
        )
        video = _views[_IMAGE_FEATURE]
        self._pending_valid = valid[: int(action.shape[0])]

        extras: dict[str, Any] = {}
        if self._latent_action is not None:
            extras["latent_action_present"] = torch.tensor(
                choose_present_slots(
                    self._latent_action, ep_idx, offset, self._dp_epoch_hint
                ),
                dtype=torch.bool,
            )
            extras.update(
                build_encoder_slots(
                    self._encoder_cfg(),
                    {_IMAGE_FEATURE: video},
                    core_key=self._core_key,
                    aux_keys=self._aux_keys,
                    camera_labels=[_CAMERA_LABEL],
                    episode_idx=ep_idx,
                    start=offset,
                    epoch=self._dp_epoch_hint,
                    dataset_name="RoboMINDUR",
                )
            )

        return self._build_result(
            mode=mode,
            video=video,
            action=action,
            ai_caption=ai_caption,
            **extras,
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
        """Attach the ``[T, 55]`` mask built alongside this sample's action."""
        valid = self._pending_valid
        self._pending_valid = None
        if valid is None:
            raise RuntimeError(
                "no action_valid stashed for this sample. `_build_result` was reached without a "
                "preceding action build; the all-ones default would unmask this member's blank "
                "absolute block [0:20], its blank left relative block and its blank 7th joint "
                "channel -- 35 of 55 channels trained toward a literal zero."
            )
        if valid.shape != tuple(action.shape):
            raise RuntimeError(
                f"stashed action_valid is {valid.shape}, action is {tuple(action.shape)}"
            )
        extras.setdefault("action_valid", torch.from_numpy(valid).clone())
        return super(RoboMINDURDataset, self)._build_result(
            mode=mode, video=video, action=action, ai_caption=ai_caption, **extras
        )


def _half_q_span(chunk: np.ndarray) -> float:
    """Half the 1st-to-99th percentile span of ``chunk``, over all its channels pooled."""
    flat = np.asarray(chunk, dtype=np.float64).reshape(-1)
    flat = flat[np.isfinite(flat)]
    lo, hi = np.percentile(flat, [1.0, 99.0])
    return float(hi - lo) / 2.0


__all__ = [
    "DEFAULT_VIEW_HW",
    "check_robomind_ur_aligned_registration",
    "ROBOMIND_UR_ACTION_DIM",
    "ROBOMIND_UR_ALIGNED_DOMAIN",
    "ROBOMIND_UR_NATIVE_DIM",
    "robomind_ur_aligned_pose",
    "robomind_ur_aligned_components",
    "robomind_ur_native_components",
    "robomind_ur_grip_closure",
    "robomind_ur_shift_native",
    "robomind_ur_aligned_action_and_valid",
    "robomind_ur_episode_window",
    "robomind_ur_window",
    "RoboMINDURAlignedDataset",
    "TOOL_Z_OFFSET_M",
    "UR5E_DH_A",
    "UR5E_DH_ALPHA",
    "UR5E_DH_D",
    "ur5e_flange_pose",
]
