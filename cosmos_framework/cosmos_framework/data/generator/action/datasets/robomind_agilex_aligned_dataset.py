# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboMIND ``agilex_3rgb`` in the aligned action layout: 48 shared + 14 native = **62**."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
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
    ALIGNED_WIDTH,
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
    SCHMITT_RELEASE_FALL,
)
from cosmos_framework.data.generator.action.datasets.base_dataset import (
    ActionBaseDataset,
)
from cosmos_framework.data.generator.action.domain_utils import (
    EMBODIMENT_TO_RAW_ACTION_DIM,
    get_domain_id,
)
from cosmos_framework.data.generator.action.tool_frames import (
    ARX_X5A,
    ROT_ARX_LINK6,
    to_grip_centre,
    to_house_rotation,
)
from scipy.spatial.transform import Rotation

logger: logging.Logger = logging.getLogger(__name__)

ROBOMIND_AGILEX_ALIGNED_DOMAIN: str = "robomind_agilex_aligned"

AGILEX_ARM_JOINTS: int = 6
AGILEX_JOINT_DIM: int = 7
AGILEX_EE_DIM: int = 7

ROBOMIND_AGILEX_NATIVE_DIM: int = 2 * AGILEX_JOINT_DIM
ROBOMIND_AGILEX_ACTION_DIM: int = SHARED_ACTION_DIM + ROBOMIND_AGILEX_NATIVE_DIM

NATIVE_LEFT_ARM: slice = slice(0, AGILEX_ARM_JOINTS)
NATIVE_LEFT_GRIPPER: int = AGILEX_ARM_JOINTS
NATIVE_RIGHT_ARM: slice = slice(AGILEX_JOINT_DIM, AGILEX_JOINT_DIM + AGILEX_ARM_JOINTS)
NATIVE_RIGHT_GRIPPER: int = AGILEX_JOINT_DIM + AGILEX_ARM_JOINTS

_NATIVE_BLOCK_WIDTHS: tuple[tuple[str, int], ...] = (
    ("left_native_arm_joint", AGILEX_ARM_JOINTS),
    ("left_native_unscaled_gripper", 1),
    ("right_native_arm_joint", AGILEX_ARM_JOINTS),
    ("right_native_unscaled_gripper", 1),
)

GRIPPER_FULL_SCALE: float = 5.4

GRIP_INTENT_RULE: Schmitt = Schmitt(on=0.20, off=0.10, fall=SCHMITT_RELEASE_FALL)
GRIP_INIT_CLOSURE: float = 0.15
GRIP_CHANNELS: tuple[int, int] = (ABS_LEFT_SLICE.stop - 1, ABS_RIGHT_SLICE.stop - 1)


AGILEX_CAMERA_KEYS: tuple[str, ...] = (
    "observation.images.camera_front",
    "observation.images.camera_left_wrist",
    "observation.images.camera_right_wrist",
)

RENDERED_CAMERA_KEY: str = AGILEX_CAMERA_KEYS[0]

CAM_LEFT_WRIST: str = AGILEX_CAMERA_KEYS[1]
CAM_RIGHT_WRIST: str = AGILEX_CAMERA_KEYS[2]

CORE_KEY: str = RENDERED_CAMERA_KEY
AUX_KEYS: tuple[str, ...] = tuple(AGILEX_CAMERA_KEYS[1:])

VIEW_PHRASE: dict[str, str] = {
    RENDERED_CAMERA_KEY: (
        "a fixed camera in front of the table, showing both arms and the whole workspace"
    ),
    CAM_LEFT_WRIST: "a camera mounted on the left arm's wrist, looking out along its gripper",
    CAM_RIGHT_WRIST: "a camera mounted on the right arm's wrist, looking out along its gripper",
}

_SINGLE_VIEWPOINT: dict[str, str] = {
    RENDERED_CAMERA_KEY: "third_person_view",
    CAM_LEFT_WRIST: "wrist_view",
    CAM_RIGHT_WRIST: "wrist_view",
}

_WRIST_HIDES_ARM: dict[str, str] = {
    CAM_LEFT_WRIST: "right",
    CAM_RIGHT_WRIST: "left",
}

_NATIVE_ARM: dict[str, slice] = {
    "left": slice(SHARED_ACTION_DIM, SHARED_ACTION_DIM + AGILEX_JOINT_DIM),
    "right": slice(
        SHARED_ACTION_DIM + AGILEX_JOINT_DIM,
        SHARED_ACTION_DIM + ROBOMIND_AGILEX_NATIVE_DIM,
    ),
}

DEFAULT_VIEW_HW: tuple[int, int] = (288, 384)

_NORMALIZER_DIR = normalizer_stats_dir()


AUX_ASPECT: float = 4 / 3


def _aligned_stats_path() -> Path:
    """Stats for this member's 62-wide aligned layout."""
    return _NORMALIZER_DIR / "robomind_agilex_aligned_stats.json"


def check_robomind_agilex_aligned_registration() -> int:
    """Return the domain id, refusing to construct against a half-applied registration."""
    domain_id = get_domain_id(ROBOMIND_AGILEX_ALIGNED_DOMAIN)
    for table_name, table in (
        ("domain_utils.EMBODIMENT_TO_RAW_ACTION_DIM", EMBODIMENT_TO_RAW_ACTION_DIM),
        ("aligned_action.ALIGNED_WIDTH", ALIGNED_WIDTH),
    ):
        if ROBOMIND_AGILEX_ALIGNED_DOMAIN not in table:
            raise RuntimeError(
                f"{ROBOMIND_AGILEX_ALIGNED_DOMAIN!r} is missing from {table_name}. Add "
                f'"{ROBOMIND_AGILEX_ALIGNED_DOMAIN}": {ROBOMIND_AGILEX_ACTION_DIM},'
            )
        if table[ROBOMIND_AGILEX_ALIGNED_DOMAIN] != ROBOMIND_AGILEX_ACTION_DIM:
            raise RuntimeError(
                f"{table_name}[{ROBOMIND_AGILEX_ALIGNED_DOMAIN!r}] is "
                f"{table[ROBOMIND_AGILEX_ALIGNED_DOMAIN]} but this member emits "
                f"{ROBOMIND_AGILEX_ACTION_DIM} channels. At inference the served action is unpadded to "
                "the table's width, so the disagreement drops a trailing block silently."
            )
    return domain_id


def robomind_agilex_aligned_components() -> list[Any]:
    """The 62 aligned-layout channels as ``ActionSpec`` components."""
    return [
        *shared_spec_blocks(),
        Joint(n=AGILEX_ARM_JOINTS, label="arm_joint", prefix="left_native"),
        Gripper(prefix="left_native_unscaled"),
        Joint(n=AGILEX_ARM_JOINTS, label="arm_joint", prefix="right_native"),
        Gripper(prefix="right_native_unscaled"),
    ]


def robomind_agilex_gripper_closure(joint: np.ndarray) -> np.ndarray:
    """``[n]`` closure in ``[0, 1]``, 0 = open, from ``joint_position``'s gripper column."""
    q = np.asarray(joint, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != AGILEX_JOINT_DIM:
        raise ValueError(
            f"joint must have shape (n, {AGILEX_JOINT_DIM}); got {q.shape}"
        )
    return np.clip(q[:, AGILEX_ARM_JOINTS] / GRIPPER_FULL_SCALE, 0.0, 1.0)


def robomind_agilex_aligned_pose(
    end_effector: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(pos[n,3], rot6d[n,6], quat_xyzw[n,4])`` from one arm's ``end_effector`` rows."""
    ee = np.asarray(end_effector, dtype=np.float64)
    if ee.ndim != 2 or ee.shape[1] != AGILEX_EE_DIM:
        raise ValueError(
            f"end_effector must have shape (n, {AGILEX_EE_DIM}); got {ee.shape}"
        )
    matrices = Rotation.from_euler("xyz", ee[:, 3:6]).as_matrix()
    house = to_house_rotation(matrices, ROT_ARX_LINK6)
    rot6d = np.concatenate([house[:, :, 0], house[:, :, 1]], axis=-1)
    pos = to_grip_centre(ee[:, 0:3], matrices, ARX_X5A)
    return pos, rot6d, Rotation.from_matrix(house).as_quat()


def robomind_agilex_episode_grip_intent(
    action_joint: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """``([L, 2] int8 intent, [2] init)`` for ONE episode, LEFT then RIGHT."""
    out, init = [], []
    for act in action_joint:
        x = robomind_agilex_gripper_closure(act)
        init.append(bool(x.shape[0]) and float(x[0]) >= GRIP_INIT_CLOSURE)
        out.append(episode_intent(x, GRIP_INTENT_RULE, init=init[-1]))
    return np.stack(out, axis=1), np.asarray(init, dtype=bool)


def _abs_arm_block(end_effector: np.ndarray, joint: np.ndarray) -> np.ndarray:
    """``[n, 10]`` pos(3) + rot6d(6) + closure(1) for one arm."""
    pos, rot6d, _ = robomind_agilex_aligned_pose(end_effector)
    closure = robomind_agilex_gripper_closure(joint)[:, None]
    return np.concatenate([pos, rot6d, closure], axis=-1)


def _check_window(name: str, array: np.ndarray, n_rows: int, width: int) -> np.ndarray:
    """Validate one ``[n_rows, width]`` input and widen to float64."""
    a = np.asarray(array, dtype=np.float64)
    if a.shape != (n_rows, width):
        raise ValueError(f"{name} must have shape ({n_rows}, {width}); got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return a


def robomind_agilex_aligned_action_and_valid(
    end_effector_left: np.ndarray,
    end_effector_right: np.ndarray,
    joint_left: np.ndarray,
    joint_right: np.ndarray,
    *,
    anchor_end_effector_left: np.ndarray,
    anchor_end_effector_right: np.ndarray,
    anchor_joint_left: np.ndarray,
    anchor_joint_right: np.ndarray,
    grip_intent: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(action[n, 62], action_valid[n, 62])`` from one window's raw columns."""
    n_rows = int(np.asarray(end_effector_left).shape[0])
    ee_l = _check_window("end_effector_left", end_effector_left, n_rows, AGILEX_EE_DIM)
    ee_r = _check_window(
        "end_effector_right", end_effector_right, n_rows, AGILEX_EE_DIM
    )
    q_l = _check_window("joint_left", joint_left, n_rows, AGILEX_JOINT_DIM)
    q_r = _check_window("joint_right", joint_right, n_rows, AGILEX_JOINT_DIM)
    anchors = {
        "anchor_end_effector_left": (anchor_end_effector_left, AGILEX_EE_DIM),
        "anchor_end_effector_right": (anchor_end_effector_right, AGILEX_EE_DIM),
        "anchor_joint_left": (anchor_joint_left, AGILEX_JOINT_DIM),
        "anchor_joint_right": (anchor_joint_right, AGILEX_JOINT_DIM),
    }
    rows = {
        name: _check_window(name, np.reshape(value, (1, -1)), 1, width)
        for name, (value, width) in anchors.items()
    }

    pos_l, _, quat_l = robomind_agilex_aligned_pose(ee_l)
    pos_r, _, quat_r = robomind_agilex_aligned_pose(ee_r)
    anchor_pos_l, _, anchor_quat_l = robomind_agilex_aligned_pose(
        rows["anchor_end_effector_left"]
    )
    anchor_pos_r, _, anchor_quat_r = robomind_agilex_aligned_pose(
        rows["anchor_end_effector_right"]
    )

    rel = relative_block(
        n_rows,
        quat_order="xyzw",
        anchor=RelativeAnchor(
            left_pos=anchor_pos_l[0],
            left_quat=anchor_quat_l[0],
            right_pos=anchor_pos_r[0],
            right_quat=anchor_quat_r[0],
            left_joint=rows["anchor_joint_left"][0, :AGILEX_ARM_JOINTS],
            right_joint=rows["anchor_joint_right"][0, :AGILEX_ARM_JOINTS],
        ),
        left_pos=pos_l,
        left_quat=quat_l,
        right_pos=pos_r,
        right_quat=quat_r,
        left_joint=q_l[:, :AGILEX_ARM_JOINTS],
        right_joint=q_r[:, :AGILEX_ARM_JOINTS],
    )

    action = np.zeros((n_rows, ROBOMIND_AGILEX_ACTION_DIM), dtype=np.float32)
    action[:, ABS_LEFT_SLICE] = _abs_arm_block(ee_l, q_l)
    action[:, ABS_RIGHT_SLICE] = _abs_arm_block(ee_r, q_r)
    if grip_intent is None:
        mid = 0.5 * (GRIP_INTENT_RULE.on + GRIP_INTENT_RULE.off)
        intent = (action[:, list(GRIP_CHANNELS)] >= mid).astype(np.float32)
    else:
        intent = np.asarray(grip_intent, dtype=np.float32).reshape(n_rows, 2)
    action[:, list(GRIP_CHANNELS)] = intent
    action[:, REL_SLICE] = rel.values
    action[:, NATIVE_SLICE] = np.concatenate([q_l, q_r], axis=-1)

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=True,
        abs_right=True,
        native_valid=np.ones((n_rows, ROBOMIND_AGILEX_NATIVE_DIM), dtype=np.float32),
    )
    if valid.shape != action.shape:
        raise RuntimeError(
            f"action_valid {valid.shape} does not match action {action.shape}"
        )
    return action, valid


_RAW_BLOCKS: frozenset[str] = frozenset(
    {
        "left_rot",
        "right_rot",
        "left_gripper",
        "right_gripper",
        "left_rel_quat",
        "right_rel_quat",
    }
)
_POS_BLOCKS: frozenset[str] = frozenset({"left_pos", "right_pos"})
_REL_POS_BLOCKS: frozenset[str] = frozenset({"left_rel_pos", "right_rel_pos"})
_REL_JOINT_BLOCKS: frozenset[str] = frozenset({"left_rel_joint", "right_rel_joint"})

_NATIVE_ARM_BLOCKS: frozenset[str] = frozenset(
    {"left_native_arm_joint", "right_native_arm_joint"}
)
_NATIVE_GRIP_BLOCKS: frozenset[str] = frozenset(
    {"left_native_unscaled_gripper", "right_native_unscaled_gripper"}
)


def _half_q_span(chunk: np.ndarray) -> float:
    flat = chunk.reshape(-1)
    flat = flat[np.isfinite(flat)]
    lo, hi = np.percentile(flat, [1.0, 99.0])
    return float(hi - lo) / 2.0


_EE = "end_effector"
_JOINT = "joint_position"


def robomind_agilex_feature(kind: str, stream: str, side: str) -> str:
    """The LeRobot column name, ``<kind>.<stream>_<side>`` (e.g. ``actions.end_effector_left``)."""
    if kind not in ("observation.states", "actions"):
        raise ValueError(
            f"kind must be 'observation.states' or 'actions'; got {kind!r}"
        )
    if stream not in (_EE, _JOINT):
        raise ValueError(f"stream must be {_EE!r} or {_JOINT!r}; got {stream!r}")
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right'; got {side!r}")
    return f"{kind}.{stream}_{side}"


def splice_case_b(
    state_rows: np.ndarray, action_rows: np.ndarray, n_rows: int
) -> np.ndarray:
    """``[n_rows, W]`` Case B: row 0 the measured state, rows 1.. the first ``n_rows - 1`` commands."""
    if n_rows < 1:
        raise ValueError(f"n_rows must be >= 1; got {n_rows}")
    state = np.asarray(state_rows, dtype=np.float64)
    action = np.asarray(action_rows, dtype=np.float64)
    if state.shape != (n_rows,) + state.shape[1:] or state.ndim != 2:
        raise ValueError(f"state_rows must have shape ({n_rows}, W); got {state.shape}")
    if action.shape != state.shape:
        raise ValueError(
            f"action_rows {action.shape} must match state_rows {state.shape}"
        )
    return np.concatenate([state[:1], action[: n_rows - 1]], axis=0)


def robomind_agilex_episode_window(
    episode: dict[str, np.ndarray],
    offset: int,
    n_rows: int,
    *,
    episode_intent: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One window of ONE episode -- the reader's and the stats row source's single path."""
    offset, n_rows = int(offset), int(n_rows)
    stop = offset + n_rows

    def spliced(stream: str, side: str) -> np.ndarray:
        return splice_case_b(
            episode[f"state_{stream}_{side}"][offset:stop],
            episode[f"action_{stream}_{side}"][offset:stop],
            n_rows,
        )

    c, init = (
        robomind_agilex_episode_grip_intent(
            (
                episode["action_joint_position_left"],
                episode["action_joint_position_right"],
            )
        )
        if episode_intent is None
        else episode_intent
    )
    frames = [offset - 1 + k for k in range(n_rows)]
    grip = np.stack(
        [intent_at(c[:, a], frames, init=bool(init[a])) for a in (0, 1)], axis=1
    )
    return robomind_agilex_aligned_action_and_valid(
        spliced(_EE, "left"),
        spliced(_EE, "right"),
        spliced(_JOINT, "left"),
        spliced(_JOINT, "right"),
        anchor_end_effector_left=episode["state_end_effector_left"][0],
        anchor_end_effector_right=episode["state_end_effector_right"][0],
        anchor_joint_left=episode["state_joint_position_left"][0],
        anchor_joint_right=episode["state_joint_position_right"][0],
        grip_intent=grip,
    )


class RoboMINDAgilexAlignedDataset(ActionBaseDataset):
    """RoboMIND ``agilex_3rgb`` emitting the 62-wide aligned action, Case B (``[chunk_length + 1, 62]``)."""

    def __init__(
        self,
        root: str,
        fps: float = 30.0,
        chunk_length: int = 16,
        mode: str = "joint",
        pose_convention: str = "backward_framewise",
        tolerance_s: float = 1e-4,
        viewpoint: str = "third_person_view",
        action_normalization: str | None = None,
        sample_stride: int = 1,
        view_hw: tuple[int, int] = DEFAULT_VIEW_HW,
        view_policy: str = "all",
        p_single_view: float = 0.5,
        mask_unobserved_arm: bool = True,
        match_encoder_views: bool = True,
        latent_action: dict | None = None,
    ) -> None:
        if viewpoint != "third_person_view":
            raise NotImplementedError(
                "RoboMINDAgilexAlignedDataset derives each sample's viewpoint from its own view "
                "draw; a caller cannot pin one. Use `view_policy=` to change what is rendered."
            )
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            VIEW_POLICIES,
        )

        if view_policy not in VIEW_POLICIES:
            raise ValueError(
                f"view_policy must be one of {VIEW_POLICIES}, got {view_policy!r}"
            )
        self._view_policy = view_policy
        self._p_single_view = float(p_single_view)
        self._mask_unobserved_arm = bool(mask_unobserved_arm)
        self._match_encoder_views = bool(match_encoder_views)
        self._latent_action = latent_action
        self._view_hw = (int(view_hw[0]), int(view_hw[1]))
        if min(self._view_hw) < 1:
            raise ValueError(f"view_hw must be positive; got {view_hw!r}")
        self._check_latent_action_cfg(int(chunk_length))
        check_robomind_agilex_aligned_registration()
        super().__init__(
            root=root,
            domain_name=ROBOMIND_AGILEX_ALIGNED_DOMAIN,
            fps=fps,
            chunk_length=chunk_length,
            mode=mode,
            pose_convention=pose_convention,
            tolerance_s=tolerance_s,
            viewpoint=viewpoint,
            action_normalization=action_normalization,
            sample_stride=sample_stride,
        )
        self._columns, self._row_episode, self._row_task, self._row_timestamp = (
            self._read_columns()
        )
        self._ep_vals, self._ep_starts = np.unique(self._row_episode, return_index=True)
        self._starts = self._valid_window_starts()
        self._emit_action_valid = True
        self._pending_valid: np.ndarray | None = None
        logger.info(
            "robomind agilex aligned: %d episodes, %d frames, %d windows at chunk_length=%d, "
            "view_policy=%s p_single_view=%.2f mask_unobserved_arm=%s latent_action=%s",
            len(self._ep_vals),
            len(self._row_episode),
            len(self._starts),
            self._chunk_length,
            self._view_policy,
            self._p_single_view,
            self._mask_unobserved_arm,
            self._latent_action is not None,
        )

    def _check_latent_action_cfg(self, chunk_length: int) -> None:
        """What the latent-action config must satisfy for THIS member, checked before the index is built."""
        if self._latent_action is None:
            return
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

    @property
    def action_dim(self) -> int:
        return ROBOMIND_AGILEX_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*robomind_agilex_aligned_components())

    @classmethod
    def _stats_path(cls) -> Path:
        return _aligned_stats_path()

    def _data_parquets(self) -> list[Path]:
        """Every data parquet, newest LeRobot layout first."""
        for pattern in ("chunk-*/file-*.parquet", "chunk-*/episode_*.parquet"):
            found = sorted((self._root / "data").glob(pattern))
            if found:
                return found
        raise FileNotFoundError(f"No data parquet found under {self._root / 'data'}.")

    def _read_columns(
        self,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
        """The eight pose/joint columns plus the index columns, in global row order."""
        wanted = {
            f"{kind}_{stream}_{side}": robomind_agilex_feature(
                feature_kind, stream, side
            )
            for kind, feature_kind in (
                ("state", "observation.states"),
                ("action", "actions"),
            )
            for stream in (_EE, _JOINT)
            for side in ("left", "right")
        }
        meta_cols = ["index", "episode_index", "task_index", "timestamp"]
        parts: dict[str, list[np.ndarray]] = {k: [] for k in (*wanted, *meta_cols)}
        for path in self._data_parquets():
            table = pq.read_table(path, columns=[*meta_cols, *wanted.values()])
            for key, column in wanted.items():
                parts[key].append(
                    np.asarray(table[column].to_pylist(), dtype=np.float64)
                )
            for key in meta_cols:
                parts[key].append(np.asarray(table[key].to_numpy()))
        order = np.argsort(
            np.concatenate(parts["index"]).astype(np.int64), kind="stable"
        )
        columns = {k: np.concatenate(parts[k], axis=0)[order] for k in wanted}
        return (
            columns,
            np.concatenate(parts["episode_index"]).astype(np.int64)[order],
            np.concatenate(parts["task_index"]).astype(np.int64)[order],
            np.concatenate(parts["timestamp"]).astype(np.float64)[order],
        )

    def _valid_window_starts(self) -> np.ndarray:
        """Global row indices whose whole ``chunk_length + 1`` window lies inside one episode."""
        n_rows = self._chunk_length + 1
        stops = np.append(self._ep_starts[1:], len(self._row_episode))
        starts = np.concatenate(
            [
                np.arange(lo, hi - n_rows + 1)
                for lo, hi in zip(self._ep_starts, stops)
                if hi - lo >= n_rows
            ]
            or [np.zeros(0, dtype=np.int64)]
        ).astype(np.int64)
        return starts[:: self._sample_stride]

    def __len__(self) -> int:
        return int(len(self._starts))

    def _episode_grip_intent(self, ep: int) -> tuple[np.ndarray, np.ndarray]:
        """The episode's ``([L, 2] intent, [2] init)``, cached per worker."""

        def build() -> tuple[np.ndarray, np.ndarray]:
            cols = self._columns
            lo = int(self._ep_starts[ep])
            hi = (
                int(self._ep_starts[ep + 1])
                if ep + 1 < len(self._ep_starts)
                else len(cols["action_joint_position_left"])
            )
            return robomind_agilex_episode_grip_intent(
                (
                    cols["action_joint_position_left"][lo:hi],
                    cols["action_joint_position_right"][lo:hi],
                )
            )

        cache = getattr(self, "_grip_cache", None)
        if cache is None:
            cache = self._grip_cache = EpisodeIntentCache()
        return cache.get(int(ep), build)

    def window_grip_intent(self, start: int, ep: int, n_rows: int) -> np.ndarray:
        """``[n_rows, 2]``: row 0 at ``start - 1``, row k at ``start + k - 1`` (the splice)."""
        c, init = self._episode_grip_intent(ep)
        f0 = int(start) - int(self._ep_starts[ep])
        frames = [f0 - 1 + k for k in range(n_rows)]
        return np.stack(
            [intent_at(c[:, a], frames, init=bool(init[a])) for a in (0, 1)], axis=1
        )

    def _decode_one(
        self, episode: dict[str, Any], key: str, timestamps: list[float]
    ) -> torch.Tensor:
        """``[T, 3, H, W]`` for ONE camera, at native size."""
        from lerobot.datasets.video_utils import decode_video_frames  # noqa: PLC0415

        base = float(episode.get(f"videos/{key}/from_timestamp", 0.0))
        return decode_video_frames(
            self._video_path(episode, key),
            [base + ts for ts in timestamps],
            self._tolerance_s,
        )

    def _decode_views(
        self, episode: dict[str, Any], timestamps: list[float]
    ) -> dict[str, torch.Tensor]:
        """``{camera key: [T, 3, 480, 640]}`` at NATIVE size, every camera, in slot order."""
        return {
            key: self._decode_one(episode, key, timestamps)
            for key in AGILEX_CAMERA_KEYS
        }

    def _load_video(
        self,
        episode: dict[str, Any],
        timestamps: list[float],
        keep: tuple[bool, ...] | None = None,
        decoded: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """``[T, 3, H + row, W]`` -- the kept cameras composited, core on top, at ``self._view_hw``."""
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            composite_views,
        )

        views = self._decode_views(episode, timestamps) if decoded is None else decoded
        frames = [views[key] for key in AGILEX_CAMERA_KEYS]
        kept = (
            [i for i, on in enumerate(keep) if on]
            if keep is not None
            else list(range(len(AGILEX_CAMERA_KEYS)))
        )
        if not kept:
            raise ValueError(f"the view draw kept no camera: {keep!r}")
        core = self._resize(frames[kept[0]])
        return composite_views(
            core, [frames[i] for i in kept[1:]], aux_aspect=AUX_ASPECT
        )

    def _resize(self, frames: torch.Tensor) -> torch.Tensor:
        """``[T, 3, H, W]`` at ``self._view_hw``."""
        height, width = self._view_hw
        if tuple(frames.shape[-2:]) == (height, width):
            return frames
        return F.interpolate(
            frames, size=(height, width), mode="bilinear", align_corners=False
        )

    def _draw_views(self, episode_idx: int, start: int) -> tuple[bool, ...]:
        """One flag per camera of :data:`AGILEX_CAMERA_KEYS`, for this sample."""
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            choose_view_subset,
        )

        return choose_view_subset(
            self._view_policy,
            len(AGILEX_CAMERA_KEYS),
            episode_idx=int(episode_idx),
            start=int(start),
            epoch=int(getattr(self, "_dp_epoch_hint", 0)),
            p_single=self._p_single_view,
        )

    def _unobserved_arm(self) -> str | None:
        """The arm this draw cannot see, or None."""
        if not self._mask_unobserved_arm:
            return None
        kept = getattr(self, "_last_kept_keys", None)
        if not kept or len(kept) != 1:
            return None
        return _WRIST_HIDES_ARM.get(kept[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            truncate_to_clip,
        )

        mode = self._choose_mode()
        start = int(self._starts[int(idx)])
        n_rows = self._chunk_length + 1
        ep = int(np.searchsorted(self._ep_starts, start, side="right")) - 1
        ep_start = int(self._ep_starts[ep])
        episode_idx = int(self._ep_vals[ep])
        episode = self._episodes[episode_idx]

        keep = self._draw_views(episode_idx, start)
        self._last_kept_keys: tuple[str, ...] = tuple(
            k for k, on in zip(AGILEX_CAMERA_KEYS, keep) if on
        )

        timestamps = [float(t) for t in self._row_timestamp[start : start + n_rows]]
        views = self._decode_views(episode, timestamps)
        ep_stop = (
            int(self._ep_starts[ep + 1])
            if ep + 1 < len(self._ep_starts)
            else len(self._columns["action_joint_position_left"])
        )
        action_np, valid = robomind_agilex_episode_window(
            {key: column[ep_start:ep_stop] for key, column in self._columns.items()},
            start - ep_start,
            n_rows,
            episode_intent=self._episode_grip_intent(ep),
        )
        action = torch.from_numpy(action_np)
        _t_clip, views, action = truncate_to_clip(
            self._latent_action,
            views,
            action,
            episode_idx,
            start,
            int(getattr(self, "_dp_epoch_hint", 0)),
        )
        valid = valid[: int(action.shape[0])]
        video = self._load_video(episode, timestamps, keep, decoded=views)
        blanked = self._unobserved_arm()
        if blanked is not None:
            valid = blank_unobserved_arm(valid, blanked, native=_NATIVE_ARM[blanked])
        self._pending_valid = valid
        result = self._build_result(
            mode=mode,
            video=video,
            action=action,
            ai_caption=self._tasks[int(self._row_task[start])],
            **self._encoder_extras(views, keep, episode_idx, start),
        )
        result["viewpoint"] = (
            "concat_view"
            if len(self._last_kept_keys) > 1
            else _SINGLE_VIEWPOINT[self._last_kept_keys[0]]
        )
        return result

    def _build_result(
        self,
        *,
        mode: str,
        video: torch.Tensor,
        action: torch.Tensor,
        ai_caption: str,
        **extras: Any,
    ) -> dict[str, Any]:
        """Attach the ``[T, 62]`` mask built alongside this sample's action."""
        valid = self._pending_valid
        self._pending_valid = None
        if valid is None:
            raise RuntimeError(
                "no action_valid stashed for this sample. `_build_result` was reached without a "
                "preceding action build; the all-ones default would unmask this member's blank "
                "seventh rel_joint channel on each arm."
            )
        if valid.shape != tuple(action.shape):
            raise RuntimeError(
                f"stashed action_valid is {valid.shape}, action is {tuple(action.shape)}"
            )
        extras.setdefault("action_valid", torch.from_numpy(valid).clone())
        return super()._build_result(
            mode=mode, video=video, action=action, ai_caption=ai_caption, **extras
        )

    def _encoder_extras(
        self,
        views: dict[str, torch.Tensor],
        keep: tuple[bool, ...],
        episode_idx: int,
        start: int,
    ) -> dict[str, Any]:
        """The ``encoder_*`` keys, or none at all."""
        if self._latent_action is None:
            return {}
        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            build_encoder_slots,
            choose_present_slots,
        )

        epoch = int(getattr(self, "_dp_epoch_hint", 0))
        encoder_cfg = self._latent_action
        if int(encoder_cfg.get("num_aux_views", 0) or 0):
            encoder_cfg = {**encoder_cfg, "num_aux_views": 2 * len(AUX_KEYS)}
        encoder_views = views
        out: dict[str, Any] = {
            "latent_action_present": torch.tensor(
                choose_present_slots(self._latent_action, episode_idx, start, epoch),
                dtype=torch.bool,
            ),
        }
        out.update(
            build_encoder_slots(
                encoder_cfg,
                {k: self._resize(v) for k, v in encoder_views.items()},
                core_key=CORE_KEY,
                aux_keys=AUX_KEYS,
                camera_labels=[VIEW_PHRASE[k] for k in AGILEX_CAMERA_KEYS],
                episode_idx=episode_idx,
                start=start,
                epoch=epoch,
                dataset_name=ROBOMIND_AGILEX_ALIGNED_DOMAIN,
                keep_view_override=(list(keep) if self._match_encoder_views else None),
            )
        )
        return out


__all__ = [
    "AGILEX_ARM_JOINTS",
    "AGILEX_CAMERA_KEYS",
    "AGILEX_EE_DIM",
    "AGILEX_JOINT_DIM",
    "AUX_KEYS",
    "CAM_LEFT_WRIST",
    "CAM_RIGHT_WRIST",
    "check_robomind_agilex_aligned_registration",
    "CORE_KEY",
    "DEFAULT_VIEW_HW",
    "GRIPPER_FULL_SCALE",
    "NATIVE_LEFT_ARM",
    "NATIVE_LEFT_GRIPPER",
    "NATIVE_RIGHT_ARM",
    "NATIVE_RIGHT_GRIPPER",
    "robomind_agilex_aligned_pose",
    "robomind_agilex_episode_window",
    "robomind_agilex_feature",
    "robomind_agilex_gripper_closure",
    "robomind_agilex_aligned_action_and_valid",
    "robomind_agilex_aligned_components",
    "RoboMINDAgilexAlignedDataset",
    "ROBOMIND_AGILEX_ACTION_DIM",
    "ROBOMIND_AGILEX_ALIGNED_DOMAIN",
    "ROBOMIND_AGILEX_NATIVE_DIM",
    "RENDERED_CAMERA_KEY",
    "splice_case_b",
    "VIEW_PHRASE",
]
