# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""HumanGen RoboTwin robot demonstrations (``robotwin_data/``) in the aligned action layout, width 50.

``robotwin_data/`` from the HumanGen release holds 50 task directories (~50 episodes each, LeRobot
v2.1 ``meta/*.jsonl``, one parquet per episode, 50 fps, three 480x640 cameras on the bimanual
aloha-agilex ARX-5 rig). Unlike ``lerobot/robotwin_unified``, which records joint angles and derives
end-effector poses via FK, this release records world-frame end-effector poses directly and has no
joint column:

    channels        block                                 source
    -------------   -----------------------------------   -------------------------------------
    [ 0: 3]  pos    LEFT grip-site position, metres       `state[0:3]`, world -> footprint
    [ 3: 9]  rot6d  LEFT orientation, column convention   `state[3:7]` wxyz, world -> footprint
    [ 9]     grip   LEFT closing intent {0, 1}            direction latch on `1 - openness`
    [10:13]  pos    RIGHT grip-site position              `state[8:11]`
    [13:19]  rot6d  RIGHT orientation                     `state[11:15]`
    [19]     grip   RIGHT closing intent {0, 1}           direction latch on `1 - openness`
    [20:23]  dxyz   LEFT hand, episode-anchored
    [23:27]  dquat  LEFT hand, xyzw, sign-canonicalised
    [27:30]  dxyz   RIGHT hand
    [30:34]  dquat  RIGHT hand
    [34:41]  djoint LEFT arm   blank, 0.0 and masked (no joint column)
    [41:48]  djoint RIGHT arm  blank, 0.0 and masked (no joint column)
    [48]     grip   LEFT commanded openness, raw          `state[7]` row 0, `action[7]` rows
    [49]     grip   RIGHT commanded openness, raw         `state[15]` row 0, `action[15]` rows
"""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from cosmos_framework.data.generator.action.action_normalization import (
    normalizer_stats_dir,
)
from cosmos_framework.data.generator.action.action_spec import (
    ActionSpec,
    build_action_spec,
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    ABS_LEFT_SLICE,
    ABS_RIGHT_SLICE,
    action_valid,
    blank_unobserved_arm,
    GripSignal,
    REL_SLICE,
    relative_block,
    RelativeAnchor,
    shared_spec_blocks,
    SHARED_ACTION_DIM,
)
from cosmos_framework.data.generator.action.datasets.aligned_gripper import (
    Direction,
    episode_intent,
    EpisodeIntentCache,
    intent_at,
)
from cosmos_framework.data.generator.action.datasets.base_dataset import (
    ActionBaseDataset,
)
from cosmos_framework.data.generator.action.datasets.robotwin_lerobot_dataset import (
    ROBOTWIN_TASKS,
)
from cosmos_framework.data.generator.action.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.robotwin_fk import (
    fk_link6,
    robot_pose_matrix,
)
from cosmos_framework.data.generator.action.tool_frames import (
    ARX_ALOHA_AGILEX,
    ROT_ARX_LINK6,
    to_grip_centre_quat,
    to_house_quat,
)
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

logger: logging.Logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------------------------

MEMBER_NAME: str = "robotwin_humangen"
DOMAIN_NAME: str = "robotwin_humangen_aligned"
ALIGNED_STATS_NAME: str = "robotwin_humangen_aligned_stats.json"


def robotwin_humangen_stats_path() -> Path:
    """``$LAXE_ACTION_STATS_DIR/robotwin_humangen_aligned_stats.json``."""
    return normalizer_stats_dir() / ALIGNED_STATS_NAME


# ---------------------------------------------------------------------------------------------
# Raw row and aligned width
# ---------------------------------------------------------------------------------------------

_STATE_FEATURE = "observation.state"
_ACTION_FEATURE = "action"

# `[left_x, left_y, left_z, left_q1..q4, left_gripper, right_...]`, LEFT FIRST.
RAW_DIM: int = 16
RAW_ARM_DIM: int = RAW_DIM // 2
LEFT_RAW: slice = slice(0, RAW_ARM_DIM)
RIGHT_RAW: slice = slice(RAW_ARM_DIM, RAW_DIM)
_RAW_POS: slice = slice(0, 3)
_RAW_QUAT: slice = slice(3, 7)
_RAW_GRIP: int = 7

# Raw quaternion columns are stored in wxyz order.
_RAW_QUAT_ORDER = "wxyz"

# 48 shared channels + 2 commanded gripper openness channels.
NATIVE_GRIP_LEFT: int = SHARED_ACTION_DIM
NATIVE_GRIP_RIGHT: int = SHARED_ACTION_DIM + 1
ROBOTWIN_HUMANGEN_ACTION_DIM: int = SHARED_ACTION_DIM + 2

GRIP_INTENT_RULE: Direction = Direction(eps=1e-3)
GRIP_INIT_CLOSURE: float = 0.5
GRIP_CHANNELS: tuple[int, int] = (ABS_LEFT_SLICE.stop - 1, ABS_RIGHT_SLICE.stop - 1)

# ---------------------------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------------------------

CAM_HIGH: str = "observation.images.cam_high"
CAM_LEFT_WRIST: str = "observation.images.cam_left_wrist"
CAM_RIGHT_WRIST: str = "observation.images.cam_right_wrist"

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

# A lone wrist camera rides its own arm and hides the opposite arm.
_WRIST_HIDES_ARM: dict[str, str] = {
    CAM_LEFT_WRIST: "right",
    CAM_RIGHT_WRIST: "left",
}

# Each arm's span in the native tail (its commanded openness channel).
_NATIVE_ARM: dict[str, tuple[slice, ...]] = {
    "left": (slice(NATIVE_GRIP_LEFT, NATIVE_GRIP_LEFT + 1),),
    "right": (slice(NATIVE_GRIP_RIGHT, NATIVE_GRIP_RIGHT + 1),),
}

DEFAULT_VIEW_HW: tuple[int, int] = (288, 384)
_SOURCE_FPS_KEY = "fps"
AUX_ASPECT: float = 4 / 3


def robotwin_humangen_aligned_components() -> list[Any]:
    """The 48 shared channels plus the two commanded gripper openness channels."""
    return [
        *shared_spec_blocks(),
        GripSignal("native_grip_cmd", prefix="left"),
        GripSignal("native_grip_cmd", prefix="right"),
    ]


def robotwin_humangen_aligned_dim() -> int:
    """50, derived from the action spec components."""
    return sum(
        len(component.names())
        for component in robotwin_humangen_aligned_components()
    )


def robotwin_humangen_episode_grip_intent(
    action16: np.ndarray, state0: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``([L, 2] int8 intent, [2] init)`` for one episode, left then right (direction latch)."""
    act = np.asarray(action16, dtype=np.float64)
    st0 = np.asarray(state0, dtype=np.float64).reshape(-1)
    cols = (LEFT_RAW.start + _RAW_GRIP, RIGHT_RAW.start + _RAW_GRIP)
    x0 = [float(grip_closure(st0[c])) for c in cols]
    init = np.asarray([x >= GRIP_INIT_CLOSURE for x in x0], dtype=bool)
    out = np.stack(
        [
            episode_intent(
                grip_closure(act[:, c]), GRIP_INTENT_RULE, init=bool(i), x_prev=x
            )
            for c, i, x in zip(cols, init, x0)
        ],
        axis=1,
    )
    return out, init


def layout_sentence_for(kept_keys: Sequence[str]) -> str:
    """The decoder's description of the composite it is shown."""
    if len(kept_keys) == 1:
        return f"A single view from {VIEW_PHRASE[kept_keys[0]]}."
    top, rest = kept_keys[0], list(kept_keys[1:])
    if len(rest) == 1:
        return f"The top row is {VIEW_PHRASE[top]}. The bottom row is {VIEW_PHRASE[rest[0]]}."
    joined = " The bottom row contains two horizontally concatenated views: on the left, {a}; on the right, {b}."
    return f"The top row is {VIEW_PHRASE[top]}." + joined.format(
        a=VIEW_PHRASE[rest[0]], b=VIEW_PHRASE[rest[1]]
    )


# ---------------------------------------------------------------------------------------------
# Pure conversions
# ---------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def footprint_from_world() -> np.ndarray:
    """``robot_pose^-1`` as a 4x4 homogeneous world -> footprint transform."""
    return np.linalg.inv(robot_pose_matrix())


def world_to_footprint(
    pos_world: Any, quat_world_wxyz: Any
) -> tuple[np.ndarray, np.ndarray]:
    """``[N, 3]`` + ``[N, 4]`` world poses -> footprint frame, quaternion kept in wxyz order."""
    pos = np.asarray(pos_world, dtype=np.float64)
    quat = np.asarray(quat_world_wxyz, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"pos_world must be [N,3]; got {pos.shape}")
    if quat.ndim != 2 or quat.shape[1] != 4 or quat.shape[0] != pos.shape[0]:
        raise ValueError(
            f"quat_world_wxyz must be [{pos.shape[0]},4]; got {quat.shape}"
        )

    inverse = footprint_from_world()
    rotation = Rotation.from_matrix(inverse[:3, :3])
    pos_fp = pos @ inverse[:3, :3].T + inverse[:3, 3]
    quat_fp_xyzw = (rotation * Rotation.from_quat(quat[:, [1, 2, 3, 0]])).as_quat()
    return pos_fp, quat_fp_xyzw[:, [3, 0, 1, 2]]


def grip_pose_footprint(
    pos_world: Any, quat_world_wxyz: Any
) -> tuple[np.ndarray, np.ndarray]:
    """World ``link6`` pose -> footprint grip-centre position and house tool-frame quaternion (wxyz)."""
    pos_fp, quat_fp = world_to_footprint(pos_world, quat_world_wxyz)
    return (
        to_grip_centre_quat(pos_fp, quat_fp, ARX_ALOHA_AGILEX, "wxyz"),
        to_house_quat(quat_fp, ROT_ARX_LINK6, "wxyz"),
    )


def grip_closure(openness: Any) -> np.ndarray:
    """Openness (1 = open) -> shared closure (0 = open, 1 = closed), clipped to [0, 1]."""
    return np.clip(1.0 - np.asarray(openness, dtype=np.float64), 0.0, 1.0)


def abs_arm_block(pos_fp: Any, quat_fp_wxyz: Any, openness: Any) -> np.ndarray:
    """One arm's ``[N, 10]`` absolute block in the footprint frame: ``pos(3) + rot6d(6) + grip(1)``."""
    pos = np.asarray(pos_fp, dtype=np.float64)
    quat = np.asarray(quat_fp_wxyz, dtype=np.float64)
    closure = grip_closure(openness).reshape(-1, 1)
    if pos.shape[0] != closure.shape[0] or quat.shape[0] != closure.shape[0]:
        raise ValueError(
            f"pos {pos.shape}, quat {quat.shape} and gripper {closure.shape} disagree on rows"
        )
    matrix = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    rot6d = np.concatenate([matrix[:, :, 0], matrix[:, :, 1]], axis=-1)
    return np.concatenate([pos, rot6d, closure], axis=-1).astype(np.float32)


def frame0_home_residual(state16: Any) -> dict[str, tuple[float, float]]:
    """``{side: (position mm, rotation deg)}`` between a frame-0 row and the zero-joint FK home."""
    row = np.asarray(state16, dtype=np.float64).reshape(-1)
    if row.shape != (RAW_DIM,):
        raise ValueError(f"state16 must have shape ({RAW_DIM},); got {row.shape}")
    out: dict[str, tuple[float, float]] = {}
    for side, raw in (("l", LEFT_RAW), ("r", RIGHT_RAW)):
        arm = row[raw][None, :]
        pos_fp, quat_fp = world_to_footprint(arm[:, _RAW_POS], arm[:, _RAW_QUAT])
        home = fk_link6(side, np.zeros((1, 6)))[0]
        relative_rotation = (
            Rotation.from_quat(quat_fp[:, [1, 2, 3, 0]]).as_matrix()[0] @ home[:3, :3].T
        )
        out[side] = (
            float(np.linalg.norm(pos_fp[0] - home[:3, 3]) * 1000.0),
            float(
                np.degrees(
                    np.linalg.norm(Rotation.from_matrix(relative_rotation).as_rotvec())
                )
            ),
        )
    return out


def build_robotwin_humangen_action(
    rows16: Any,
    episode_first_state16: Any,
    grip_intent: Any | None = None,
    last_gripper_cmd: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(action [n_rows, 50], action_valid [n_rows, 50])`` from raw rows plus the episode anchor.

    Args:
        rows16: ``[n_rows, 16]`` Case-B rows (row 0 = measured state at window start, rows 1.. =
            commands already indexed via the ``-1`` rule).
        episode_first_state16: ``[16]`` the episode's first ``observation.state`` row.
        grip_intent: ``[n_rows, 2]`` (left, right) binary closing intent computed from the full
            episode via the direction latch. ``None`` falls back to ``closure >= 0.5``.
        last_gripper_cmd: ``[2]`` serving override written to row 0 of channels 9 and 19.
    """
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
        pos, quat = grip_pose_footprint(arm[:, _RAW_POS], arm[:, _RAW_QUAT])
        anchor_arm = anchor_raw[raw][None, :]
        anchor_pos, anchor_quat = grip_pose_footprint(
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
        quat_order=_RAW_QUAT_ORDER,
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

    out = np.zeros((n_rows, ROBOTWIN_HUMANGEN_ACTION_DIM), dtype=np.float32)
    out[:, ABS_LEFT_SLICE] = abs_arm_block(
        sides["left"]["pos"], sides["left"]["quat"], sides["left"]["grip"]
    )
    out[:, ABS_RIGHT_SLICE] = abs_arm_block(
        sides["right"]["pos"], sides["right"]["quat"], sides["right"]["grip"]
    )
    if grip_intent is None:
        intent = (out[:, list(GRIP_CHANNELS)] >= GRIP_INIT_CLOSURE).astype(np.float32)
    else:
        intent = np.asarray(grip_intent, dtype=np.float32).reshape(n_rows, 2)
    out[:, list(GRIP_CHANNELS)] = intent
    if last_gripper_cmd is not None:
        last = np.asarray(last_gripper_cmd, dtype=np.float64).reshape(2)
        out[0, list(GRIP_CHANNELS)] = (last >= 0.5).astype(np.float32)
    out[:, REL_SLICE] = rel.values
    out[:, NATIVE_GRIP_LEFT] = sides["left"]["grip"]
    out[:, NATIVE_GRIP_RIGHT] = sides["right"]["grip"]

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=True,
        abs_right=True,
        native_valid=np.ones(
            (n_rows, ROBOTWIN_HUMANGEN_ACTION_DIM - SHARED_ACTION_DIM),
            dtype=np.float32,
        ),
    )
    return out, valid


# ---------------------------------------------------------------------------------------------
# Task directory discovery and hold-out filtering
# ---------------------------------------------------------------------------------------------


def canonical_robotwin_task(dir_name: str) -> str:
    """Resolve a ``robotwin_data/`` directory name (``<task>-*`` or ``<task>``) to a task in ``ROBOTWIN_TASKS``."""
    name = str(dir_name).rstrip("/").rsplit("/", 1)[-1]
    found = [
        task
        for task in ROBOTWIN_TASKS
        if name == task or name.startswith(task + "-")
    ]
    if len(found) != 1:
        raise ValueError(
            f"Unknown or ambiguous RoboTwin task directory: {name!r}"
        )
    return found[0]


def validate_exclude_tasks(exclude_tasks: Sequence[str] | None) -> tuple[str, ...]:
    """Validate task names against ``ROBOTWIN_TASKS`` and return a sorted deduplicated tuple."""
    if not exclude_tasks:
        return ()
    excluded = tuple(sorted({str(t) for t in exclude_tasks}))
    unknown = [t for t in excluded if t not in ROBOTWIN_TASKS]
    if unknown:
        raise ValueError(
            f"exclude_tasks contains unknown RoboTwin task(s): {unknown}"
        )
    return excluded


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def discover_task_dirs(
    root: Path,
    parts: list[str] | None = None,
    exclude_tasks: Sequence[str] | None = None,
) -> list[Path]:
    """Discover task directories under ``root`` (or ``root`` itself if it is a single task dir)."""
    excluded = set(validate_exclude_tasks(exclude_tasks))
    if (root / "meta" / "info.json").is_file():
        if parts:
            raise ValueError(
                f"{root} is a single task directory; `parts` cannot select within it"
            )
        found = [root]
    else:
        found = sorted(
            child
            for child in root.iterdir()
            if child.is_dir() and (child / "meta" / "info.json").is_file()
        )
        if parts:
            wanted = set(parts)
            found = [path for path in found if path.name in wanted]
            missing = wanted - {path.name for path in found}
            if missing:
                raise FileNotFoundError(
                    f"requested task dir(s) not under {root}: {sorted(missing)}"
                )
        if not found:
            raise FileNotFoundError(
                f"{root} is neither a LeRobot task directory (no meta/info.json) nor a collection "
                "directory containing one"
            )

    if excluded:
        kept = [
            path
            for path in found
            if canonical_robotwin_task(path.name) not in excluded
        ]
        n_dropped = len(found) - len(kept)
        logger.info(
            "RoboTwin-HG exclude_tasks (%d tasks): dropped %d task dir(s), kept %d of %d.",
            len(excluded),
            n_dropped,
            len(kept),
            len(found),
        )
        if not kept:
            raise ValueError(
                f"{root}: exclude_tasks={sorted(excluded)} excluded every task directory."
            )
        return kept
    return found


class RoboTwinHumanGenAlignedDataset(ActionBaseDataset):
    """HumanGen ``robotwin_data`` windows: 50-D aligned action plus 1-3 camera views.

    Does not call ``ActionBaseDataset.__init__`` because this corpus uses LeRobot v2.1 metadata
    spread across per-task directories rather than a single v3.0 root; ``_init_base_fields``
    populates every base attribute instead.
    """

    _emit_action_valid: bool = True

    def __init__(
        self,
        root: str,
        *,
        fps: float | Sequence[float] = 25.0,
        chunk_length: int = 16,
        mode: str = "wam",
        tolerance_s: float = 1e-3,
        action_normalization: str | None = "block_affine",
        sample_stride: int = 1,
        min_episode_length: int = 0,
        parts: list[str] | None = None,
        exclude_tasks: Sequence[str] | None = None,
        video_keys: tuple[str, ...] = ALL_VIDEO_KEYS,
        view_hw: tuple[int, int] = DEFAULT_VIEW_HW,
        view_policy: str = "single_or_all",
        p_single_view: float = 0.5,
        mask_unobserved_arm: bool = True,
        match_encoder_views: bool = True,
        latent_action: dict | None = None,
        action_stats_path: str | None = None,
        label_fps: float | Sequence[float] | None = None,
    ) -> None:
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            VIEW_POLICIES,
        )

        Dataset.__init__(self)
        self._label_fps_variants: tuple[float, ...] | None = (
            None
            if label_fps is None
            else (
                (float(label_fps),)
                if isinstance(label_fps, (int, float))
                else tuple(float(x) for x in label_fps)
            )
        )
        unknown = [key for key in video_keys if key not in ALL_VIDEO_KEYS]
        if unknown or not video_keys:
            raise ValueError(
                f"video_keys must be a non-empty subset of {ALL_VIDEO_KEYS}; got {video_keys!r}"
            )
        if view_policy not in VIEW_POLICIES:
            raise ValueError(
                f"view_policy must be one of {VIEW_POLICIES}, got {view_policy!r}"
            )
        self._video_keys = tuple(video_keys)
        if view_policy == "single_core_or_all" and self._video_keys[0] != CORE_KEY:
            raise ValueError(
                f"view_policy='single_core_or_all' pins camera index 0, but video_keys[0] is "
                f"{self._video_keys[0]!r}, not CORE_KEY {CORE_KEY!r}."
            )
        self._view_policy = view_policy
        self._p_single_view = float(p_single_view)
        self._mask_unobserved_arm = bool(mask_unobserved_arm)
        self._match_encoder_views = bool(match_encoder_views)
        if latent_action is not None:
            plain_la = {str(k): latent_action[k] for k in latent_action.keys()}
            self._latent_action: dict[str, Any] | None = (
                None if plain_la.get("enabled") is False else plain_la
            )
        else:
            self._latent_action = None
        self._view_hw = (int(view_hw[0]), int(view_hw[1]))
        self._exclude_tasks: tuple[str, ...] = validate_exclude_tasks(exclude_tasks)
        self._init_base_fields(
            root=root,
            fps=fps,
            chunk_length=chunk_length,
            mode=mode,
            tolerance_s=tolerance_s,
            action_normalization=action_normalization,
            sample_stride=sample_stride,
        )
        self._stats_file = (
            Path(action_stats_path)
            if action_stats_path
            else robotwin_humangen_stats_path()
        )
        if action_normalization is not None and not self._stats_file.is_file():
            raise FileNotFoundError(
                f"{self._stats_file} not found. Fit it with "
                "`python -m cosmos_framework.data.generator.action.stats_fit`, or "
                "pass action_normalization=None to read raw channels."
            )
        self._build_index(parts, min_episode_length)
        self._resolve_frame_stride()
        self._check_latent_action_cfg()
        self._patch_decoder_cache()

    # ---- construction ------------------------------------------------------

    def _patch_decoder_cache(self) -> None:
        """Bound lerobot's per-worker video-decoder cache when lerobot is installed."""
        try:
            from cosmos_framework.data.generator.action.datasets.cosmos3_action_lerobot import (  # noqa: PLC0415
                _patch_decoder_cache,
            )

            _patch_decoder_cache()
        except ImportError:
            return

    def _check_latent_action_cfg(self) -> None:
        if self._latent_action is None:
            return
        n_aux = int(self._latent_action.get("num_aux_views", 0) or 0)
        if bool(n_aux) != (len(self._video_keys) > 1):
            raise ValueError(
                f"latent_action.num_aux_views={n_aux} declares "
                f"{'auxiliary cameras' if n_aux else 'core only'} but this instance was built with "
                f"video_keys={self._video_keys!r}."
            )
        if (
            n_aux
            and self._match_encoder_views
            and not self._latent_action.get("per_view_drop")
        ):
            raise ValueError(
                "match_encoder_views=True needs latent_action.per_view_drop=True so per-camera "
                "view draws match the encoder prompt slots."
            )
        hw = self._latent_action.get("frame_hw")
        if hw is not None and (int(hw[0]), int(hw[1])) != self._view_hw:
            raise ValueError(
                f"latent_action.frame_hw={tuple(hw)} but this dataset renders views at "
                f"{self._view_hw}."
            )
        cfg_frames = self._latent_action.get("num_frames")
        if cfg_frames is not None and int(cfg_frames) != self._chunk_length + 1:
            raise ValueError(
                f"latent_action.num_frames={int(cfg_frames)} but chunk_length="
                f"{self._chunk_length} yields {self._chunk_length + 1} observation frames."
            )

    def _init_base_fields(
        self,
        *,
        root: str,
        fps: float | Sequence[float],
        chunk_length: int,
        mode: str,
        tolerance_s: float,
        action_normalization: str | None,
        sample_stride: int,
    ) -> None:
        """Populate every base attribute ``ActionBaseDataset`` expects."""
        self._fps_variants: tuple[float, ...] = (
            (float(fps),)
            if isinstance(fps, (int, float))
            else tuple(float(x) for x in fps)
        )
        if not self._fps_variants:
            raise ValueError(
                "fps must be a positive rate or a non-empty sequence of them"
            )
        self._fps = float(self._fps_variants[0])
        self._dt = 1.0 / self._fps
        self._chunk_length = int(chunk_length)
        self._sample_stride = int(sample_stride)
        if self._sample_stride < 1:
            raise ValueError(f"sample_stride must be >= 1, got {self._sample_stride}")
        if self._chunk_length < 1:
            raise ValueError(f"chunk_length must be >= 1, got {self._chunk_length}")
        self._mode = mode
        self._pose_convention = "backward_framewise"
        self._tolerance_s = float(tolerance_s)
        self._viewpoint = (
            "third_person_view" if self._video_keys == (CAM_HIGH,) else "concat_view"
        )
        self._domain_name = DOMAIN_NAME
        self._domain_id = get_domain_id(DOMAIN_NAME)
        self._action_normalization = action_normalization
        self._norm_stats: dict[str, torch.Tensor] | None = None
        self._root = Path(root)
        self._info: dict[str, Any] = {}
        self._episodes: dict[int, dict[str, Any]] = {}
        self._tasks: dict[int, str] = {}
        self._rows_cache: list[dict[str, Any]] | None = None

    def _resolve_frame_stride(self) -> None:
        """Validate each requested fps divides the source fps and build per-variant window counts."""
        source_fps = float(self._info.get(_SOURCE_FPS_KEY, 0.0))
        if not source_fps:
            raise ValueError(
                f"{self._root}: meta/info.json declares no fps, so no frame stride can be derived"
            )
        strides: list[int] = []
        for want in self._fps_variants:
            ratio = source_fps / float(want)
            stride = int(round(ratio))
            if stride < 1 or abs(ratio - stride) > 1e-6:
                raise ValueError(
                    f"fps={want} but meta/info.json records {source_fps}, and "
                    f"{source_fps}/{want} = {ratio:.6f} is not a positive integer."
                )
            strides.append(stride)
        if len(set(strides)) != len(strides):
            raise ValueError(
                f"fps={tuple(self._fps_variants)} gives duplicate strides {strides}."
            )
        self._frame_strides = tuple(strides)
        self._frame_stride = strides[0]
        self._source_fps = source_fps
        labels = getattr(self, "_label_fps_variants", None)
        if labels is not None and len(labels) != len(strides):
            raise ValueError(
                f"label_fps={labels} has {len(labels)} entries for fps={self._fps_variants}; "
                "give one label per fps variant, in the same order."
            )
        self._label_by_stride: dict[int, float] | None = (
            None if labels is None else dict(zip(strides, labels))
        )
        self._valid_cum_by_variant = [
            np.cumsum(np.maximum(0, self._ep_counts - self._chunk_length * st)).astype(
                np.int64
            )
            for st in self._frame_strides
        ]
        self._variant_totals = [
            int(c[-1]) if c.size else 0 for c in self._valid_cum_by_variant
        ]
        self._variant_offsets = np.cumsum([0, *self._variant_totals]).astype(np.int64)
        self._valid_cum = self._valid_cum_by_variant[0]
        logger.info(
            "RoboTwin-HG aligned: root=%s dirs=%d episodes=%d frames=%d fps=%s strides=%s "
            "chunk=%d windows=%d keys=%s",
            self._root,
            len(self._parts),
            len(self._ep_counts),
            len(self._row_state),
            self._fps_variants,
            self._frame_strides,
            self._chunk_length,
            int(self._variant_offsets[-1]),
            ",".join(key.rsplit(".", 1)[-1] for key in self._video_keys),
        )

    def _conditioning_fps(self, stride: int) -> float:
        """Per-sample frame rate (``label_fps`` for this stride when set, else ``source_fps / stride``)."""
        labels = getattr(self, "_label_by_stride", None)
        if labels is not None:
            return labels[int(stride)]
        return float(int(round(self._source_fps / int(stride))))

    def _conditioning_fps_tensor(self, stride: int) -> torch.Tensor:
        """``conditioning_fps`` for one sample: float32 under ``label_fps``, else ``torch.long``."""
        if getattr(self, "_label_by_stride", None) is not None:
            return torch.tensor(self._conditioning_fps(stride), dtype=torch.float32)
        return torch.tensor(int(self._conditioning_fps(stride)), dtype=torch.long)

    def _compute_idle_frames(self, action: torch.Tensor) -> int:
        """Compute idle frames at this sample's label rate when ``label_fps`` is set."""
        rate = getattr(self, "_sample_fps", None)
        if rate is None or getattr(self, "_label_by_stride", None) is None:
            return super()._compute_idle_frames(action)
        variant0 = self._fps
        self._fps = float(rate)
        try:
            return super()._compute_idle_frames(action)
        finally:
            self._fps = variant0

    def _build_index(self, parts: list[str] | None, min_episode_length: int) -> None:
        """Read every present episode parquet across selected task dirs into contiguous arrays."""
        import pyarrow.parquet as pq  # noqa: PLC0415

        self._parts = discover_task_dirs(
            self._root, parts, exclude_tasks=self._exclude_tasks
        )
        state_parts: list[np.ndarray] = []
        action_parts: list[np.ndarray] = []
        ts_parts: list[np.ndarray] = []
        task_parts: list[np.ndarray] = []
        ep_part: list[int] = []
        ep_local: list[int] = []
        ep_count: list[int] = []
        self._part_info: list[dict[str, Any]] = []
        phantom = 0
        for part_idx, part in enumerate(self._parts):
            info = json.loads((part / "meta" / "info.json").read_text())
            self._part_info.append(info)
            if not self._info:
                self._info = info
            remap: dict[int, int] = {}
            for row in read_jsonl(part / "meta" / "tasks.jsonl"):
                remap[int(row["task_index"])] = len(self._tasks)
                self._tasks[len(self._tasks)] = str(row["task"])
            chunks_size = int(info.get("chunks_size", 1000))
            for episode in read_jsonl(part / "meta" / "episodes.jsonl"):
                local_index = int(episode["episode_index"])
                path = part / str(info["data_path"]).format(
                    episode_chunk=local_index // chunks_size,
                    episode_index=local_index,
                )
                if not path.is_file():
                    phantom += 1
                    continue
                table = pq.read_table(
                    path,
                    columns=[
                        _STATE_FEATURE,
                        _ACTION_FEATURE,
                        "timestamp",
                        "task_index",
                    ],
                )
                if table.num_rows < min_episode_length:
                    continue
                state = np.asarray(table[_STATE_FEATURE].to_pylist(), dtype=np.float32)
                action = np.asarray(
                    table[_ACTION_FEATURE].to_pylist(), dtype=np.float32
                )
                if state.shape[1] != RAW_DIM or action.shape[1] != RAW_DIM:
                    raise ValueError(
                        f"{path}: expected state and action [N,{RAW_DIM}]; got "
                        f"{state.shape} and {action.shape}"
                    )
                state_parts.append(state)
                action_parts.append(action)
                ts_parts.append(
                    np.asarray(table["timestamp"].to_numpy(), dtype=np.float64)
                )
                task_parts.append(
                    np.asarray(
                        [remap[int(v)] for v in table["task_index"].to_pylist()],
                        dtype=np.int64,
                    )
                )
                slot = len(ep_part)
                ep_part.append(part_idx)
                ep_local.append(local_index)
                ep_count.append(int(table.num_rows))
                self._episodes[slot] = {
                    "task_dir": part.name,
                    "episode_index": local_index,
                    "length": int(table.num_rows),
                }
        if not state_parts:
            raise FileNotFoundError(f"no episode parquet found under {self._root}")

        self._row_state = np.concatenate(state_parts, axis=0)
        self._row_action = np.concatenate(action_parts, axis=0)
        self._row_timestamp = np.concatenate(ts_parts)
        self._row_task = np.concatenate(task_parts)
        counts = np.asarray(ep_count, dtype=np.int64)
        self._ep_part = np.asarray(ep_part, dtype=np.int64)
        self._ep_index = np.asarray(ep_local, dtype=np.int64)
        self._ep_counts = counts
        self._ep_starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        self._row_episode = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
        self._phantom_rows = phantom

    # ---- spec / dims -------------------------------------------------------

    @property
    def action_dim(self) -> int:
        return robotwin_humangen_aligned_dim()

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*robotwin_humangen_aligned_components())

    @classmethod
    def _stats_path(cls) -> Path:
        return robotwin_humangen_stats_path()

    def load_action_stats(self) -> dict[str, torch.Tensor]:  # type: ignore[override]
        """Per-instance stats load so ``action_stats_path`` is honoured."""
        from cosmos_framework.data.generator.action.action_normalization import (  # noqa: PLC0415
            load_action_stats,
        )

        return {
            key: torch.from_numpy(value).float()
            for key, value in load_action_stats(str(self._stats_file)).items()
        }

    # ---- sampling ----------------------------------------------------------

    def __len__(self) -> int:
        total = int(self._variant_offsets[-1])
        return max(0, (total + self._sample_stride - 1) // self._sample_stride)

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """Per-episode ``(start, length)`` strided-index blocks across all fps variants."""
        stride = self._sample_stride
        blocks: list[tuple[int, int]] = []
        for v, cum in enumerate(self._valid_cum_by_variant):
            base = int(self._variant_offsets[v])
            previous = 0
            for cumulative in np.asarray(cum).tolist():
                cumulative = int(cumulative)
                if cumulative > previous:
                    idx_start = (base + previous + stride - 1) // stride
                    idx_end = (base + cumulative + stride - 1) // stride
                    if idx_end > idx_start:
                        blocks.append((idx_start, idx_end - idx_start))
                previous = cumulative
        return blocks

    def _window(self, idx: int) -> tuple[int, int, int]:
        """Flat sample index -> ``(episode slot, first absolute row, frame stride)``."""
        flat = int(idx) * self._sample_stride
        total = int(self._variant_offsets[-1])
        if not 0 <= flat < total:
            raise IndexError(f"sample index {idx} out of range for {len(self)} samples")
        v = int(np.searchsorted(self._variant_offsets, flat, side="right")) - 1
        within = flat - int(self._variant_offsets[v])
        cum = self._valid_cum_by_variant[v]
        slot = int(np.searchsorted(cum, within, side="right"))
        previous = int(cum[slot - 1]) if slot > 0 else 0
        row0 = int(self._ep_starts[slot]) + (within - previous)
        return slot, row0, int(self._frame_strides[v])

    # ---- per-sample view draw ----------------------------------------------

    def _draw_views(self, slot: int, row0: int) -> tuple[str, ...]:
        """Which of ``self._video_keys`` this sample shows, in slot order."""
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            choose_view_subset,
        )

        keep = choose_view_subset(
            self._view_policy,
            len(self._video_keys),
            episode_idx=int(slot),
            start=int(row0) - int(self._ep_starts[slot]),
            epoch=int(getattr(self, "_dp_epoch_hint", 0)),
            p_single=self._p_single_view,
        )
        return tuple(key for key, on in zip(self._video_keys, keep) if on)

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

    def _mask_unobserved(
        self, valid: torch.Tensor, kept_keys: Sequence[str] | None = None
    ) -> torch.Tensor:
        """Zero ``action_valid`` channels of the arm a lone wrist camera cannot see."""
        blanked = self._unobserved_arm(kept_keys)
        if blanked is None:
            return valid
        return torch.from_numpy(
            blank_unobserved_arm(valid.numpy(), blanked, native=_NATIVE_ARM[blanked][0])
        ).float()

    def action_window(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``([chunk_length + 1, 50], [chunk_length + 1, 50])`` without decoding video."""
        slot, row0, stride = self._window(idx)
        drawn = self._draw_views(slot, row0)
        action, valid = self._build_action(slot, row0, stride)
        return action, self._mask_unobserved(valid, drawn)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            truncate_to_clip,
        )

        mode = self._choose_mode()
        slot, row0, stride = self._window(idx)
        kept_keys = self._draw_views(slot, row0)
        self._last_kept_keys: tuple[str, ...] = kept_keys
        action, valid = self._build_action(slot, row0, stride)
        decode_keys = self._video_keys if self._latent_action is not None else kept_keys
        views = self._decode_views(slot, row0, stride, decode_keys)
        _t_clip, views, action = truncate_to_clip(
            self._latent_action,
            views,
            action,
            slot,
            int(row0) - int(self._ep_starts[slot]),
            int(getattr(self, "_dp_epoch_hint", 0)),
        )
        valid = valid[: action.shape[0]]
        video = self._composite(views, kept_keys)
        task = self._tasks[int(self._row_task[row0])]
        ai_caption = random.choice(
            [part.strip() for part in task.split(" | ") if part.strip()] or [task]
        )
        self._sample_fps = self._conditioning_fps(stride)
        result = self._build_result(
            mode=mode,
            video=video,
            action=action,
            ai_caption=ai_caption,
            action_valid=self._mask_unobserved(valid),
            additional_view_description=layout_sentence_for(kept_keys),
            conditioning_fps=self._conditioning_fps_tensor(stride),
            **self._encoder_extras(views, kept_keys, slot, row0),
        )
        result["viewpoint"] = (
            "concat_view" if len(kept_keys) > 1 else _SINGLE_VIEWPOINT[kept_keys[0]]
        )
        return result

    # ---- action ------------------------------------------------------------

    def case_b_rows(self, row0: int, stride: int) -> np.ndarray:
        """``[chunk_length + 1, 16]``: row 0 is the measured state, rows 1.. are commands."""
        n = self._chunk_length
        rows = np.empty((n + 1, RAW_DIM), dtype=np.float32)
        rows[0] = self._row_state[row0]
        rows[1:] = self._row_action[row0 + stride - 1 : row0 + n * stride : stride]
        return rows

    def _episode_grip_intent(self, slot: int) -> tuple[np.ndarray, np.ndarray]:
        """The episode's ``([L, 2] intent, [2] init)`` at the source frame rate, cached per worker."""

        def build() -> tuple[np.ndarray, np.ndarray]:
            start = int(self._ep_starts[slot])
            stop = (
                int(self._ep_starts[slot + 1])
                if slot + 1 < len(self._ep_starts)
                else int(self._row_action.shape[0])
            )
            return robotwin_humangen_episode_grip_intent(
                self._row_action[start:stop], self._row_state[start]
            )

        cache = getattr(self, "_grip_cache", None)
        if cache is None:
            cache = self._grip_cache = EpisodeIntentCache()
        return cache.get(int(slot), build)

    def window_grip_intent(self, slot: int, row0: int, stride: int) -> np.ndarray:
        """``[chunk_length + 1, 2]``: row 0 at ``row0 - 1``, row k at ``row0 + k*stride - 1``."""
        c, init = self._episode_grip_intent(slot)
        f0 = int(row0) - int(self._ep_starts[slot])
        frames = [f0 - 1] + [
            f0 + k * stride - 1 for k in range(1, self._chunk_length + 1)
        ]
        return np.stack(
            [intent_at(c[:, a], frames, init=bool(init[a])) for a in (0, 1)], axis=1
        )

    def _build_action(
        self, slot: int, row0: int, stride: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The ``[chunk_length + 1, 50]`` action and its matching ``action_valid``."""
        anchor = self._row_state[int(self._ep_starts[slot])]
        action, valid = build_robotwin_humangen_action(
            self.case_b_rows(row0, stride),
            anchor,
            grip_intent=self.window_grip_intent(slot, row0, stride),
        )
        return torch.from_numpy(action), torch.from_numpy(valid)

    # ---- video -------------------------------------------------------------

    def _video_path(self, slot: int, video_key: str) -> Path:  # type: ignore[override]
        part_idx = int(self._ep_part[slot])
        info = self._part_info[part_idx]
        local_index = int(self._ep_index[slot])
        chunks_size = int(info.get("chunks_size", 1000))
        rel = str(info["video_path"]).format(
            video_key=video_key,
            episode_chunk=local_index // chunks_size,
            chunk_index=local_index // chunks_size,
            episode_index=local_index,
            file_index=local_index // chunks_size,
        )
        return self._parts[part_idx] / rel

    def _decode_views(
        self, slot: int, row0: int, stride: int, decode_keys: Sequence[str]
    ) -> dict[str, torch.Tensor]:
        """``{video key: [T+1, 3, H, W]}`` at the window's timestamps, resized to ``view_hw``."""
        from lerobot.datasets.video_utils import decode_video_frames  # noqa: PLC0415

        rows = self._chunk_length + 1
        stop = row0 + rows * stride
        timestamps = [float(t) for t in self._row_timestamp[row0:stop:stride]]
        return {
            key: self._resize(
                decode_video_frames(
                    self._video_path(slot, key), timestamps, self._tolerance_s
                )
            )
            for key in decode_keys
        }

    def _composite(
        self, views: dict[str, torch.Tensor], kept_keys: Sequence[str]
    ) -> torch.Tensor:
        """``[T+1, 3, H, W]`` -- tile the drawn views with ``composite_views``."""
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            composite_views,
        )

        drawn = [views[key] for key in kept_keys]
        return (
            drawn[0]
            if len(drawn) == 1
            else composite_views(drawn[0], drawn[1:], aux_aspect=AUX_ASPECT)
        )

    def _encoder_extras(
        self,
        views: dict[str, torch.Tensor],
        kept_keys: Sequence[str],
        slot: int,
        row0: int,
    ) -> dict[str, Any]:
        """The latent action encoder keys, or an empty dict when ``latent_action`` is None."""
        if self._latent_action is None:
            return {}
        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            build_encoder_slots,
            choose_present_slots,
        )

        epoch = int(getattr(self, "_dp_epoch_hint", 0))
        start = int(row0) - int(self._ep_starts[slot])
        kept = set(kept_keys)
        keep = [key in kept for key in self._video_keys]
        out: dict[str, Any] = {
            "latent_action_present": torch.tensor(
                choose_present_slots(self._latent_action, slot, start, epoch),
                dtype=torch.bool,
            ),
        }
        aux_keys = tuple(self._video_keys[1:])
        encoder_cfg = self._latent_action
        if int(encoder_cfg.get("num_aux_views", 0) or 0):
            encoder_cfg = {**encoder_cfg, "num_aux_views": 2 * len(aux_keys)}
        out.update(
            build_encoder_slots(
                encoder_cfg,
                views,
                core_key=self._video_keys[0],
                aux_keys=aux_keys,
                camera_labels=[VIEW_PHRASE[k] for k in self._video_keys],
                episode_idx=slot,
                start=start,
                epoch=epoch,
                dataset_name=MEMBER_NAME,
                keep_view_override=keep if self._match_encoder_views else None,
            )
        )
        return out

    def _resize(self, frames: torch.Tensor) -> torch.Tensor:
        height, width = self._view_hw
        if frames.shape[-2:] == (height, width):
            return frames
        return F.interpolate(
            frames, size=(height, width), mode="bilinear", align_corners=False
        )


__all__ = [
    "ALIGNED_STATS_NAME",
    "ALL_VIDEO_KEYS",
    "AUX_ASPECT",
    "AUX_KEYS",
    "CAM_HIGH",
    "CAM_LEFT_WRIST",
    "CAM_RIGHT_WRIST",
    "CORE_KEY",
    "DEFAULT_VIEW_HW",
    "DOMAIN_NAME",
    "GRIP_CHANNELS",
    "GRIP_INIT_CLOSURE",
    "GRIP_INTENT_RULE",
    "LEFT_RAW",
    "MEMBER_NAME",
    "NATIVE_GRIP_LEFT",
    "NATIVE_GRIP_RIGHT",
    "RAW_ARM_DIM",
    "RAW_DIM",
    "RIGHT_RAW",
    "ROBOTWIN_HUMANGEN_ACTION_DIM",
    "RoboTwinHumanGenAlignedDataset",
    "VIEW_PHRASE",
    "abs_arm_block",
    "build_robotwin_humangen_action",
    "canonical_robotwin_task",
    "discover_task_dirs",
    "footprint_from_world",
    "frame0_home_residual",
    "grip_closure",
    "grip_pose_footprint",
    "layout_sentence_for",
    "read_jsonl",
    "robotwin_humangen_aligned_components",
    "robotwin_humangen_aligned_dim",
    "robotwin_humangen_episode_grip_intent",
    "robotwin_humangen_stats_path",
    "validate_exclude_tasks",
    "world_to_footprint",
]
