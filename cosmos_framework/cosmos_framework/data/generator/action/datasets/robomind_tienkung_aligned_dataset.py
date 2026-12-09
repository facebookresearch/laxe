# Copyright (c) Meta Platforms, Inc. and affiliates.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""RoboMIND ``tienkung_gello_1rgb`` in the 64-D aligned action layout."""

from __future__ import annotations

import json
import random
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
    Gripper,
    Joint,
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    ABS_LEFT_SLICE,
    ABS_RIGHT_SLICE,
    ALIGNED_WIDTH,
    NATIVE_SLICE,
    REL_ARM_LEFT_SLICE,
    REL_ARM_RIGHT_SLICE,
    REL_JOINT_DIM,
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
from cosmos_framework.data.generator.action.datasets.oxe_bridge_aligned_dataset import (
    discover_parts,
)
from cosmos_framework.data.generator.action.latent_action_prompt import as_plain_dict
from cosmos_framework.data.generator.action.latent_action_slots import (
    build_encoder_slots,
    choose_present_slots,
    truncate_to_clip,
)
from cosmos_framework.data.generator.action.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.pose_utils import compute_idle_frames
from cosmos_framework.utils import log
from torch.utils.data import Dataset


_STATE_FEATURE = "observation.states.joint_position"
_ACTION_FEATURE = "actions.joint_position"
_IMAGE_FEATURE = "observation.images.camera_top"

_RAW_WIDTH = 16
_JOINTS_PER_ARM = 7
_LEFT_JOINT_COLS = slice(0, _JOINTS_PER_ARM)
_LEFT_GRIP_COL = _JOINTS_PER_ARM
_RIGHT_JOINT_COLS = slice(_JOINTS_PER_ARM + 1, _JOINTS_PER_ARM + 1 + _JOINTS_PER_ARM)
_RIGHT_GRIP_COL = _RAW_WIDTH - 1

_VIEWPOINT = "third_person_view"

_CAMERA_LABEL = (
    "Fixed third-person camera looking down at the TienKung humanoid's workspace"
)

_NORMALIZER_DIR = normalizer_stats_dir()

DEFAULT_VIEW_HW: tuple[int, int] = (288, 384)


MEMBER_NAME: str = "robomind_tienkung"
ALIGNED_DOMAIN_NAME: str = f"{MEMBER_NAME}_aligned"
ALIGNED_STATS_NAME: str = f"{MEMBER_NAME}_aligned_stats.json"

_NATIVE_BLOCK_WIDTHS: tuple[tuple[str, int], ...] = (
    ("left_native_joint", _JOINTS_PER_ARM),
    ("left_native_gripper", 1),
    ("right_native_joint", _JOINTS_PER_ARM),
    ("right_native_gripper", 1),
)

NATIVE_DIM: int = sum(width for _, width in _NATIVE_BLOCK_WIDTHS)
ROBOMIND_TIENKUNG_ACTION_DIM: int = SHARED_ACTION_DIM + NATIVE_DIM

GRIP_INTENT_RULE: Schmitt = Schmitt(on=0.20, off=0.15, fall=SCHMITT_RELEASE_FALL)
GRIP_INIT_CLOSURE: float = 0.175
GRIP_CHANNELS: tuple[int, int] = (ABS_LEFT_SLICE.stop - 1, ABS_RIGHT_SLICE.stop - 1)

_IDLE_SLICE: slice = slice(REL_ARM_LEFT_SLICE.start, ROBOMIND_TIENKUNG_ACTION_DIM)

_IDLE_EPS_T_PER_FPS = 5e-3
_IDLE_EPS_R_DEG_PER_FPS = 1.5
_IDLE_EPS_G = 1e-2
_IDLE_JOINT_THRESHOLD_PER_FPS = 5e-3
_IDLE_MIN_STREAK = 3


def robomind_tienkung_native_components() -> list[Any]:
    """The 16 native channels: the raw vector verbatim, in source column order."""
    return [
        Joint(n=_JOINTS_PER_ARM, label="joint", prefix="left_native"),
        Gripper(prefix="left_native"),
        Joint(n=_JOINTS_PER_ARM, label="joint", prefix="right_native"),
        Gripper(prefix="right_native"),
    ]


def robomind_tienkung_aligned_components() -> list[Any]:
    """The 64 channels: the 48 shared channels, then the raw 16."""
    return [*shared_spec_blocks(), *robomind_tienkung_native_components()]


def robomind_tienkung_idle_components() -> list[Any]:
    """The spec for :data:`_IDLE_SLICE` -- the relative ARM blocks plus the native tail."""
    return [*shared_spec_blocks()[-2:], *robomind_tienkung_native_components()]


def robomind_tienkung_aligned_dim() -> int:
    """64, derived from the components rather than written down."""
    return sum(
        len(component.names()) for component in robomind_tienkung_aligned_components()
    )


def tienkung_grip_closure(openness: Any) -> np.ndarray:
    """Raw gripper column -> the shared CLOSURE convention (0 = open, 1 = closed), clipped."""
    return np.clip(1.0 - np.asarray(openness, dtype=np.float64), 0.0, 1.0)


def tienkung_episode_grip_intent(action16: Any) -> tuple[np.ndarray, np.ndarray]:
    """``([L, 2] int8 intent, [2] init)`` for ONE episode from its COMMAND rows, LEFT then RIGHT."""
    act = np.asarray(action16, dtype=np.float64)
    out, init = [], []
    for col in (_LEFT_GRIP_COL, _RIGHT_GRIP_COL):
        x = tienkung_grip_closure(act[:, col])
        init.append(bool(x.shape[0]) and float(x[0]) >= GRIP_INIT_CLOSURE)
        out.append(episode_intent(x, GRIP_INTENT_RULE, init=init[-1]))
    return np.stack(out, axis=1), np.asarray(init, dtype=bool)


def tienkung_native_block(measured_row: Any, command_rows: Any) -> np.ndarray:
    """``[16]`` measured state + ``[T, 16]`` commands -> the ``[T + 1, 16]`` Case B native block."""
    measured = np.asarray(measured_row, dtype=np.float32).reshape(1, -1)
    command = np.atleast_2d(np.asarray(command_rows, dtype=np.float32))
    if measured.shape[1] != command.shape[1]:
        raise ValueError(
            f"measured_row has width {measured.shape[1]}, command_rows has {command.shape[1]}"
        )
    return np.concatenate([measured, command], axis=0)


def joint_dropout_rows(joints: Any) -> np.ndarray:
    """``[T, 7]`` measured joints of one arm -> ``[T]`` True where all seven read exactly 0.0."""
    return np.all(np.asarray(joints) == 0.0, axis=-1)


def _require(array: Any, shape: tuple[int, ...], name: str) -> None:
    values = np.asarray(array)
    if values.shape != shape:
        raise ValueError(f"{name} must have shape {shape}; got {values.shape}")
    if not np.all(np.isfinite(np.asarray(values, dtype=np.float64))):
        raise ValueError(f"{name} contains non-finite values")


def robomind_tienkung_aligned_action(
    *,
    measured_joint_left: np.ndarray,
    measured_joint_right: np.ndarray,
    native: np.ndarray,
    anchor_joint_left: np.ndarray,
    anchor_joint_right: np.ndarray,
    grip_intent: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble one sample: ``(action [T, 64], action_valid [T, 64])``, both float32."""
    left = np.asarray(measured_joint_left, dtype=np.float64)
    n_rows = int(left.shape[0])
    _require(left, (n_rows, _JOINTS_PER_ARM), "measured_joint_left")
    _require(measured_joint_right, (n_rows, _JOINTS_PER_ARM), "measured_joint_right")
    _require(native, (n_rows, NATIVE_DIM), "native")
    _require(anchor_joint_left, (_JOINTS_PER_ARM,), "anchor_joint_left")
    _require(anchor_joint_right, (_JOINTS_PER_ARM,), "anchor_joint_right")

    rel = relative_block(
        n_rows,
        quat_order="xyzw",
        anchor=RelativeAnchor(
            left_joint=np.asarray(anchor_joint_left, dtype=np.float64).reshape(-1),
            right_joint=np.asarray(anchor_joint_right, dtype=np.float64).reshape(-1),
        ),
        left_joint=left,
        right_joint=np.asarray(measured_joint_right, dtype=np.float64),
    )
    if (
        rel.left_joint_overflow is not None or rel.right_joint_overflow is not None
    ):  # pragma: no cover - guarded by `_require` above
        raise ValueError(
            "the relative arm block overflowed, so this arm reported more than "
            f"{REL_JOINT_DIM} joints. TienKung has seven per arm in all 45 repos; the "
            "surplus would have to be appended natively -- re-measure the joint count before "
            "changing this."
        )

    action = np.zeros((n_rows, ROBOMIND_TIENKUNG_ACTION_DIM), dtype=np.float32)
    action[:, REL_SLICE] = rel.values
    action[:, NATIVE_SLICE] = np.asarray(native, dtype=np.float32)
    if grip_intent is None:
        nat = np.asarray(native, dtype=np.float64)
        mid = 0.5 * (GRIP_INTENT_RULE.on + GRIP_INTENT_RULE.off)
        intent = np.stack(
            [
                tienkung_grip_closure(nat[:, c]) >= mid
                for c in (_LEFT_GRIP_COL, _RIGHT_GRIP_COL)
            ],
            axis=1,
        ).astype(np.float32)
    else:
        intent = np.asarray(grip_intent, dtype=np.float32)
        _require(intent, (n_rows, 2), "grip_intent")
    action[:, list(GRIP_CHANNELS)] = intent

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=False,
        abs_right=False,
        native_valid=np.ones((n_rows, NATIVE_DIM), dtype=np.float32),
    )
    valid[:, list(GRIP_CHANNELS)] = 1.0
    for joints, anchor_joints, rel_slice, native_lo in (
        (left, anchor_joint_left, REL_ARM_LEFT_SLICE, 0),
        (
            measured_joint_right,
            anchor_joint_right,
            REL_ARM_RIGHT_SLICE,
            _JOINTS_PER_ARM + 1,
        ),
    ):
        drop = joint_dropout_rows(joints)
        valid[drop, rel_slice] = 0.0
        if joint_dropout_rows(np.asarray(anchor_joints).reshape(1, -1))[0]:
            valid[:, rel_slice] = 0.0
        if drop[0]:
            lo = NATIVE_SLICE.start + native_lo
            valid[0, lo : lo + _JOINTS_PER_ARM + 1] = 0.0
    return action, valid


def robomind_tienkung_episode_window(
    state: np.ndarray,
    action: np.ndarray,
    offset: int,
    n_rows: int,
    *,
    episode_intent: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One window of ONE episode -- the reader's and the stats row source's single path."""
    offset, n_rows = int(offset), int(n_rows)
    window = state[offset : offset + n_rows]
    c, init = (
        tienkung_episode_grip_intent(action)
        if episode_intent is None
        else episode_intent
    )
    frames = [offset - 1 + k for k in range(n_rows)]
    anchor = state[0]
    return robomind_tienkung_aligned_action(
        measured_joint_left=window[:, _LEFT_JOINT_COLS],
        measured_joint_right=window[:, _RIGHT_JOINT_COLS],
        native=tienkung_native_block(window[0], action[offset : offset + n_rows - 1]),
        anchor_joint_left=anchor[_LEFT_JOINT_COLS],
        anchor_joint_right=anchor[_RIGHT_JOINT_COLS],
        grip_intent=np.stack(
            [intent_at(c[:, a], frames, init=bool(init[a])) for a in (0, 1)], axis=1
        ),
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class RoboMINDTienKungAlignedDataset(ActionBaseDataset):
    """RoboMIND ``tienkung_gello_1rgb`` in the 64-D aligned action layout."""

    _emit_action_valid = True

    def __init__(
        self,
        root: str,
        fps: float = 30.0,
        chunk_length: int = 16,
        mode: str = "wam",
        tolerance_s: float = 1e-4,
        action_normalization: str | None = None,
        sample_stride: int = 1,
        min_episode_length: int = 0,
        parts: list[str] | None = None,
        view_hw: tuple[int, int] = DEFAULT_VIEW_HW,
        action_stats_path: str | None = None,
        latent_action: dict | None = None,
    ) -> None:
        Dataset.__init__(self)
        self._view_hw = (int(view_hw[0]), int(view_hw[1]))
        self._latent_action = as_plain_dict(latent_action)
        self._core_key = _IMAGE_FEATURE
        self._aux_keys: tuple[str, ...] = ()
        self._dp_epoch_hint = 0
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
            else _NORMALIZER_DIR / ALIGNED_STATS_NAME
        )
        if action_normalization is not None and not self._stats_file.is_file():
            raise FileNotFoundError(
                f"{self._stats_file} not found. Fit it with "
                "`python -m cosmos_framework.data.generator.action.stats_fit`, or pass action_normalization=None "
                "to train on raw channels deliberately."
            )
        self._build_index(parts, min_episode_length)

    def _init_base_fields(
        self,
        *,
        root: str,
        fps: float,
        chunk_length: int,
        mode: str,
        tolerance_s: float,
        action_normalization: str | None,
        sample_stride: int,
    ) -> None:
        """Every attribute ``ActionBaseDataset.__init__`` sets, set here instead."""
        self._fps = float(fps)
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
        self._viewpoint = _VIEWPOINT
        self._domain_name = ALIGNED_DOMAIN_NAME
        try:
            self._domain_id = get_domain_id(ALIGNED_DOMAIN_NAME)
        except KeyError as exc:
            raise KeyError(
                f"{ALIGNED_DOMAIN_NAME!r} is not registered. It must be added to BOTH "
                "`domain_utils` tables (id in the 30-49 aligned-layout range, width "
                f"{robomind_tienkung_aligned_dim()}) and to `aligned_action.ALIGNED_DOMAIN` / "
                "`ALIGNED_WIDTH`; `is_valid_domain_name` reads only the width table, so a "
                "one-table edit is silently invalid."
            ) from exc
        self._action_normalization = action_normalization
        self._norm_stats: dict[str, torch.Tensor] | None = None
        self._root = Path(root)
        self._info: dict[str, Any] = {}
        self._episodes: dict[int, dict[str, Any]] = {}
        self._tasks: dict[int, str] = {}
        self._rows_cache: list[dict[str, Any]] | None = None

    @staticmethod
    def _require_seven_dof(path: Path, state: np.ndarray, action: np.ndarray) -> None:
        """Refuse a raw vector that is not 2 arms x (7 joints + 1 gripper)."""
        for name, values in (("state", state), ("action", action)):
            if values.ndim != 2 or values.shape[1] != _RAW_WIDTH:
                raise ValueError(
                    f"{path}: expected {name} [N, {_RAW_WIDTH}] -- 2 arms x (7 joints + 1 "
                    f"gripper) -- got {values.shape}. A different width means the joint count per "
                    "arm changed: re-measure before widening this check."
                )

    def _build_index(self, parts: list[str] | None, min_episode_length: int) -> None:
        """Read every episode parquet into flat, episode-contiguous arrays."""
        import pyarrow.parquet as pq  # noqa: PLC0415 -- heavy, and only needed at construction

        self._parts = discover_parts(self._root, parts)
        state_parts: list[np.ndarray] = []
        action_parts: list[np.ndarray] = []
        ts_parts: list[np.ndarray] = []
        task_parts: list[np.ndarray] = []
        ep_part: list[int] = []
        ep_local: list[int] = []
        ep_count: list[int] = []
        self._part_info: list[dict[str, Any]] = []
        for part_idx, part in enumerate(self._parts):
            info = json.loads((part / "meta" / "info.json").read_text())
            self._part_info.append(info)
            if not self._info:
                self._info = info
            local_tasks = {
                int(row["task_index"]): str(row["task"])
                for row in _read_jsonl(part / "meta" / "tasks.jsonl")
            }
            remap: dict[int, int] = {}
            for local_id, text in sorted(local_tasks.items()):
                remap[local_id] = len(self._tasks)
                self._tasks[len(self._tasks)] = text
            chunks_size = int(info.get("chunks_size", 1000))
            for episode in _read_jsonl(part / "meta" / "episodes.jsonl"):
                local_index = int(episode["episode_index"])
                path = part / str(info["data_path"]).format(
                    episode_chunk=local_index // chunks_size,
                    episode_index=local_index,
                )
                if not path.is_file():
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
                self._require_seven_dof(path, state, action)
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
                ep_part.append(part_idx)
                ep_local.append(local_index)
                ep_count.append(table.num_rows)
                self._episodes[len(ep_part) - 1] = {
                    "part_index": part_idx,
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
        self._valid_cum = np.cumsum(np.maximum(0, counts - self._chunk_length)).astype(
            np.int64
        )
        log.info(
            f"Loaded robomind tienkung aligned root={self._root} parts={len(self._parts)} "
            f"episodes={len(counts)} frames={len(self._row_state)} fps={self._fps} "
            f"chunk_length={self._chunk_length} windows={int(self._valid_cum[-1])}"
        )

    @property
    def action_dim(self) -> int:
        return robomind_tienkung_aligned_dim()

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*robomind_tienkung_aligned_components())

    @classmethod
    def _stats_path(cls) -> Path:
        return _NORMALIZER_DIR / ALIGNED_STATS_NAME

    def load_action_stats(self) -> dict[str, torch.Tensor]:  # type: ignore[override]
        """Per INSTANCE, so ``action_stats_path`` is honoured and no classmethod is mutated."""
        from cosmos_framework.data.generator.action.action_normalization import (  # noqa: PLC0415
            load_action_stats,
        )

        return {
            key: torch.from_numpy(value).float()
            for key, value in load_action_stats(str(self._stats_file)).items()
        }

    def _compute_idle_frames(self, action: torch.Tensor) -> int:
        """Score idle on the channels this member FILLS, not on its two blank absolute arms."""
        return compute_idle_frames(
            action[:, _IDLE_SLICE],
            build_action_spec(*robomind_tienkung_idle_components()),
            eps_t=_IDLE_EPS_T_PER_FPS / self._fps,
            eps_r=np.deg2rad(_IDLE_EPS_R_DEG_PER_FPS) / self._fps,
            eps_g=_IDLE_EPS_G,
            joint_threshold=_IDLE_JOINT_THRESHOLD_PER_FPS / self._fps,
            min_streak=_IDLE_MIN_STREAK,
        )

    def __len__(self) -> int:
        total = int(self._valid_cum[-1]) if self._valid_cum.size else 0
        return max(0, (total + self._sample_stride - 1) // self._sample_stride)

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """Per-episode ``(start, length)`` flat-index blocks for ``ActionIterableShuffleDataset``."""
        blocks: list[tuple[int, int]] = []
        previous = 0
        for cumulative in np.asarray(self._valid_cum).tolist():
            cumulative = int(cumulative)
            if cumulative > previous:
                blocks.append((previous, cumulative - previous))
            previous = cumulative
        return blocks

    def _window(self, idx: int) -> tuple[int, int, int]:
        """flat sample index -> ``(episode slot, first row, offset within the episode)``."""
        flat = int(idx) * self._sample_stride
        total = int(self._valid_cum[-1]) if self._valid_cum.size else 0
        if not 0 <= flat < total:
            raise IndexError(f"sample index {idx} out of range for {len(self)} samples")
        slot = int(np.searchsorted(self._valid_cum, flat, side="right"))
        previous = int(self._valid_cum[slot - 1]) if slot > 0 else 0
        offset = flat - previous
        return slot, int(self._ep_starts[slot]) + offset, offset

    def _encoder_cfg(self) -> dict[str, Any]:
        """The encoder config for THIS sample, ``num_aux_views`` DERIVED from our own cameras."""
        return {
            **(self._latent_action or {}),
            "num_aux_views": 2 * len(self._aux_keys),
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        mode = self._choose_mode()
        slot, start, _offset = self._window(idx)
        action, valid = self._build_action(slot, start)
        video = self._load_video(slot, start, self._chunk_length + 1)
        task = self._tasks[int(self._row_task[start])]
        ai_caption = random.choice(
            [p.strip() for p in task.split(" | ") if p.strip()] or [task]
        )

        _t_clip, _views, action = truncate_to_clip(
            self._latent_action,
            {_IMAGE_FEATURE: video},
            action,
            slot,
            _offset,
            self._dp_epoch_hint,
        )
        video = _views[_IMAGE_FEATURE]
        valid = valid[: int(action.shape[0])]

        extras: dict[str, Any] = {"action_valid": valid}
        if self._latent_action is not None:
            extras["latent_action_present"] = torch.tensor(
                choose_present_slots(
                    self._latent_action, slot, _offset, self._dp_epoch_hint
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
                    episode_idx=slot,
                    start=_offset,
                    epoch=self._dp_epoch_hint,
                    dataset_name="RoboMINDTienKung",
                )
            )

        return self._build_result(
            mode=mode,
            video=video,
            action=action,
            ai_caption=ai_caption,
            **extras,
        )

    def _build_action(self, slot: int, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The ``[chunk_length + 1, 64]`` action and its matching ``action_valid``."""
        lo = int(self._ep_starts[slot])
        hi = (
            int(self._ep_starts[slot + 1])
            if slot + 1 < len(self._ep_starts)
            else len(self._row_action)
        )
        action, valid = robomind_tienkung_episode_window(
            self._row_state[lo:hi],
            self._row_action[lo:hi],
            int(start) - lo,
            self._chunk_length + 1,
            episode_intent=self._episode_grip_intent(slot),
        )
        return torch.from_numpy(action), torch.from_numpy(valid)

    def _episode_grip_intent(self, slot: int) -> tuple[np.ndarray, np.ndarray]:
        """The episode's ``([L, 2] intent, [2] init)``, cached per worker."""

        def build() -> tuple[np.ndarray, np.ndarray]:
            lo = int(self._ep_starts[slot])
            hi = (
                int(self._ep_starts[slot + 1])
                if slot + 1 < len(self._ep_starts)
                else len(self._row_action)
            )
            return tienkung_episode_grip_intent(self._row_action[lo:hi])

        cache = getattr(self, "_grip_cache", None)
        if cache is None:
            cache = self._grip_cache = EpisodeIntentCache()
        return cache.get(int(slot), build)

    def window_grip_intent(self, slot: int, start: int) -> np.ndarray:
        """``[chunk_length + 1, 2]``: row 0 at ``start - 1``, row k at ``start + k - 1``."""
        c, init = self._episode_grip_intent(slot)
        f0 = int(start) - int(self._ep_starts[slot])
        frames = [f0 - 1 + k for k in range(self._chunk_length + 1)]
        return np.stack(
            [intent_at(c[:, a], frames, init=bool(init[a])) for a in (0, 1)], axis=1
        )

    def _video_path_lerobot_v21(self, slot: int) -> Path:
        part_idx = int(self._ep_part[slot])
        info = self._part_info[part_idx]
        local_index = int(self._ep_index[slot])
        chunks_size = int(info.get("chunks_size", 1000))
        rel = str(info["video_path"]).format(
            video_key=_IMAGE_FEATURE,
            episode_chunk=local_index // chunks_size,
            chunk_index=local_index // chunks_size,
            episode_index=local_index,
            file_index=local_index // chunks_size,
        )
        return self._parts[part_idx] / rel

    def _load_video(self, slot: int, start: int, rows: int) -> torch.Tensor:
        """``[rows, 3, H, W]`` at ``self._view_hw``, from the one ``camera_top`` stream."""
        from lerobot.datasets.video_utils import decode_video_frames  # noqa: PLC0415

        timestamps = [float(t) for t in self._row_timestamp[start : start + rows]]
        return self._resize(
            decode_video_frames(
                self._video_path_lerobot_v21(slot), timestamps, self._tolerance_s
            )
        )

    def _resize(self, frames: torch.Tensor) -> torch.Tensor:
        height, width = self._view_hw
        if frames.shape[-2:] == (height, width):
            return frames
        return F.interpolate(
            frames, size=(height, width), mode="bilinear", align_corners=False
        )


RESERVED_WIDTH: int | None = ALIGNED_WIDTH.get(ALIGNED_DOMAIN_NAME)
