# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""oxe/Bridge (HumanGen ``bridge_oxe``, WidowX, 5 fps) in the aligned action layout -- 56 wide."""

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
    Pos,
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    ABS_RIGHT_SLICE,
    grip_channel,
    GripSignal,
    NATIVE_SLICE,
    REL_SLICE,
    relative_block,
    RelativeAnchor,
    shared_spec_blocks,
    action_valid,
)
from cosmos_framework.data.generator.action.datasets.base_dataset import (
    ActionBaseDataset,
)
from cosmos_framework.data.generator.action.datasets.bridge_orig_lerobot_dataset import (
    _BRIDGE_TO_OPENCV,
    _DEFAULT_ROTATION,
)
from cosmos_framework.data.generator.action.latent_action_prompt import as_plain_dict
from cosmos_framework.data.generator.action.latent_action_slots import (
    build_encoder_slots,
    choose_present_slots,
    truncate_to_clip,
)
from cosmos_framework.data.generator.action.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.pose_utils import convert_rotation
from cosmos_framework.data.generator.action.tool_frames import (
    ROT_BRIDGE_GRIP,
    to_house_rotation,
)
from cosmos_framework.utils import log
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset

_STATE_FEATURE = "observation.state"
_ACTION_FEATURE = "action"
_IMAGE_FEATURE = "observation.images.image"

_S_POS = slice(0, 3)
_S_EULER = slice(3, 6)
_S_PAD = 6
_S_GRIP = 7
_STATE_WIDTH = 8
_A_GRIP = 6
_ACTION_WIDTH = 7
NATIVE_CMD_SLICE: slice = slice(NATIVE_SLICE.start, NATIVE_SLICE.start + _ACTION_WIDTH)
NATIVE_JAW_MEAS: int = NATIVE_CMD_SLICE.stop

_EULER_SEQ = "xyz"

_STATE_TO_GRIP_ROT: np.ndarray = np.asarray(
    _DEFAULT_ROTATION, dtype=np.float64
) @ np.asarray(_BRIDGE_TO_OPENCV, dtype=np.float64)

_VIEWPOINT = "third_person_view"

_CAMERA_LABEL = "Fixed third-person camera looking at the WidowX workspace"

DEFAULT_VIEW_HW: tuple[int, int] = (288, 384)

_NORMALIZER_DIR = normalizer_stats_dir()

ALIGNED_STATS_NAME = "oxe_bridge_aligned_stats.json"

ALIGNED_DOMAIN_NAME = "oxe_bridge_aligned"


def oxe_bridge_native_components() -> list[Any]:
    """The 7 native channels: the raw ``action`` row."""
    return [
        Pos(prefix="native_cmd"),
        Joint(n=3, label="deuler", prefix="native_cmd"),
        Gripper(prefix="native_cmd"),
    ]


def oxe_bridge_aligned_components() -> list[Any]:
    """The 56 channels: 48 shared, the native ``action`` row, then the measured closure."""
    return [
        *shared_spec_blocks(),
        *oxe_bridge_native_components(),
        GripSignal("native_jaw_meas"),
    ]


def oxe_bridge_aligned_dim() -> int:
    """56, derived from the components rather than written down."""
    return sum(
        len(component.names()) for component in oxe_bridge_aligned_components()
    )


def grip_closure(openness: Any) -> np.ndarray:
    """An openness (1 = open) -> the shared CLOSURE (0 = open, 1 = closed), clipped to [0, 1]."""
    return np.clip(1.0 - np.asarray(openness, dtype=np.float64), 0.0, 1.0)


def oxe_bridge_grip_pose(state: Any) -> tuple[np.ndarray, np.ndarray]:
    """``[N, 8]`` raw state -> ``([N, 3]`` grip-site position m, ``[N, 4]`` orientation xyzw``)``."""
    array = np.asarray(state, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != _STATE_WIDTH:
        raise ValueError(f"state must be [N, {_STATE_WIDTH}]; got {array.shape}")
    rot = Rotation.from_euler(_EULER_SEQ, array[:, _S_EULER]).as_matrix()
    grip_rot = to_house_rotation(rot @ _STATE_TO_GRIP_ROT, ROT_BRIDGE_GRIP)
    return array[:, _S_POS].copy(), Rotation.from_matrix(grip_rot).as_quat()


def oxe_bridge_abs_block(state: Any, closure: Any) -> np.ndarray:
    """``[N, 8]`` raw state + ``[N]`` closure -> the ``[N, 10]`` absolute arm block."""
    array = np.asarray(state, dtype=np.float64)
    position, quat_xyzw = oxe_bridge_grip_pose(array)
    rot6d = convert_rotation(
        torch.from_numpy(quat_xyzw).float(),
        input_format="quat_xyzw",
        output_format="rot6d",
    ).numpy()
    grip = np.asarray(closure, dtype=np.float64).reshape(-1, 1)
    if grip.shape[0] != array.shape[0]:
        raise ValueError(
            f"closure has {grip.shape[0]} rows for {array.shape[0]} states"
        )
    return np.concatenate([position, rot6d, grip], axis=-1).astype(np.float32)


def episode_start_command(state_row: Any) -> np.ndarray:
    """The ``[7]`` command row 0 carries at an EPISODE START, where no command preceded the window."""
    out = np.zeros(_ACTION_WIDTH, dtype=np.float32)
    out[_A_GRIP] = 1.0 if float(np.asarray(state_row)[_S_GRIP]) >= 0.5 else 0.0
    return out


def shift_command_block(command: Any, previous: Any | None) -> np.ndarray:
    """``[T, C]`` commands for window steps 0..T-1 -> ``[T + 1, C]`` rows aligned to the pose rows."""
    cmd = np.atleast_2d(np.asarray(command, dtype=np.float32))
    head = (
        cmd[:1]
        if previous is None
        else np.asarray(previous, dtype=np.float32).reshape(1, -1)
    )
    if head.shape[1] != cmd.shape[1]:
        raise ValueError(
            f"previous has width {head.shape[1]}, command has {cmd.shape[1]}"
        )
    return np.concatenate([head, cmd], axis=0)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def discover_parts(root: Path, parts: list[str] | None = None) -> list[Path]:
    """``root`` is either one part directory or the collection directory holding several."""
    if (root / "meta" / "info.json").is_file():
        if parts:
            raise ValueError(
                f"{root} is a single part directory; `parts` cannot select within it"
            )
        return [root]
    found = sorted(
        child
        for child in root.iterdir()
        if child.is_dir() and (child / "meta" / "info.json").is_file()
    )
    if parts:
        wanted = set(parts)
        found = [p for p in found if p.name in wanted]
        missing = wanted - {p.name for p in found}
        if missing:
            raise FileNotFoundError(
                f"requested part(s) not under {root}: {sorted(missing)}"
            )
    if not found:
        raise FileNotFoundError(
            f"{root} is neither a lerobot part directory (no meta/info.json) nor a collection "
            "directory containing one"
        )
    return found


class OxeBridgeAlignedDataset(ActionBaseDataset):
    """oxe/Bridge in the 56-D aligned action layout."""

    _emit_action_valid = True

    def __init__(
        self,
        root: str,
        fps: float = 5.0,
        chunk_length: int = 16,
        mode: str = "wam",
        tolerance_s: float = 1e-4,
        action_normalization: str | None = "block_affine",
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
                "`python -m cosmos_framework.data.generator.action.stats_fit`, or pass action_normalization=None to "
                "train on raw channels deliberately."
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
                f"`domain_utils` tables (id in the 30-49 aligned-layout range, width "
                f"{oxe_bridge_aligned_dim()}) and to `aligned_action.ALIGNED_DOMAIN` / "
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
        self._window_starts_cache: list[int] | None = None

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
        self._part_info = []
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
                if state.shape[1] != _STATE_WIDTH or action.shape[1] != _ACTION_WIDTH:
                    raise ValueError(
                        f"{path}: expected state [N,{_STATE_WIDTH}] and action "
                        f"[N,{_ACTION_WIDTH}]; got {state.shape} and {action.shape}"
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
                ep_count.append(table.num_rows)
                self._episodes[slot] = {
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
            f"Loaded oxe_bridge aligned root={self._root} parts={len(self._parts)} "
            f"episodes={len(counts)} frames={len(self._row_state)} fps={self._fps} "
            f"chunk_length={self._chunk_length} windows={int(self._valid_cum[-1])}"
        )

    @property
    def action_dim(self) -> int:
        return oxe_bridge_aligned_dim()

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*oxe_bridge_aligned_components())

    @classmethod
    def _stats_path(cls) -> Path:
        return _NORMALIZER_DIR / ALIGNED_STATS_NAME

    def load_action_stats(self) -> dict[str, torch.Tensor]:  # type: ignore[override]
        """Per INSTANCE, so `action_stats_path` is honoured and no classmethod is mutated."""
        from cosmos_framework.data.generator.action.action_normalization import (  # noqa: PLC0415
            load_action_stats,
        )

        return {
            key: torch.from_numpy(value).float()
            for key, value in load_action_stats(str(self._stats_file)).items()
        }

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

    def action_window(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``idx``'s full ``(action, action_valid)`` window, no video decoded."""
        return self._build_action(*self._window(idx))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        mode = self._choose_mode()
        slot, start, _offset = self._window(idx)
        action, valid = self.action_window(idx)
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
                    dataset_name="OxeBridge",
                )
            )

        return self._build_result(
            mode=mode,
            video=video,
            action=action,
            ai_caption=ai_caption,
            **extras,
        )

    def _build_action(
        self, slot: int, start: int, offset: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The ``[chunk_length + 1, 56]`` action and its matching ``action_valid``."""
        rows = self._chunk_length + 1
        state = self._row_state[start : start + rows]
        position, quat_xyzw = oxe_bridge_grip_pose(state)

        command = grip_closure(
            self._row_action[start : start + self._chunk_length, _A_GRIP]
        )
        closure = grip_channel(
            float(grip_closure(state[0, _S_GRIP])),
            command,
            rows,
        )

        anchor_pos, anchor_quat = oxe_bridge_grip_pose(
            self._row_state[int(self._ep_starts[slot])][None, :]
        )
        rel = relative_block(
            n_rows=rows,
            quat_order="xyzw",
            anchor=RelativeAnchor(right_pos=anchor_pos[0], right_quat=anchor_quat[0]),
            right_pos=position,
            right_quat=quat_xyzw,
        )

        native = shift_command_block(
            self._row_action[start : start + self._chunk_length],
            (
                episode_start_command(state[0])
                if offset == 0
                else self._row_action[start - 1]
            ),
        )

        closure[0] = float(grip_closure(native[0, _A_GRIP]))
        out = np.zeros((rows, self.action_dim), dtype=np.float32)
        out[:, ABS_RIGHT_SLICE] = oxe_bridge_abs_block(state, closure)
        out[:, REL_SLICE] = rel.values
        out[:, NATIVE_CMD_SLICE] = native
        out[:, NATIVE_JAW_MEAS] = 1.0 - np.asarray(state[:, _S_GRIP], dtype=np.float32)
        valid = action_valid(
            rel_valid=rel.valid,
            abs_left=False,
            abs_right=True,
            native_valid=np.ones(
                (rows, out.shape[1] - NATIVE_SLICE.start), dtype=np.float32
            ),
        )
        return torch.from_numpy(out), torch.from_numpy(valid)

    def _video_path_lerobot_v21(self, slot: int) -> Path:
        """The episode's mp4, named by its part-local ``episode_index``."""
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
        """``[T+1, 3, H, W]`` at ``view_hw``."""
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
