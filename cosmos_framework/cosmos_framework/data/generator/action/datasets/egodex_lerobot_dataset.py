# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""EgoDex: egocentric bimanual human manipulation with 3-D hand pose, LeRobot v3.0."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from cosmos_framework.data.generator.action.datasets.base_dataset import (
    ActionBaseDataset,
)
from cosmos_framework.data.generator.action.latent_action_prompt import as_plain_dict
from cosmos_framework.data.generator.action.latent_action_slots import (
    build_encoder_slots,
    choose_present_slots,
    truncate_to_clip,
)
from cosmos_framework.utils import log

PoseConvention = Literal["backward_framewise"]
Split = Literal["train", "test", "all"]

VIDEO_KEY = "observation.images.camera"

_VAE_TILE = 16
_CAMERA_KEY = "observation.state.camera"
_WRIST_KEY = {side: f"observation.state.{side}Hand" for side in ("right", "left")}
_FINGERTIP_NAMES = (
    "ThumbTip",
    "IndexFingerTip",
    "MiddleFingerTip",
    "RingFingerTip",
    "LittleFingerTip",
)
_FINGERTIP_KEYS = {
    side: tuple(f"observation.state.{side}{n}" for n in _FINGERTIP_NAMES)
    for side in ("right", "left")
}
KNUCKLE_NAMES = (
    "IndexFingerKnuckle",
    "MiddleFingerKnuckle",
    "RingFingerKnuckle",
    "LittleFingerKnuckle",
)

_POSE_COLUMNS: tuple[str, ...] = (
    (_CAMERA_KEY,)
    + tuple(_WRIST_KEY.values())
    + _FINGERTIP_KEYS["right"]
    + _FINGERTIP_KEYS["left"]
)

_WRIST_FRAME_ALIGNMENT: dict[str, np.ndarray] = {
    "right": np.array(
        [[0, 0, -1, 0], [0, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float32
    ),
    "left": np.array(
        [[0, 0, 1, 0], [0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float32
    ),
}

RAW_ACTION_DIM = 29
_CAMERA_COLUMNS: np.ndarray = np.arange(20, 29, dtype=np.int64)

_PINCH_OPEN_M = 0.11

_EPISODE_CAMERA0 = "_episode_camera0"


def _yaw_about_up(rotation: np.ndarray) -> np.ndarray:
    """Heading of a ``[T,3,3]`` (or ``[3,3]``) rotation about ARKit's world UP (+Y), in radians."""
    z = np.atleast_3d(rotation.reshape(-1, 3, 3))[:, :, 2]
    return np.arctan2(z[:, 0], z[:, 2])


def _yaw_rotation(yaw: float) -> np.ndarray:
    """``[3,3]`` rotation by ``yaw`` about +Y."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


_CAMERA_LABEL = "Head-mounted egocentric camera worn by the person performing the task"


_DELIBERATELY_UNSET: frozenset[str] = frozenset({"_info", "_episodes", "_tasks"})

_PART_SUFFIX = re.compile(r"-part\d+$")


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t}


def strip_task_prefix(task: str, subset: str) -> str:
    """Drop the redundant ``"<category>: "`` head EgoDex puts on every task sentence."""
    head, sep, rest = task.partition(": ")
    if not sep or not rest.strip():
        return task
    sub_tokens = _tokens(_PART_SUFFIX.sub("", subset))
    head_tokens = _tokens(head)
    if head_tokens <= sub_tokens or sub_tokens <= head_tokens:
        return rest.strip()
    return task


@dataclass(slots=True)
class _Subset:
    """One EgoDex LeRobot root: ``<root>/<split>/<name>``."""

    name: str
    root: Path
    video_path_tmpl: str
    source_fps: float
    tasks: list[str]
    source_hw: tuple[int, int]


def _as_44(column: pa.ChunkedArray | pa.Array) -> np.ndarray:
    """A nested 4x4 pose column -> ``[N, 4, 4]`` straight off the Arrow buffers."""
    array = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    if isinstance(array, pa.ExtensionArray):
        array = array.storage
    while (
        pa.types.is_list(array.type)
        or pa.types.is_large_list(array.type)
        or pa.types.is_fixed_size_list(array.type)
    ):
        array = array.flatten()
    flat = array.to_numpy(zero_copy_only=False)
    if flat.size != len(column) * 16:
        raise ValueError(
            f"pose column flattened to {flat.size} values for {len(column)} rows; expected "
            f"{len(column) * 16}. A null or a sliced offset would do this, and reshaping anyway "
            "would silently shift every pose."
        )
    return flat.reshape(-1, 4, 4)


class EgoDexLeRobotDataset(ActionBaseDataset):
    """Windows of egocentric video with the wrist, fingertip and camera poses, across all 240 EgoDex roots."""

    EMBODIMENT_TYPE: str = "egodex"

    def __init__(
        self,
        root: str,
        fps: float = 15.0,
        chunk_length: int = 16,
        mode: str = "forward_dynamics",
        pose_convention: PoseConvention = "backward_framewise",
        tolerance_s: float = 1e-3,
        action_normalization: str | None = None,
        sample_stride: int = 1,
        split: Split = "train",
        subsets: list[str] | None = None,
        image_height: int | None = 288,
        min_episode_length: int = 0,
        latent_action: dict | None = None,
    ) -> None:
        if pose_convention != "backward_framewise":
            raise NotImplementedError(
                f"{type(self).__name__} only supports backward_framewise pose deltas."
            )
        self._check_vae_frame_count(int(chunk_length))

        from cosmos_framework.data.generator.action.domain_utils import get_domain_id

        self._fps = float(fps)
        self._dt = 1.0 / self._fps
        self._chunk_length = int(chunk_length)
        self._sample_stride = int(sample_stride)
        if self._sample_stride < 1:
            raise ValueError(f"sample_stride must be >= 1, got {self._sample_stride}")
        self._mode = mode
        self._pose_convention = pose_convention
        self._tolerance_s = float(tolerance_s)
        self._viewpoint = "ego_view"
        self._domain_name = self.EMBODIMENT_TYPE
        self._domain_id = get_domain_id(self._domain_name)
        self._action_normalization = action_normalization
        self._norm_stats: dict[str, torch.Tensor] | None = None
        self._root = Path(root)
        self._rows_cache: list[dict[str, Any]] | None = None
        self._window_starts_cache: list[int] | None = None

        self._image_height = None if image_height is None else int(image_height)
        self._latent_action = as_plain_dict(latent_action)
        self._core_key = VIDEO_KEY
        self._aux_keys: tuple[str, ...] = ()
        self._dp_epoch_hint = 0
        self._file_cache: tuple[tuple[int, int, int], dict[str, np.ndarray]] | None = (
            None
        )

        self._subsets = self._discover(split, subsets)
        self._check_emitted_geometry()
        self._build_index(int(min_episode_length))

    @staticmethod
    def _check_vae_frame_count(chunk_length: int) -> None:
        """``T = chunk_length + 1`` must be 1 or 4n+1, or the Wan VAE asserts mid-training."""
        t = chunk_length + 1
        if t != 1 and (t - 1) % 4 != 0:
            raise ValueError(
                f"chunk_length={chunk_length} gives T={t} frames, but the Wan VAE requires "
                "T == 1 or (T-1) % 4 == 0, so T must be one of "
                "1, 5, 9, 13, 17. It asserts inside the first forward, after allocation, on "
                "every rank."
            )

    def _target_width(self, width: int, height: int) -> int:
        """Aspect-preserving EVEN width at ``image_height`` -- the ONE definition of it."""
        assert self._image_height is not None
        return max(2, int(round(width * self._image_height / height / 2)) * 2)

    def _check_emitted_geometry(self) -> None:
        """Every subset must resize to a VAE-legal ``(image_height, target_w)``."""
        if self._image_height is None:
            return
        for sub in self._subsets:
            src_h, src_w = sub.source_hw
            out_w = self._target_width(src_w, src_h)
            if out_w % _VAE_TILE or self._image_height % _VAE_TILE:
                raise ValueError(
                    f"{sub.name}: source {src_w}x{src_h} at image_height="
                    f"{self._image_height} resizes to {out_w}x{self._image_height}, which is "
                    f"not a multiple of {_VAE_TILE}; image_height=288 gives 512x288 on this "
                    "corpus."
                )

    def _discover(self, split: Split, subsets: list[str] | None) -> list[_Subset]:
        """Find the LeRobot roots to index, and read the per-root metadata that is not per-episode."""
        if subsets is not None:
            names = list(subsets)
        else:
            if split not in ("train", "test", "all"):
                raise ValueError(f"split must be train|test|all, got {split!r}")
            splits = ("train", "test") if split == "all" else (split,)
            names = sorted(
                f"{s}/{p.parent.parent.name}"
                for s in splits
                for p in (self._root / s).glob("*/meta/info.json")
            )
        if not names:
            raise FileNotFoundError(
                f"{self._root}: no EgoDex sub-dataset found for split={split!r}. Expected "
                f"<root>/train/<task>/meta/info.json. `root` is the PARENT of train/ and test/, "
                "not a single LeRobot root."
            )

        out: list[_Subset] = []
        for name in names:
            sub_root = self._root / name
            info = json.loads((sub_root / "meta" / "info.json").read_text())
            source_fps = float(info["fps"])
            source_hw = info["features"][VIDEO_KEY]["shape"][:2]
            ratio = source_fps / self._fps
            if not float(ratio).is_integer():
                raise ValueError(
                    f"{name}: source fps {source_fps} is not an integer multiple of the target "
                    f"fps {self._fps}, so no fixed frame stride reproduces the target rate."
                )
            tasks_df = pq.read_table(sub_root / "meta" / "tasks.parquet").to_pandas()
            texts = tasks_df["task"] if "task" in tasks_df.columns else tasks_df.index
            by_index = {
                int(i): strip_task_prefix(str(t), name)
                for t, i in zip(texts, tasks_df["task_index"])
            }
            out.append(
                _Subset(
                    name=name,
                    root=sub_root,
                    video_path_tmpl=info["video_path"],
                    source_fps=source_fps,
                    tasks=[by_index[i] for i in sorted(by_index)],
                    source_hw=(int(source_hw[0]), int(source_hw[1])),
                )
            )
        return out

    def _build_index(self, min_episode_length: int) -> None:
        """One row per usable episode, read from ``meta/episodes/`` alone."""
        need = self._source_stride * self._chunk_length + 1
        keys = (
            "episode",
            "length",
            "task",
            "row0",
            "data_chunk",
            "data_file",
            "vid_chunk",
            "vid_file",
            "from_ts",
        )
        sub_ids: list[np.ndarray] = []
        fields: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        window_counts: list[np.ndarray] = []
        n_seen = 0

        for sub_id, sub in enumerate(self._subsets):
            rows = self._read_episode_rows(sub)
            n_seen += len(rows["episode"])
            keep = rows["length"] >= max(need, int(min_episode_length))
            if not keep.any():
                continue
            sub_ids.append(np.full(int(keep.sum()), sub_id, dtype=np.int32))
            for key in keys:
                fields[key].append(rows[key][keep])
            window_counts.append(
                (rows["length"][keep] - need) // self._sample_stride + 1
            )

        if not sub_ids:
            raise ValueError(
                f"{self._root}: no episode across {len(self._subsets)} sub-dataset(s) is long "
                f"enough for chunk_length={self._chunk_length} at fps={self._fps} "
                f"(needs {need} source frames)."
            )
        self._ep_sub: np.ndarray = np.concatenate(sub_ids)
        self._ep_episode: np.ndarray = np.concatenate(fields["episode"])
        self._ep_length: np.ndarray = np.concatenate(fields["length"])
        self._ep_task: np.ndarray = np.concatenate(fields["task"])
        self._ep_row0: np.ndarray = np.concatenate(fields["row0"])
        self._ep_data_chunk: np.ndarray = np.concatenate(fields["data_chunk"])
        self._ep_data_file: np.ndarray = np.concatenate(fields["data_file"])
        self._ep_vid_chunk: np.ndarray = np.concatenate(fields["vid_chunk"])
        self._ep_vid_file: np.ndarray = np.concatenate(fields["vid_file"])
        self._ep_from_ts: np.ndarray = np.concatenate(fields["from_ts"])
        self._valid_cum: np.ndarray = np.cumsum(np.concatenate(window_counts)).astype(
            np.int64
        )
        self._total_windows = int(self._valid_cum[-1]) if len(self._valid_cum) else 0
        log.info(
            f"EgoDex: {len(self._ep_sub)}/{n_seen} episodes usable across "
            f"{len(self._subsets)} sub-dataset(s), {self._total_windows} windows, "
            f"chunk_length={self._chunk_length}, fps={self._fps}"
        )

    @property
    def _source_stride(self) -> int:
        """Source frames per emitted frame."""
        return max(int(round(s.source_fps / self._fps)) for s in self._subsets)

    def _read_episode_rows(self, sub: _Subset) -> dict[str, np.ndarray]:
        """The per-episode index columns of one sub-dataset, as numpy arrays."""
        vid = f"videos/{VIDEO_KEY}"
        columns = [
            "episode_index",
            "tasks",
            "length",
            "data/chunk_index",
            "data/file_index",
            "dataset_from_index",
            f"{vid}/chunk_index",
            f"{vid}/file_index",
            f"{vid}/from_timestamp",
        ]
        parts = sorted((sub.root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
        if not parts:
            raise FileNotFoundError(
                f"{sub.name}: no meta/episodes/chunk-*/file-*.parquet"
            )
        table = pa.concat_tables([pq.read_table(p, columns=columns) for p in parts])

        def col(name: str, dtype: Any) -> np.ndarray:
            return np.asarray(
                table.column(name).to_numpy(zero_copy_only=False), dtype=dtype
            )

        task_text = [t[0] if t else "" for t in table.column("tasks").to_pylist()]
        text_to_local = {text: i for i, text in enumerate(sub.tasks)}
        try:
            task = np.asarray(
                [text_to_local[strip_task_prefix(t, sub.name)] for t in task_text],
                dtype=np.int32,
            )
        except KeyError as exc:
            raise ValueError(
                f"{sub.name}: an episode names a task that meta/tasks.parquet does not "
                f"contain ({exc}). The two disagree; the root is inconsistent."
            ) from exc

        data_chunk = col("data/chunk_index", np.int32)
        data_file = col("data/file_index", np.int32)
        from_index = col("dataset_from_index", np.int64)
        row0 = np.empty_like(from_index)
        for chunk, file in {(int(c), int(f)) for c, f in zip(data_chunk, data_file)}:
            mask = (data_chunk == chunk) & (data_file == file)
            row0[mask] = from_index[mask] - from_index[mask].min()

        return {
            "episode": col("episode_index", np.int64),
            "length": col("length", np.int64),
            "task": task,
            "row0": row0,
            "data_chunk": data_chunk,
            "data_file": data_file,
            "vid_chunk": col(f"{vid}/chunk_index", np.int32),
            "vid_file": col(f"{vid}/file_index", np.int32),
            "from_ts": col(f"{vid}/from_timestamp", np.float64),
        }

    def _compute_idle_frames(self, action: torch.Tensor, min_streak: int = 3) -> int:
        """Idle = the head is still AND neither hand is moving, for ``min_streak`` rows running."""
        eps = 5e-3 / self._fps
        head_step = np.linalg.norm(action[:, 20:23].numpy(), axis=-1)
        wrists = action[:, [0, 1, 2, 10, 11, 12]].numpy().reshape(len(action), 2, 3)
        hand_step = np.concatenate(
            [[np.inf], np.linalg.norm(np.diff(wrists, axis=0), axis=-1).max(axis=-1)]
        )
        still = (head_step < eps) & (hand_step < eps)
        total, run = 0, 0
        for flag in [*still.tolist(), False]:
            if flag:
                run += 1
                continue
            if run >= min_streak:
                total += run
            run = 0
        return int(total)

    def __len__(self) -> int:
        return self._total_windows

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """(start, length) per episode, for ActionIterableShuffleDataset."""
        starts = np.concatenate([[0], self._valid_cum[:-1]])
        return [(int(s), int(c - s)) for s, c in zip(starts, self._valid_cum.tolist())]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._build_item(int(idx))

    def _locate(self, idx: int) -> tuple[int, int]:
        """Flat window index -> (row into the episode index, first SOURCE frame in the episode)."""
        if not 0 <= idx < self._total_windows:
            raise IndexError(
                f"index {idx} out of range for {self._total_windows} windows"
            )
        pos = int(np.searchsorted(self._valid_cum, idx, side="right"))
        prev = int(self._valid_cum[pos - 1]) if pos > 0 else 0
        return pos, (idx - prev) * self._sample_stride

    def _raw_window(
        self, idx: int
    ) -> tuple[int, int, _Subset, int, dict[str, np.ndarray], torch.Tensor]:
        """``(pos, start, sub, stride, rows, raw action)`` of one window -- the action half of :meth:`_build_item`, shared with the aligned-layout member's action-only ``action_window`` so the stats row source reads exactly the windows and actions training reads."""
        pos, start = self._locate(idx)
        sub = self._subsets[int(self._ep_sub[pos])]
        stride = int(round(sub.source_fps / self._fps))
        rows = self._window_rows(pos, start, stride)
        return pos, start, sub, stride, rows, self._build_raw_action(rows)

    def _build_item(self, idx: int) -> dict[str, Any]:
        mode = self._choose_mode()
        pos, start, sub, stride, rows, action = self._raw_window(idx)
        frames = self._decode(sub, pos, rows["timestamp"])

        _t_clip, _views, action = truncate_to_clip(
            self._latent_action,
            {VIDEO_KEY: frames},
            action,
            int(self._ep_sub[pos]) * 1_000_000 + int(self._ep_episode[pos]),
            start,
            self._dp_epoch_hint,
        )
        frames = _views[VIDEO_KEY]
        ai_caption = random.choice(
            [
                p.strip()
                for p in sub.tasks[int(self._ep_task[pos])].split(" | ")
                if p.strip()
            ]
            or [sub.tasks[int(self._ep_task[pos])]]
        )

        extras: dict[str, Any] = {}
        if self._latent_action is not None:
            episode_uid = int(self._ep_sub[pos]) * 1_000_000 + int(
                self._ep_episode[pos]
            )
            extras["latent_action_present"] = torch.tensor(
                choose_present_slots(
                    self._latent_action, episode_uid, start, self._dp_epoch_hint
                ),
                dtype=torch.bool,
            )
            extras.update(
                build_encoder_slots(
                    self._latent_action,
                    {VIDEO_KEY: frames},
                    core_key=self._core_key,
                    aux_keys=self._aux_keys,
                    camera_labels=[_CAMERA_LABEL],
                    episode_idx=episode_uid,
                    start=start,
                    epoch=self._dp_epoch_hint,
                    dataset_name="EgoDex",
                )
            )

        action_valid = self._action_valid(sub, pos, start, stride, action)
        if action_valid is not None:
            extras["action_valid"] = action_valid

        return self._build_result(
            mode=mode, video=frames, action=action, ai_caption=ai_caption, **extras
        )

    def _action_valid(
        self,
        sub: _Subset,
        pos: int,
        start: int,
        stride: int,
        action: torch.Tensor,
    ) -> torch.Tensor | None:
        """``[T, D]`` per-channel validity for one window, or None to emit no key at all."""
        if not getattr(self, "_emit_action_valid", False) or self._ghost_mask is None:
            return None
        split, root = sub.name.split("/", 1)
        valid = self._ghost_mask.window_channel_validity(
            split,
            root,
            int(self._ep_episode[pos]),
            start=start // stride,
            length=int(action.shape[0]),
            stride=1,
        )
        v = torch.from_numpy(valid[:, : int(action.shape[1])]).to(torch.float32)
        if v.shape != action.shape:
            raise ValueError(
                f"ghost mask {tuple(v.shape)} != action {tuple(action.shape)} "
                f"for {split}/{root} episode {int(self._ep_episode[pos])}"
            )
        return v

    def _load_file(self, sub_id: int, chunk: int, file: int) -> dict[str, np.ndarray]:
        """The pose + timestamp columns of one data parquet, cached one file at a time."""
        key = (sub_id, chunk, file)
        if self._file_cache is not None and self._file_cache[0] == key:
            return self._file_cache[1]
        sub = self._subsets[sub_id]
        path = sub.root / f"data/chunk-{chunk:03d}/file-{file:03d}.parquet"
        table = pq.read_table(path, columns=[*_POSE_COLUMNS, "timestamp"])
        data: dict[str, np.ndarray] = {
            c: _as_44(table.column(c)) for c in _POSE_COLUMNS
        }
        data["timestamp"] = np.asarray(
            table.column("timestamp").to_numpy(zero_copy_only=False), dtype=np.float64
        ).ravel()

        mask = (
            (self._ep_sub == sub_id)
            & (self._ep_data_chunk == chunk)
            & (self._ep_data_file == file)
        )
        if mask.any():
            expected = int((self._ep_row0[mask] + self._ep_length[mask]).max())
            if expected > len(data["timestamp"]):
                raise ValueError(
                    f"{path}: holds {len(data['timestamp'])} rows but the episode index expects "
                    f"at least {expected}. `dataset_from_index` is not file-local here, so the "
                    "assumption that episodes are written in file order has broken."
                )
        self._file_cache = (key, data)
        return data

    def _window_rows(self, pos: int, start: int, stride: int) -> dict[str, np.ndarray]:
        """``chunk_length + 1`` strided frames of one episode: every pose column plus timestamp."""
        data = self._load_file(
            int(self._ep_sub[pos]),
            int(self._ep_data_chunk[pos]),
            int(self._ep_data_file[pos]),
        )
        base = int(self._ep_row0[pos]) + start
        take = base + np.arange(self._chunk_length + 1, dtype=np.int64) * stride
        limit = int(self._ep_row0[pos]) + int(self._ep_length[pos])
        if take[-1] >= limit:
            raise IndexError(
                f"EgoDex: window at episode row {pos} (start={start}, stride={stride}) runs to "
                f"row {take[-1]} but the episode ends at {limit}. The window index and the "
                "episode lengths disagree."
            )
        out = {c: data[c][take] for c in _POSE_COLUMNS}
        out["timestamp"] = data["timestamp"][take]
        out[_EPISODE_CAMERA0] = data[_CAMERA_KEY][int(self._ep_row0[pos])][None]
        return out

    def _decode(self, sub: _Subset, pos: int, timestamps: np.ndarray) -> torch.Tensor:
        """``[T, C, H, W]`` float in [0, 1], aspect ratio preserved."""
        from lerobot.datasets.video_utils import decode_video_frames

        rel = sub.video_path_tmpl.format(
            video_key=VIDEO_KEY,
            chunk_index=int(self._ep_vid_chunk[pos]),
            file_index=int(self._ep_vid_file[pos]),
            episode_chunk=int(self._ep_vid_chunk[pos]),
            episode_file=int(self._ep_vid_file[pos]),
        )
        from_ts = float(self._ep_from_ts[pos])
        frames = decode_video_frames(
            sub.root / rel,
            [from_ts + float(t) for t in timestamps],
            self._tolerance_s,
        )
        return self._resize(frames)

    def _resize(self, frames: torch.Tensor) -> torch.Tensor:
        """Downscale to ``image_height``, preserving the aspect ratio (even width)."""
        if self._image_height is None:
            return frames
        height, width = int(frames.shape[-2]), int(frames.shape[-1])
        if height == self._image_height:
            return frames
        target_w = self._target_width(width, height)
        return F.interpolate(
            frames,
            size=(self._image_height, target_w),
            mode="bilinear",
            align_corners=False,
        )


__all__ = [
    "EgoDexLeRobotDataset",
    "RAW_ACTION_DIM",
    "VIDEO_KEY",
    "strip_task_prefix",
]
