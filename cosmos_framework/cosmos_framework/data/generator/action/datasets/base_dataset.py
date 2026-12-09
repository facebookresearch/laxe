# Copyright (c) Meta Platforms, Inc. and affiliates.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Abstract base class for Action LeRobot datasets."""

from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from cosmos_framework.data.generator.action import index_cache
from cosmos_framework.data.generator.action.action_normalization import (
    load_action_stats,
    normalize_action,
)
from cosmos_framework.data.generator.action.action_spec import ActionSpec
from cosmos_framework.data.generator.action.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.pose_utils import compute_idle_frames
from torch.utils.data import Dataset

_MODE_CHOICES = ("forward_dynamics", "inverse_dynamics", "wam")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every non-blank line of a JSON-lines file."""
    if not path.is_file():
        return []
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


class ActionBaseDataset(ABC, Dataset):
    """Abstract base for Action LeRobot datasets.

    Subclasses must implement the abstract methods listed below.
    """

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        index_cache.cache_build_index(cls)

    def __init__(
        self,
        root: str,
        domain_name: str,
        fps: float,
        chunk_length: int,
        mode: str,
        pose_convention: str,
        tolerance_s: float,
        viewpoint: str,
        action_normalization: str | None = "quantile",
        sample_stride: int = 1,
    ) -> None:
        super().__init__()
        if pose_convention != "backward_framewise":
            raise NotImplementedError(
                f"{type(self).__name__} only supports backward_framewise pose deltas."
            )

        self._fps = float(fps)
        self._dt = 1.0 / self._fps
        self._chunk_length = int(chunk_length)
        self._sample_stride = int(sample_stride)
        if self._sample_stride < 1:
            raise ValueError(f"sample_stride must be >= 1, got {self._sample_stride}")
        self._mode = mode
        self._pose_convention = pose_convention
        self._tolerance_s = float(tolerance_s)
        self._viewpoint = viewpoint
        self._domain_name = domain_name
        self._domain_id = get_domain_id(domain_name)
        self._action_normalization = action_normalization
        self._norm_stats: dict[str, torch.Tensor] | None = None

        self._root = Path(root)
        self._info = json.loads((self._root / "meta" / "info.json").read_text())
        _v3_episodes = sorted(
            (self._root / "meta" / "episodes").glob("chunk-*/file-*.parquet")
        )
        _v3_tasks = self._root / "meta" / "tasks.parquet"
        if _v3_episodes or _v3_tasks.is_file():
            self._episodes = {
                int(row["episode_index"]): row
                for path in _v3_episodes
                for row in pq.read_table(path).to_pylist()
            }
            tasks_df = pd.read_parquet(_v3_tasks)
            # LeRobot v2.x stores task text in a "task" column; v3.0 stores it as the
            # (unnamed) DataFrame index and keeps only "task_index" as a column.
            task_texts = (
                tasks_df["task"] if "task" in tasks_df.columns else tasks_df.index
            )
            self._tasks = {
                int(task_index): str(task)
                for task, task_index in zip(task_texts, tasks_df["task_index"])
            }
        else:
            self._episodes = {
                int(row["episode_index"]): row
                for row in _read_jsonl(self._root / "meta" / "episodes.jsonl")
            }
            self._tasks = {
                int(row["task_index"]): str(row["task"])
                for row in _read_jsonl(self._root / "meta" / "tasks.jsonl")
            }
            if not self._episodes:
                raise FileNotFoundError(
                    f"{self._root}: neither meta/episodes/chunk-*/file-*.parquet (v3) nor a "
                    "non-empty meta/episodes.jsonl (v2.1). This is not a LeRobot root."
                )
        # ``self._rows`` (the flat, index-sorted list of every frame dict) is built
        # lazily on first access — see the ``_rows`` property. Materializing all
        # ~18M frames as Python dicts plus a full sort costs ~13 min and tens of GB;
        # subclasses that build their own compact index (e.g. DROIDLeRobotDataset)
        # never touch it, so they must not pay for it at construction.
        self._rows_cache: list[dict[str, Any]] | None = None
        self._window_starts_cache: list[int] | None = None

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def chunk_length(self) -> int:
        return self._chunk_length

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        self._mode = value

    @property
    def domain_name(self) -> str:
        return self._domain_name

    @property
    def viewpoint(self) -> str:
        return self._viewpoint

    @property
    def domain_id(self) -> int:
        return self._domain_id

    @property
    def action_normalization(self) -> str:
        return self._action_normalization

    @property
    @abstractmethod
    def action_dim(self) -> int: ...

    @abstractmethod
    def _action_spec(self) -> ActionSpec: ...

    @property
    def action_names(self) -> list[str]:
        return self._action_spec().names

    @classmethod
    @abstractmethod
    def _stats_path(cls) -> Path:
        """Return the path to the stats JSON file for this dataset."""
        ...

    @classmethod
    def load_action_stats(cls) -> dict[str, torch.Tensor]:
        """Return action normalization stats for this dataset as torch tensors."""
        return {
            key: torch.from_numpy(value).float()
            for key, value in load_action_stats(str(cls._stats_path())).items()
        }

    @abstractmethod
    def __getitem__(self, idx: int) -> dict[str, Any]: ...

    def _compute_idle_frames(self, action: torch.Tensor) -> int:
        return compute_idle_frames(
            action,
            self._action_spec(),
            eps_t=5e-3 / self._fps,
            eps_r=np.deg2rad(1.5) / self._fps,
            eps_g=1e-2,
            joint_threshold=5e-3 / self._fps,
            min_streak=3,
        )

    def _choose_mode(self) -> str:
        if self._mode == "joint":
            return random.choice(_MODE_CHOICES)
        return self._mode

    def _video_path(self, episode: dict[str, Any], video_key: str) -> Path:
        chunk_idx = int(
            episode.get(
                f"videos/{video_key}/chunk_index",
                episode.get(
                    f"videos/{video_key}/episode_chunk",
                    episode.get("data/chunk_index", 0),
                ),
            )
        )
        file_idx = int(
            episode.get(
                f"videos/{video_key}/file_index",
                episode.get(
                    f"videos/{video_key}/episode_file",
                    episode.get("data/file_index", 0),
                ),
            )
        )
        template = str(self._info["video_path"])
        if "episode_index" in template:
            if "episode_index" not in episode:
                raise KeyError(
                    f"{self._root}: video_path template {template!r} is LeRobot v2.1 and needs "
                    "`episode_index`, but this episode record carries none. Supply it, or point "
                    "the member at a LeRobot v3.0 copy of the dataset."
                )
            episode_idx = int(episode["episode_index"])
            chunk_size = int(self._info.get("chunks_size", 1000) or 1000)
            chunk_idx = episode_idx // chunk_size
        else:
            episode_idx = file_idx
        rel = template.format(
            video_key=video_key,
            chunk_index=chunk_idx,
            file_index=file_idx,
            episode_chunk=chunk_idx,
            episode_file=file_idx,
            episode_index=episode_idx,
        )
        return self._root / rel

    def _load_norm_stats(self) -> dict[str, torch.Tensor]:
        if self._norm_stats is None:
            self._norm_stats = self.load_action_stats()
        return self._norm_stats

    def _build_result(
        self,
        *,
        mode: str,
        video: torch.Tensor,
        action: torch.Tensor,
        ai_caption: str,
        **extras: Any,
    ) -> dict[str, Any]:
        idle_frames = self._compute_idle_frames(action)
        # action_normalization=None -> use raw actions (no normalization), e.g. joint_pos.
        if self.action_normalization is None:
            normalized_action = action
        else:
            normalized_action = normalize_action(
                action, self.action_normalization, self._load_norm_stats()
            )
        formatted_video = (
            (video * 255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 0, 2, 3)
        )
        return {
            "ai_caption": ai_caption,
            "video": formatted_video,
            "action": normalized_action,
            "conditioning_fps": torch.tensor(self._fps, dtype=torch.long),
            "mode": mode,
            "domain_id": torch.tensor(self._domain_id, dtype=torch.long),
            "viewpoint": self._viewpoint,
            "idle_frames": torch.tensor(idle_frames, dtype=torch.long),
            **(
                {
                    "action_valid": torch.ones_like(
                        normalized_action, dtype=torch.float32
                    )
                }
                if getattr(self, "_emit_action_valid", False)
                else {}
            ),
            **extras,
        }

    @property
    def _rows(self) -> list[dict[str, Any]]:
        """Flat, index-sorted list of every frame dict, built lazily on first access.

        Only datasets that don't build their own compact index (bridge / agibot /
        robomind) touch this; for them it materializes once and caches. Datasets with
        a bespoke index (e.g. DROIDLeRobotDataset) never read it, so they skip the
        ~13 min / tens-of-GB construction entirely.
        """
        if self._rows_cache is None:
            cols = getattr(self, "_row_columns", None)
            if cols is not None:
                cols = tuple(str(c) for c in cols)
                if "index" not in cols:
                    raise ValueError(
                        f"{type(self).__name__}: _row_columns {cols} must include 'index', "
                        "which orders the rows"
                    )
            _cache_key = f"{type(self).__name__}.{self._domain_name}"
            _cache_extra = (
                f"{type(self).__name__}|src={index_cache.source_hash(type(self))}"
            )
            if cols is not None:
                _cache_key += ".cols-" + "-".join(cols)
                _cache_extra += "|columns=" + ",".join(cols)

            def _read(path: Path) -> list[dict[str, Any]]:
                if cols is None:
                    return pq.read_table(path).to_pylist()
                return pq.read_table(path, columns=list(cols)).to_pylist()

            def _build() -> list[dict[str, Any]]:
                paths = sorted((self._root / "data").glob("chunk-*/file-*.parquet"))
                if not paths:
                    paths = sorted(
                        (self._root / "data").glob("chunk-*/episode_*.parquet")
                    )
                if not paths:
                    raise FileNotFoundError(
                        f"{self._root}/data holds neither v3 `chunk-*/file-*.parquet` nor v2.1 "
                        "`chunk-*/episode_*.parquet`. Refusing to return an empty index."
                    )
                return sorted(
                    (row for path in paths for row in _read(path)),
                    key=lambda row: int(row["index"]),
                )

            self._rows_cache = index_cache.load_or_build(
                _cache_key,
                index_cache.fingerprint(self._root, extra=_cache_extra),
                _build,
            )
        return self._rows_cache

    @property
    def _window_starts(self) -> list[int]:
        """Row positions a whole window can start at, WITHIN ONE EPISODE."""
        if self._window_starts_cache is None:
            rows = self._rows
            need = self._chunk_length + 1
            valid: list[int] = []
            for i in range(max(0, len(rows) - need + 1)):
                if rows[i]["episode_index"] == rows[i + need - 1]["episode_index"]:
                    valid.append(i)
            self._window_starts_cache = valid[:: max(1, int(self._sample_stride))]
        return self._window_starts_cache

    def _start_row_index(self, idx: int) -> int:
        """The row a logical sample starts at."""
        return self._window_starts[int(idx)]

    def __len__(self) -> int:
        return len(self._window_starts)
