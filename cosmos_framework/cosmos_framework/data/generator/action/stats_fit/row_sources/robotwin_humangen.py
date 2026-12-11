# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""HumanGen ``robotwin_data`` rows, one shard per training task directory, read through the reader."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import ShardRef
from ._common import (
    action_only,
    datasets_module,
    empty_rows,
    episode_seed,
    raw_reader,
    spread_indices,
    stack_rows,
)

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "robotwin_humangen"

EPISODES_PER_SHARD: int = 16
WINDOWS_PER_EPISODE: int = 4
CHUNK_LENGTH: int = 16


def training_kwargs() -> dict[str, Any]:
    """The reader settings training uses for this member (both strides, view draw, 43/7 hold-out)."""
    from cosmos_framework.data.generator.action.datasets.robotwin_lerobot_dataset import (  # noqa: PLC0415
        HELDOUT_TASKS,
    )
    from cosmos_framework.data.generator.action.robotwin_timing import (  # noqa: PLC0415
        ROBOTWIN_PHYSICAL_FPS,
    )

    return {
        "fps": (50.0, 25.0),
        "label_fps": (ROBOTWIN_PHYSICAL_FPS, ROBOTWIN_PHYSICAL_FPS / 2),
        "view_policy": "single_or_all",
        "p_single_view": 0.3,
        "match_encoder_views": True,
        "exclude_tasks": list(HELDOUT_TASKS),
    }


def _member_module() -> Any:
    return datasets_module("robotwin_humangen_aligned_dataset")


def _episode_parquets(part: Path, info: dict[str, Any]) -> list[tuple[int, Path]]:
    """``(episode_index, path)`` for every episode declared in ``episodes.jsonl`` and present on disk."""
    mod = _member_module()
    chunks_size = int(info.get("chunks_size", 1000))
    template = str(info["data_path"])
    found: list[tuple[int, Path]] = []
    for episode in mod.read_jsonl(part / "meta" / "episodes.jsonl"):
        local = int(episode["episode_index"])
        path = part / template.format(
            episode_chunk=local // chunks_size, episode_index=local
        )
        if path.is_file():
            found.append((local, path))
    return found


class RobotwinHumangenRowSource:
    """Raw ``[N, 50]`` HumanGen ``robotwin_data`` rows, one shard per training task directory."""

    member: str = MEMBER

    def __init__(
        self,
        root: str,
        *,
        episodes_per_shard: int = EPISODES_PER_SHARD,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        chunk_length: int = CHUNK_LENGTH,
        seed: int = 0,
        parts: Sequence[str] | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.root = str(root)
        self.episodes_per_shard = int(episodes_per_shard)
        self.windows_per_episode = int(windows_per_episode)
        self.chunk_length = int(chunk_length)
        self.seed = int(seed)
        self._parts = list(parts) if parts else None
        self._dataset_kwargs: dict[str, Any] = {
            **training_kwargs(),
            **(dataset_kwargs or {}),
        }
        self._dataset: Any | None = None

    def declared_width(self) -> int:
        return int(_member_module().robotwin_humangen_aligned_dim())

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per non-held-out task directory under ``root``."""
        mod = _member_module()
        exclude_tasks = self._dataset_kwargs.get("exclude_tasks")
        for part in mod.discover_task_dirs(
            Path(self.root), self._parts, exclude_tasks=exclude_tasks
        ):
            info = json.loads((part / "meta" / "info.json").read_text())
            episodes = _episode_parquets(part, info)
            declared = int(info.get("total_episodes", 0))
            if not episodes:
                logger.warning(
                    "%s/%s: declares %d episodes and holds none on disk.",
                    MEMBER,
                    part.name,
                    declared,
                )
            yield ShardRef(
                member=self.member,
                key=part.name,
                paths=tuple(str(path) for _, path in episodes),
                meta={
                    "task_dir": str(part),
                    "part_dir": str(part),
                    "declared_episodes": declared,
                    "present_episodes": len(episodes),
                    "episode_indexes": tuple(index for index, _ in episodes),
                    "fps": float(info.get("fps", 0.0)),
                },
            )

    def dataset(self) -> Any:
        """The reader over all selected training task directories, built once."""
        if self._dataset is None:
            self._dataset = raw_reader(
                action_only(_member_module().RoboTwinHumanGenAlignedDataset),
                self.root,
                chunk_length=self.chunk_length,
                parts=self._parts,
                **self._dataset_kwargs,
            )
        return self._dataset

    def window_indices(self, ref: ShardRef) -> list[int]:
        """The reader's flat window indices this task directory contributes."""
        if not ref.paths:
            return []
        dataset = self.dataset()
        if int(dataset._sample_stride) != 1:
            raise ValueError(
                "the row source addresses windows directly; sample_stride must be 1"
            )
        names = [part.name for part in dataset._parts]
        if ref.key not in names:
            return []
        part = names.index(ref.key)
        slots = np.nonzero(np.asarray(dataset._ep_part) == part)[0].tolist()
        out: list[int] = []
        for position in spread_indices(len(slots), self.episodes_per_shard):
            slot = int(slots[position])
            episode = int(dataset._ep_index[slot])
            for v, stride in enumerate(dataset._frame_strides):
                cum = np.asarray(dataset._valid_cum_by_variant[v], dtype=np.int64)
                base = int(cum[slot - 1]) if slot else 0
                count = int(cum[slot]) - base
                if count < 1:
                    continue
                offset0 = int(dataset._variant_offsets[v]) + base
                rng = np.random.default_rng(
                    episode_seed(self.seed, ref.key, f"{episode}|s{stride}")
                )
                for offset in rng.integers(0, count, size=self.windows_per_episode):
                    out.append(offset0 + int(offset))
        return out

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw ``[N, 50]`` rows and ``action_valid`` for one task directory."""
        width = self.declared_width()
        dataset = self.dataset()
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        for idx in self.window_indices(ref):
            action, valid = dataset.action_window(idx)
            values.append(np.asarray(action, dtype=np.float32))
            valids.append(np.asarray(valid, dtype=np.float32))
        if not values:
            return empty_rows(width)
        return stack_rows(values, valids, width)


def make_source(root: str, **kwargs: Any) -> RobotwinHumangenRowSource:
    """The RoboTwin-HG row source over ``root``."""
    return RobotwinHumangenRowSource(root, **kwargs)
