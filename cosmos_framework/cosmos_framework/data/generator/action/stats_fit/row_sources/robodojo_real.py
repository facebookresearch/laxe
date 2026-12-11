# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboDojo real rows, one shard per ``<task>/<robot>`` group, read through the reader."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import ShardRef
from ._common import (
    datasets_module,
    episode_seed,
    raw_reader,
    spread_then_rest,
    stack_rows,
)

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "robodojo_real"

CHUNK_LENGTH: int = 16

EPISODES_PER_SHARD: int = 3
WINDOWS_PER_EPISODE: int = 4

TRAINING_KWARGS: dict[str, Any] = {
    "view_policy": "single_or_all",
    "p_single_view": 0.3,
}


def _member_module() -> Any:
    return datasets_module("robodojo_real_aligned_dataset")


class RoboDojoRealRowSource:
    """Raw RoboDojo real rows, one shard per ``<task>/<robot>`` group."""

    member: str = MEMBER

    def __init__(
        self,
        root: str,
        *,
        episodes_per_shard: int = EPISODES_PER_SHARD,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        chunk_length: int = CHUNK_LENGTH,
        seed: int = 0,
        tasks: Sequence[str] | None = None,
        robots: Sequence[str] | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if chunk_length < 1:
            raise ValueError(f"chunk_length must be >= 1, got {chunk_length}")
        self.root = str(root)
        self.episodes_per_shard = int(episodes_per_shard)
        self.windows_per_episode = int(windows_per_episode)
        self.chunk_length = int(chunk_length)
        self.seed = int(seed)
        self._tasks = tasks
        self._robots = robots
        self._dataset_kwargs: dict[str, Any] = {
            **TRAINING_KWARGS,
            **(dataset_kwargs or {}),
        }
        self._dataset: Any | None = None

    def declared_width(self) -> int:
        return int(_member_module().ROBODOJO_REAL_ACTION_DIM)

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per ``<task>/<robot>`` group, through the reader's own episode discovery."""
        groups: dict[tuple[str, str], list[str]] = {}
        for path in _member_module().discover_robodojo_real_episodes(
            self.root, tasks=self._tasks, robots=self._robots
        ):
            key = (Path(path).parents[2].name, Path(path).parents[1].name)
            groups.setdefault(key, []).append(str(path))
        for (task, robot), paths in sorted(groups.items()):
            yield ShardRef(
                member=self.member,
                key=f"{task}/{robot}",
                paths=tuple(sorted(paths)),
                meta={"task": task, "robot": robot},
            )

    def dataset(self) -> Any:
        """The reader over the whole root, built once."""
        if self._dataset is None:
            self._dataset = raw_reader(
                _member_module().RoboDojoRealAlignedDataset,
                self.root,
                chunk_length=self.chunk_length,
                tasks=self._tasks,
                robots=self._robots,
                **self._dataset_kwargs,
            )
        return self._dataset

    def window_indices(self, ref: ShardRef) -> list[int]:
        """The reader's flat window indices this group contributes."""
        dataset = self.dataset()
        if int(dataset._sample_stride) != 1:
            raise ValueError(
                "the row source addresses windows directly; sample_stride must be 1"
            )
        slots = {str(r.path): i for i, r in enumerate(dataset._refs)}
        cum = np.asarray(dataset._valid_cum, dtype=np.int64)
        out: list[int] = []
        used = skipped = 0
        for pick in spread_then_rest(len(ref.paths), self.episodes_per_shard):
            if used >= self.episodes_per_shard:
                break
            path = ref.paths[pick]
            slot = slots.get(str(path))
            if slot is None:
                skipped += 1
                continue
            base = int(cum[slot - 1]) if slot else 0
            used += 1
            rng = np.random.default_rng(episode_seed(self.seed, ref.key, path))
            for row0 in rng.integers(
                0, int(cum[slot]) - base, size=self.windows_per_episode
            ):
                out.append(base + int(row0))
        logger.info(
            "%s/%s: %d of %d episodes used (%d not indexed by the reader), %d windows",
            self.member,
            ref.key,
            used,
            len(ref.paths),
            skipped,
            len(out),
        )
        return out

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one ``<task>/<robot>`` group."""
        dataset = self.dataset()
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        for idx in self.window_indices(ref):
            action, valid = dataset.action_window(idx)
            values.append(np.asarray(action, dtype=np.float32))
            valids.append(np.asarray(valid, dtype=np.float32))
        return stack_rows(values, valids, self.declared_width())


def make_source(root: str, **kwargs: Any) -> RoboDojoRealRowSource:
    """The RoboDojo real row source over ``root``."""
    return RoboDojoRealRowSource(root, **kwargs)
