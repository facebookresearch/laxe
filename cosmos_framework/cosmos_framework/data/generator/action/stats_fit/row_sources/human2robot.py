# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Human2Robot rows, one shard per task, each window from the reader's ``action_window``."""

from __future__ import annotations

import logging
from typing import Any, Iterable, Sequence

import numpy as np

from . import ShardRef
from ._common import datasets_module, empty_rows, episode_seed, spread_indices

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "human2robot"

FPS: float = 15.0
CHUNK_LENGTH: int = 16

EPISODES_PER_SHARD: int = 3
WINDOWS_PER_EPISODE: int = 4


def _member_module() -> Any:
    return datasets_module("human2robot_aligned_dataset")


class Human2RobotRowSource:
    """Raw Human2Robot rows, one shard per task sentence."""

    member: str = MEMBER

    def __init__(
        self,
        root: str,
        *,
        episodes_per_shard: int = EPISODES_PER_SHARD,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        fps: float = FPS,
        chunk_length: int = CHUNK_LENGTH,
        seed: int = 0,
        tasks: Sequence[str] | None = None,
        sample_stride: int = 1,
    ) -> None:
        self.root = str(root)
        self.episodes_per_shard = int(episodes_per_shard)
        self.windows_per_episode = int(windows_per_episode)
        self.fps = float(fps)
        self.chunk_length = int(chunk_length)
        self.seed = int(seed)
        self._tasks_filter = None if tasks is None else set(tasks)
        self.sample_stride = int(sample_stride)
        self._dataset: Any | None = None

    def declared_width(self) -> int:
        mod = _member_module()
        declared = int(mod.H2R_ACTION_DIM)
        from_spec = int(sum(c.dim for c in mod.human2robot_aligned_components()))
        if declared != from_spec:
            raise RuntimeError(
                f"{self.member}: H2R_ACTION_DIM is {declared} "
                f"but the components sum to {from_spec}"
            )
        return declared

    def _dataset_once(self) -> Any:
        """The reader over the whole root, built once."""
        if self._dataset is None:
            self._dataset = _member_module().Human2RobotAlignedDataset(
                self.root,
                fps=self.fps,
                chunk_length=self.chunk_length,
                action_normalization=None,
                sample_stride=self.sample_stride,
            )
        return self._dataset

    def _episode_parquet(self, ds: Any, ep_idx: int) -> str:
        """Where one episode's rows live, through the root's ``data_path`` template."""
        row = ds._episodes[int(ep_idx)]
        rel = ds._info["data_path"].format(
            chunk_index=int(row["data/chunk_index"]),
            file_index=int(row["data/file_index"]),
        )
        return str(ds._root / rel)

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per task sentence of ``meta/tasks.parquet``."""
        ds = self._dataset_once()
        usable = {int(e) for e in ds._ep_index}
        by_task: dict[str, list[int]] = {t: [] for t in ds._tasks.values()}
        for ep_idx in sorted(usable):
            names = ds._episodes[ep_idx].get("tasks") or []
            text = str(names[0]) if len(names) else ""
            by_task.setdefault(text, []).append(ep_idx)
        orphans = sorted(set(by_task) - {str(t) for t in ds._tasks.values()})
        for text in orphans:
            logger.error(
                "%s: episodes %s name task %r, which meta/tasks.parquet does not contain; "
                "they form a shard with task index -1",
                self.member,
                by_task[text],
                text,
            )
        shards: list[tuple[int, str]] = [
            (int(i), str(ds._tasks[i])) for i in sorted(ds._tasks)
        ] + [(-1, text) for text in orphans]
        for task_index, text in shards:
            if self._tasks_filter is not None and text not in self._tasks_filter:
                continue
            episodes = by_task.get(text, [])
            if not episodes:
                logger.warning(
                    "%s: task %r has no usable episode under %s",
                    self.member,
                    text,
                    self.root,
                )
            yield ShardRef(
                member=self.member,
                key=f"{task_index:02d}:{text}",
                paths=tuple(self._episode_parquet(ds, e) for e in episodes),
                meta={
                    "task_index": int(task_index),
                    "task": text,
                    "episodes": tuple(int(e) for e in episodes),
                },
            )

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one task."""
        width = self.declared_width()
        episodes = [int(e) for e in ref.meta.get("episodes", ())]
        if not episodes:
            return empty_rows(width)
        ds = self._dataset_once()
        cum = np.asarray(ds._valid_cum, dtype=np.int64)
        prev = np.concatenate([[0], cum[:-1]])
        pos_of = {int(e): p for p, e in enumerate(ds._ep_index)}
        views = 2  # the reader serves each window twice: robot view at 2w, human view at 2w + 1
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        for i in spread_indices(len(episodes), self.episodes_per_shard):
            ep_idx = episodes[i]
            pos = pos_of[ep_idx]
            budget = int(cum[pos] - prev[pos])
            rng = np.random.default_rng(episode_seed(self.seed, ref.key, str(ep_idx)))
            for offset in rng.integers(0, budget, size=self.windows_per_episode):
                chunk, valid = ds.action_window(views * int(prev[pos] + offset))
                values.append(np.asarray(chunk.numpy(), dtype=np.float32))
                valids.append(np.asarray(valid.numpy(), dtype=np.float32))
        if not values:
            return empty_rows(width)
        return np.concatenate(values), np.concatenate(valids)


def make_source(root: str, **kwargs: Any) -> Human2RobotRowSource:
    """The Human2Robot row source over ``root``."""
    return Human2RobotRowSource(root, **kwargs)
