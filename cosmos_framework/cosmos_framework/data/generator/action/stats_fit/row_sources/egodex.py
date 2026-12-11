# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""EgoDex rows, one shard per LeRobot subset, each window from the reader's ``action_window``."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import ShardRef
from ._common import datasets_module, empty_rows, episode_seed, spread_indices

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "egodex"

FPS: float = 30.0
CHUNK_LENGTH: int = 16

EPISODES_PER_SHARD: int = 3
WINDOWS_PER_EPISODE: int = 4

SPLITS: tuple[str, ...] = ("train", "test", "all")


def _member_module() -> Any:
    return datasets_module("egodex_aligned_dataset")


class EgoDexRowSource:
    """Raw EgoDex rows, one shard per ``<split>/<task>`` subset."""

    member: str = MEMBER

    def __init__(
        self,
        root: str,
        *,
        ghost_mask_dir: str | None,
        split: str = "train",
        subsets: Sequence[str] | None = None,
        episodes_per_shard: int = EPISODES_PER_SHARD,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        fps: float = FPS,
        chunk_length: int = CHUNK_LENGTH,
        seed: int = 0,
        sample_stride: int = 1,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.root = str(root)
        self.split = split
        self._subsets = None if subsets is None else list(subsets)
        self.episodes_per_shard = int(episodes_per_shard)
        self.windows_per_episode = int(windows_per_episode)
        self.fps = float(fps)
        self.chunk_length = int(chunk_length)
        self.seed = int(seed)
        self.ghost_mask_dir = ghost_mask_dir
        self.sample_stride = int(sample_stride)
        if not ghost_mask_dir:
            logger.warning(
                "%s: no ghost-mask directory; frames with a lost hand enter the fit unmasked",
                MEMBER,
            )

    def declared_width(self) -> int:
        mod = _member_module()
        declared = int(mod.EGODEX_ACTION_DIM)
        from_spec = int(mod.egodex_aligned_action_dim())
        if declared != from_spec:
            raise RuntimeError(
                f"{self.member}: EGODEX_ACTION_DIM is {declared} but the components sum to "
                f"{from_spec}"
            )
        return declared

    def _discover_subsets(self) -> list[Any]:
        """The reader's own subset discovery, without building its index."""
        cls = _member_module().EgoDexAlignedDataset
        probe = object.__new__(cls)
        probe._root = Path(self.root)
        probe._fps = self.fps
        return list(cls._discover(probe, self.split, self._subsets))

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per LeRobot subset under the root."""
        for sub in self._discover_subsets():
            paths = tuple(
                str(p)
                for p in sorted(Path(sub.root).glob("data/chunk-*/file-*.parquet"))
            )
            if not paths:
                logger.warning(
                    "%s: no data/chunk-*/file-*.parquet under %s", sub.name, sub.root
                )
            yield ShardRef(
                member=self.member,
                key=sub.name,
                paths=paths,
                meta={
                    "subset": sub.name,
                    "split": sub.name.split("/", 1)[0],
                    "subset_root": str(sub.root),
                    "source_fps": float(sub.source_fps),
                },
            )

    def _dataset_for(self, ref: ShardRef) -> Any:
        """The reader over this subset only, emitting raw actions, with the ghost mask attached."""
        ds = _member_module().EgoDexAlignedDataset(
            self.root,
            subsets=[ref.key],
            split=self.split,
            fps=self.fps,
            chunk_length=self.chunk_length,
            action_normalization=None,
            sample_stride=self.sample_stride,
        )
        if self.ghost_mask_dir:
            attach = datasets_module("action_sft_dataset")._egodex_attach_ghost_mask
            attach(ds, self.ghost_mask_dir, split=str(ref.meta["split"]))
        return ds

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one subset."""
        width = self.declared_width()
        if not ref.paths:
            return empty_rows(width)
        ds = self._dataset_for(ref)
        cum = np.asarray(ds._valid_cum, dtype=np.int64)
        prev = np.concatenate([[0], cum[:-1]])
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        for pos in spread_indices(int(cum.shape[0]), self.episodes_per_shard):
            budget = int(cum[pos] - prev[pos])
            rng = np.random.default_rng(
                episode_seed(self.seed, ref.key, str(int(ds._ep_episode[pos])))
            )
            for offset in rng.integers(0, budget, size=self.windows_per_episode):
                chunk, valid = ds.action_window(int(prev[pos] + offset))
                values.append(np.asarray(chunk.numpy(), dtype=np.float32))
                valids.append(np.asarray(valid.numpy(), dtype=np.float32))
        if not values:
            return empty_rows(width)
        return np.concatenate(values), np.concatenate(valids)


def make_source(root: str, **kwargs: Any) -> EgoDexRowSource:
    """The EgoDex row source over ``root``; ``ghost_mask_dir`` is required."""
    return EgoDexRowSource(root, **kwargs)
