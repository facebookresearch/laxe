# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""LIBERO rows, one shard per data parquet, each window from the reader's ``action_window``."""

from __future__ import annotations

import glob
import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import ShardRef
from ._common import datasets_module, episode_seed, stack_rows

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "libero"

CHUNK_LENGTH: int = 16
WINDOWS_PER_EPISODE: int = 8

_DATA_GLOB: str = "data/chunk-*/file-*.parquet"


def _member_module() -> Any:
    return datasets_module("libero_aligned_dataset")


def discover_suites(bases: Sequence[str]) -> dict[str, str]:
    """``suite name -> suite directory``: each base, or each child of it, holding data parquets."""
    found: dict[str, str] = {}
    for base_str in bases:
        base = Path(base_str)
        if not base.is_dir():
            logger.warning(
                "%s: %s does not exist; its suites are missing", MEMBER, base
            )
            continue
        children = sorted(c for c in base.iterdir() if c.is_dir())
        for candidate in (base, *children):
            if not glob.glob(str(candidate / _DATA_GLOB)):
                continue
            if candidate.name in found:
                raise ValueError(
                    f"two directories resolve to the suite name {candidate.name!r} "
                    f"({found[candidate.name]} and {candidate})"
                )
            found[candidate.name] = str(candidate)
    if not found:
        raise FileNotFoundError(
            f"no LIBERO suite (a directory holding {_DATA_GLOB}) under {list(bases)}"
        )
    return found


def _file_rows(path: str) -> tuple[int, int, np.ndarray]:
    """``(lo, hi, episode_index)`` of one data parquet: its contiguous ``index`` run."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    table = pq.read_table(path, columns=["index", "episode_index"])
    index = table["index"].to_numpy().astype(np.int64)
    order = np.argsort(index, kind="stable")
    index = index[order]
    lo, hi = int(index[0]), int(index[-1]) + 1
    if hi - lo != index.size or not np.array_equal(
        index, np.arange(lo, hi, dtype=np.int64)
    ):
        raise ValueError(f"{path}: its index values are not one contiguous run")
    return lo, hi, table["episode_index"].to_numpy().astype(np.int64)[order]


class LiberoRowSource:
    """Raw LIBERO rows, one shard per data parquet."""

    member: str = MEMBER

    def __init__(
        self,
        root: str,
        *,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        episodes_per_shard: int | None = None,
        seed: int = 0,
        suites: Sequence[str] | None = None,
        split: str = "train",
        chunk_length: int = CHUNK_LENGTH,
        dataset_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.root = str(root)
        self.windows_per_episode = int(windows_per_episode)
        self.episodes_per_shard = (
            None if episodes_per_shard is None else int(episodes_per_shard)
        )
        self.seed = int(seed)
        self.split = str(split)
        self.chunk_length = int(chunk_length)
        self._suites_filter = None if suites is None else tuple(suites)
        self._dataset_kwargs: dict[str, Any] = dict(dataset_kwargs or {})
        if self._dataset_kwargs.get("action_normalization") is not None:
            raise ValueError(
                "row sources read raw rows; action_normalization must be None"
            )
        self._cached: tuple[str, Any] | None = None

    def declared_width(self) -> int:
        return int(_member_module().LIBERO_ACTION_DIM)

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per data parquet of every suite under the root."""
        found = discover_suites((self.root,))
        if self._suites_filter is not None:
            missing = set(self._suites_filter) - set(found)
            if missing:
                raise KeyError(
                    f"suite(s) {sorted(missing)} not under {self.root}; found {sorted(found)}"
                )
            found = {k: v for k, v in found.items() if k in self._suites_filter}
        for suite in sorted(found):
            suite_root = Path(found[suite])
            for path in sorted(glob.glob(str(suite_root / _DATA_GLOB))):
                rel = Path(path).relative_to(suite_root).as_posix()
                yield ShardRef(
                    member=self.member,
                    key=f"{suite}/{rel}",
                    paths=(path,),
                    meta={"suite": suite, "suite_dir": found[suite]},
                )

    def dataset(self, suite_dir: str) -> Any:
        """The reader over one suite, built as training builds it, emitting raw actions."""
        if self._cached is None or self._cached[0] != suite_dir:
            kwargs = {
                "chunk_length": self.chunk_length,
                "mode": "wam",
                "split": self.split,
                **self._dataset_kwargs,
                "action_normalization": None,
            }
            self._cached = (
                suite_dir,
                _member_module().LIBEROAlignedDataset(suite_dir, **kwargs),
            )
        return self._cached[1]

    def _episodes_of(self, ref: ShardRef) -> tuple[Any, list[int], int]:
        """``(reader, kept episodes starting in this file, episodes in the file)``."""
        ds = self.dataset(str(ref.meta["suite_dir"]))
        lo, hi, episode = _file_rows(ref.paths[0])
        if hi > len(ds._row_episode) or not np.array_equal(
            ds._row_episode[lo:hi], episode
        ):
            raise ValueError(
                f"{ref.key}: rows [{lo}, {hi}) of the reader carry other episodes than the file"
            )
        starts = np.asarray(ds._ep_starts, dtype=np.int64)
        mine = np.flatnonzero((starts >= lo) & (starts < hi)).tolist()
        return ds, mine, int(np.unique(episode).size)

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one data parquet."""
        ds, mine, n_file_episodes = self._episodes_of(ref)
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        short = used = capped = 0
        for k in mine:
            if self.episodes_per_shard is not None and used >= self.episodes_per_shard:
                break
            prev = int(ds._valid_cum[k - 1]) if k > 0 else 0
            n_offsets = int(ds._valid_cum[k]) - prev
            if n_offsets <= 0:
                short += 1
                continue
            used += 1
            episode_id = int(ds._ep_vals[k])
            rng = np.random.default_rng(episode_seed(self.seed, ref.key, episode_id))
            take = min(self.windows_per_episode, n_offsets)
            capped += self.windows_per_episode - take
            for offset in rng.choice(n_offsets, size=take, replace=False):
                chunk, valid = ds.action_window(prev + int(offset))
                values.append(chunk)
                valids.append(valid)
        dropped = len(mine) - used - short
        if short or dropped or capped or n_file_episodes != len(mine):
            logger.warning(
                "%s/%s: %d of %d file episodes kept by split=%r; %d shorter than one window, "
                "%d windows unavailable, %d dropped by episodes_per_shard=%s; %d contributed",
                MEMBER,
                ref.key,
                len(mine),
                n_file_episodes,
                self.split,
                short,
                capped,
                dropped,
                self.episodes_per_shard,
                used,
            )
        return stack_rows(values, valids, self.declared_width())


def make_source(root: str, **kwargs: Any) -> LiberoRowSource:
    """The LIBERO row source over ``root`` (one suite directory, or a parent of suites)."""
    return LiberoRowSource(root, **kwargs)
