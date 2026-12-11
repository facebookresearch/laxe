# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""OXE Bridge rows, one shard per LeRobot part, each window from the reader's ``action_window``."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import ShardRef
from ._common import datasets_module, empty_rows, episode_seed, raw_reader, stack_rows

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "oxe_bridge"

WINDOWS_PER_EPISODE: int = 8
CHUNK_LENGTH: int = 16


def _member_module() -> Any:
    return datasets_module("oxe_bridge_aligned_dataset")


def _episode_parquets(part: Path) -> list[str]:
    return sorted(str(p) for p in part.glob("data/chunk-*/episode_*.parquet"))


def _declared_episodes(part: Path) -> int:
    """How many episodes the part's ``meta/episodes.jsonl`` declares."""
    path = part / "meta" / "episodes.jsonl"
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


class OxeBridgeRowSource:
    """Raw OXE Bridge rows, one shard per part."""

    member: str = MEMBER

    def __init__(
        self,
        root: str,
        *,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        episodes_per_shard: int | None = None,
        chunk_length: int = CHUNK_LENGTH,
        seed: int = 0,
        parts: Sequence[str] | None = None,
    ) -> None:
        self.root = str(root)
        self.windows_per_episode = int(windows_per_episode)
        self.episodes_per_shard = (
            None if episodes_per_shard is None else int(episodes_per_shard)
        )
        self.chunk_length = int(chunk_length)
        self.seed = int(seed)
        self._parts_filter = None if parts is None else tuple(parts)
        self._cached: tuple[str, Any] | None = None

    @property
    def window_rows(self) -> int:
        return self.chunk_length + 1

    def declared_width(self) -> int:
        return int(_member_module().oxe_bridge_aligned_dim())

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per part, through the reader's own part discovery."""
        mod = _member_module()
        for part in mod.discover_parts(
            Path(self.root), parts=list(self._parts_filter or []) or None
        ):
            paths = _episode_parquets(part)
            declared = _declared_episodes(part)
            if not paths:
                logger.warning(
                    "%s/%s: meta/episodes.jsonl declares %d episode(s) and the part holds no data "
                    "parquet",
                    MEMBER,
                    part.name,
                    declared,
                )
            yield ShardRef(
                member=self.member,
                key=part.name,
                paths=tuple(paths),
                meta={
                    "part_dir": str(part),
                    "declared_episodes": declared,
                    "data_episodes": len(paths),
                },
            )

    def dataset(self, part_dir: str) -> Any:
        """The reader over one discovered part directory, emitting raw actions."""
        resolved = Path(part_dir)
        if not resolved.is_dir():
            resolved = Path(self.root) / part_dir
        part_key = str(resolved)
        if self._cached is None or self._cached[0] != part_key:
            self._cached = (
                part_key,
                raw_reader(
                    _member_module().OxeBridgeAlignedDataset,
                    part_key,
                    chunk_length=self.chunk_length,
                ),
            )
        return self._cached[1]

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one part."""
        if not ref.paths:
            return empty_rows(self.declared_width())
        part_dir = str(ref.meta.get("part_dir") or ref.key)
        dataset = self.dataset(part_dir)
        cum = np.asarray(dataset._valid_cum, dtype=np.int64)
        counts = np.asarray(dataset._ep_counts, dtype=np.int64)
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        short = used = capped = 0
        for slot in range(counts.size):
            if self.episodes_per_shard is not None and used >= self.episodes_per_shard:
                break
            prev = int(cum[slot - 1]) if slot > 0 else 0
            n_offsets = int(cum[slot]) - prev
            if n_offsets <= 0:
                short += 1
                continue
            used += 1
            episode_id = int(dataset._ep_index[slot])
            rng = np.random.default_rng(episode_seed(self.seed, ref.key, episode_id))
            take = min(self.windows_per_episode, n_offsets)
            capped += self.windows_per_episode - take
            for offset in rng.choice(n_offsets, size=take, replace=False):
                action, valid = dataset.action_window(prev + int(offset))
                values.append(np.asarray(action, dtype=np.float32))
                valids.append(np.asarray(valid, dtype=np.float32))
        dropped = int(counts.size) - used - short
        if short or dropped or capped:
            logger.warning(
                "%s/%s: %d episode(s) shorter than %d rows, %d window(s) unavailable, "
                "%d episode(s) dropped by episodes_per_shard=%s; %d of %d episodes contributed",
                MEMBER,
                ref.key,
                short,
                self.window_rows,
                capped,
                dropped,
                self.episodes_per_shard,
                used,
                int(counts.size),
            )
        return stack_rows(values, valids, self.declared_width())


def make_source(root: str, **kwargs: Any) -> OxeBridgeRowSource:
    """The OXE Bridge row source over ``root``."""
    return OxeBridgeRowSource(root, **kwargs)
