# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboMIND UR5e rows, one shard per repository, built by the reader's episode window function."""

from __future__ import annotations

import logging
from typing import Any, Iterable, Sequence

import numpy as np

from . import ShardRef
from ._common import datasets_module, episode_seed, stack_rows
from ._robomind import episode_bounds, episode_parquets, repo_copies

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "robomind_ur"

MEMBER_DIR_NAMES: tuple[str, ...] = ("robomind_ur",)

WINDOW_ROWS: int = 17
WINDOWS_PER_EPISODE: int = 8


def _member_module() -> Any:
    return datasets_module("robomind_ur_aligned_dataset")


def read_episodes(path: str) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """``[(episode_index, commanded joints, frame-0 measured joints)]`` from one parquet."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    mod = _member_module()
    column = mod._ACTION_JOINT_FEATURE
    state_column = mod._STATE_JOINT_FEATURE
    table = pq.read_table(
        path, columns=[column, state_column, "episode_index", "index"]
    )
    order = np.argsort(
        np.asarray(table["index"].to_numpy(), dtype=np.int64), kind="stable"
    )
    joint = np.asarray(table[column].to_pylist(), dtype=np.float64)[order]
    state = np.asarray(table[state_column].to_pylist(), dtype=np.float64)[order]
    episode_index = np.asarray(table["episode_index"].to_numpy(), dtype=np.int64)[order]
    if joint.ndim != 2 or joint.shape[1] != int(mod.ROBOMIND_UR_NATIVE_DIM):
        raise ValueError(
            f"{path}: {column} is {joint.shape}, expected (n, {int(mod.ROBOMIND_UR_NATIVE_DIM)})"
        )
    return [
        (int(episode_index[lo]), joint[lo:hi], state[lo])
        for lo, hi in episode_bounds(episode_index)
    ]


class RoboMINDURRowSource:
    """Raw RoboMIND UR rows, one shard per repository."""

    member: str = MEMBER

    def __init__(
        self,
        root: str,
        *,
        episodes_per_shard: int | None = None,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        window_rows: int = WINDOW_ROWS,
        seed: int = 0,
        repos: Sequence[str] | None = None,
    ) -> None:
        if windows_per_episode < 1 or window_rows < 2:
            raise ValueError(
                "windows_per_episode must be >= 1 and window_rows >= 2; "
                f"got {windows_per_episode}, {window_rows}"
            )
        self.root = str(root)
        self.episodes_per_shard = (
            None if episodes_per_shard is None else int(episodes_per_shard)
        )
        self.windows_per_episode = int(windows_per_episode)
        self.window_rows = int(window_rows)
        self.seed = int(seed)
        self._repos = None if repos is None else tuple(repos)

    def declared_width(self) -> int:
        return int(_member_module().ROBOMIND_UR_ACTION_DIM)

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per repository, all copies of it unioned."""
        found = repo_copies(self.root, MEMBER_DIR_NAMES)
        if self._repos is not None:
            missing = sorted(set(self._repos) - set(found))
            if missing:
                raise KeyError(f"no such repository under {self.root}: {missing}")
            found = {name: found[name] for name in self._repos}
        for name, copies in found.items():
            paths = episode_parquets(copies)
            if not paths:
                logger.warning(
                    "%s: no data parquet under %s", name, [str(c) for c in copies]
                )
            yield ShardRef(
                member=self.member,
                key=name,
                paths=tuple(paths),
                meta={"copies": tuple(str(c) for c in copies)},
            )

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one repository."""
        mod = _member_module()
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        used = short = 0
        for path in ref.paths:
            if self.episodes_per_shard is not None and used >= self.episodes_per_shard:
                break
            for slot, joint, measured0 in read_episodes(path):
                if (
                    self.episodes_per_shard is not None
                    and used >= self.episodes_per_shard
                ):
                    break
                highest = joint.shape[0] - self.window_rows
                if highest < 0:
                    short += 1
                    continue
                used += 1
                rng = np.random.default_rng(
                    episode_seed(self.seed, ref.key, path, slot)
                )
                for offset in rng.integers(
                    0, highest + 1, size=self.windows_per_episode
                ):
                    chunk, valid = mod.robomind_ur_episode_window(
                        joint, measured0, int(offset), self.window_rows
                    )
                    values.append(chunk)
                    valids.append(valid)
        if short:
            logger.info(
                "%s: %d episode(s) shorter than the %d-row window",
                ref.key,
                short,
                self.window_rows,
            )
        return stack_rows(values, valids, self.declared_width())


def make_source(root: str, **kwargs: Any) -> RoboMINDURRowSource:
    """The RoboMIND UR row source over ``root`` (one repository, or a collection of them)."""
    return RoboMINDURRowSource(root, **kwargs)
