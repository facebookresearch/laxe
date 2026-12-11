# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboMIND AgileX rows, one shard per repository, built by the reader's episode window function."""

from __future__ import annotations

import logging
from typing import Any, Iterable, Sequence

import numpy as np

from . import ShardRef
from ._common import datasets_module, episode_seed, stack_rows
from ._robomind import episode_bounds, episode_parquets, repo_copies

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "robomind_agilex"

MEMBER_DIR_NAMES: tuple[str, ...] = (
    "robomind_agliex_3rgb",
    "robomind_agilex_3rgb",
    "robomind_agilex",
)

WINDOW_ROWS: int = 17
WINDOWS_PER_EPISODE: int = 8


def _member_module() -> Any:
    return datasets_module("robomind_agilex_aligned_dataset")


def stream_columns() -> dict[str, str]:
    """``local key -> LeRobot column``, from the reader's own ``robomind_agilex_feature``."""
    mod = _member_module()
    return {
        f"{kind}_{stream}_{side}": mod.robomind_agilex_feature(
            feature_kind, stream, side
        )
        for kind, feature_kind in (
            ("state", "observation.states"),
            ("action", "actions"),
        )
        for stream in (mod._EE, mod._JOINT)
        for side in ("left", "right")
    }


def read_episodes(path: str) -> list[tuple[int, dict[str, np.ndarray]]]:
    """``[(episode_index, {local key: [n, 7]})]`` from one parquet."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    mod = _member_module()
    columns = stream_columns()
    table = pq.read_table(path, columns=[*columns.values(), "episode_index", "index"])
    order = np.argsort(
        np.asarray(table["index"].to_numpy(), dtype=np.int64), kind="stable"
    )
    values = {
        key: np.asarray(table[column].to_pylist(), dtype=np.float64)[order]
        for key, column in columns.items()
    }
    for key, array in values.items():
        width = int(mod.AGILEX_EE_DIM) if mod._EE in key else int(mod.AGILEX_JOINT_DIM)
        if array.ndim != 2 or array.shape[1] != width:
            raise ValueError(f"{path}: {key} is {array.shape}, expected (n, {width})")
    episode_index = np.asarray(table["episode_index"].to_numpy(), dtype=np.int64)[order]
    return [
        (int(episode_index[lo]), {key: array[lo:hi] for key, array in values.items()})
        for lo, hi in episode_bounds(episode_index)
    ]


class RoboMINDAgilexRowSource:
    """Raw RoboMIND AgileX rows, one shard per repository."""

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
        return int(_member_module().ROBOMIND_AGILEX_ACTION_DIM)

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
            for slot, episode in read_episodes(path):
                if (
                    self.episodes_per_shard is not None
                    and used >= self.episodes_per_shard
                ):
                    break
                highest = episode["state_end_effector_left"].shape[0] - self.window_rows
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
                    chunk, valid = mod.robomind_agilex_episode_window(
                        episode, int(offset), self.window_rows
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


def make_source(root: str, **kwargs: Any) -> RoboMINDAgilexRowSource:
    """The RoboMIND AgileX row source over ``root`` (one repository, or a collection of them)."""
    return RoboMINDAgilexRowSource(root, **kwargs)
