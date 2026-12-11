# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""AgiBot rows, one shard per task, each window from the reader's ``action_window``."""

from __future__ import annotations

import glob
import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import ShardRef
from ._common import datasets_module, empty_rows, episode_seed

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "agibot"

WINDOW_ROWS: int = 17
EPISODES_PER_SHARD: int = 3
WINDOWS_PER_EPISODE: int = 4

TARGET_FPS: float = 10.0

MAX_TASK_DEPTH: int = 4


def _member_module() -> Any:
    return datasets_module("agibot_aligned_dataset")


def _is_task_dir(directory: Path) -> bool:
    """Whether ``directory`` holds a task (``meta/info.json`` or ``data/``)."""
    return (directory / "meta" / "info.json").is_file() or (directory / "data").is_dir()


def discover_tasks(
    root: Path, tasks: Sequence[str] | None = None
) -> dict[str, list[Path]]:
    """``task name -> every copy of the task directory`` at or below ``root``."""
    root = Path(root)
    found: dict[str, list[Path]] = {}

    def walk(directory: Path, depth: int) -> None:
        if depth > MAX_TASK_DEPTH:
            return
        for child in sorted(directory.iterdir()):
            if not child.is_dir():
                continue
            if _is_task_dir(child):
                found.setdefault(child.name, []).append(child)
                continue
            walk(child, depth + 1)

    if _is_task_dir(root):
        found[root.name] = [root]
    else:
        walk(root, 0)
    if not found:
        raise FileNotFoundError(
            f"{root} holds no AgiBot task directory (with meta/info.json or data/) within "
            f"{MAX_TASK_DEPTH} levels"
        )
    if tasks:
        wanted = set(tasks)
        missing = wanted - set(found)
        if missing:
            raise FileNotFoundError(
                f"requested task(s) not under {root}: {sorted(missing)}"
            )
        found = {name: copies for name, copies in found.items() if name in wanted}
    return found


def _episode_parquets(copies: Sequence[Path]) -> list[str]:
    """Every episode parquet of one task across its copies, deduplicated by relative path."""
    seen: dict[str, str] = {}
    for copy in copies:
        for path in sorted(glob.glob(f"{copy}/data/chunk-*/episode_*.parquet")):
            seen.setdefault(str(Path(path).relative_to(copy)), path)
    return [seen[rel] for rel in sorted(seen)]


def _info_path(copies: Sequence[Path]) -> Path | None:
    """The first copy's ``meta/info.json``, or ``None``."""
    return next(
        (
            copy / "meta" / "info.json"
            for copy in copies
            if (copy / "meta" / "info.json").is_file()
        ),
        None,
    )


class AgibotRowSource:
    """Raw AgiBot rows, one shard per task."""

    member: str = MEMBER
    stride_mode: str = "dataset"

    def __init__(
        self,
        root: str,
        *,
        episodes_per_shard: int = EPISODES_PER_SHARD,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        seed: int = 0,
        tasks: Sequence[str] | None = None,
    ) -> None:
        self.root = str(root)
        self.episodes_per_shard = int(episodes_per_shard)
        self.windows_per_episode = int(windows_per_episode)
        self.seed = int(seed)
        self._tasks = tasks

    def declared_width(self) -> int:
        return int(_member_module().AGIBOT_ACTION_DIM)

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per task, all copies of it unioned."""
        for name, copies in sorted(
            discover_tasks(Path(self.root), self._tasks).items()
        ):
            paths = _episode_parquets(copies)
            info = _info_path(copies)
            if not paths or info is None:
                logger.warning(
                    "%s: %d episode parquet(s), info.json %s, across %s",
                    name,
                    len(paths),
                    "found" if info else "absent",
                    [str(c) for c in copies],
                )
            yield ShardRef(
                member=self.member,
                key=name,
                paths=tuple(paths),
                meta={
                    "task": name,
                    "copies": tuple(str(c) for c in copies),
                    "info_json": str(info) if info else "",
                },
            )

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one task."""
        width = self.declared_width()
        if not ref.paths:
            return empty_rows(width)
        copies = [
            Path(c)
            for c in ref.meta.get("copies", ())
            if (Path(c) / "meta" / "info.json").is_file()
            and (Path(c) / "data").is_dir()
        ]
        if not copies:
            logger.error(
                "%s: no copy holds both meta/info.json and data/; no rows", ref.key
            )
            return empty_rows(width)
        ds = _member_module().AgiBotAlignedDataset(
            str(copies[0]),
            fps=TARGET_FPS,
            chunk_length=WINDOW_ROWS - 1,
            action_normalization=None,
            emit_action_valid=True,
        )
        by_episode: dict[int, list[int]] = {}
        for idx, row_idx in enumerate(ds._window_starts):
            by_episode.setdefault(int(ds._rows[row_idx]["episode_index"]), []).append(
                idx
            )
        path_of = {
            int(Path(p).stem.split("_")[-1]): p
            for p in ref.paths
            if Path(p).is_relative_to(copies[0])
        }
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        for episode in sorted(by_episode)[: self.episodes_per_shard]:
            windows = by_episode[episode]
            rng = np.random.default_rng(
                episode_seed(self.seed, ref.key, path_of.get(episode, str(episode)))
            )
            for offset in rng.integers(0, len(windows), size=self.windows_per_episode):
                chunk, valid = ds.action_window(windows[int(offset)])
                values.append(np.asarray(chunk.numpy(), dtype=np.float32))
                valids.append(np.asarray(valid.numpy(), dtype=np.float32))
        if not values:
            return empty_rows(width)
        return np.concatenate(values), np.concatenate(valids)


def make_source(root: str, **kwargs: Any) -> AgibotRowSource:
    """The AgiBot row source over ``root`` (one task directory, or a parent of tasks)."""
    return AgibotRowSource(root, **kwargs)
