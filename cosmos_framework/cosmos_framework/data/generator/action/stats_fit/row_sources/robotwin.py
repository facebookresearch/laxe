# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboTwin 2.0 rows, one shard per declared data parquet, read through the reader."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import ShardRef
from ._common import (
    action_only,
    datasets_module,
    episode_seed,
    raw_reader,
    spread_indices,
    stack_rows,
)

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "robotwin"

EPISODES_PER_SHARD: int = 64
WINDOWS_PER_EPISODE: int = 4

_EPISODE_META_COLUMNS: tuple[str, ...] = (
    "episode_index",
    "data/chunk_index",
    "data/file_index",
    "length",
)


def training_kwargs() -> dict[str, Any]:
    """The reader settings training uses for this member."""
    from cosmos_framework.data.generator.action.datasets.robotwin_lerobot_dataset import (  # noqa: PLC0415
        HELDOUT_TASKS,
    )
    from cosmos_framework.data.generator.action.robotwin_timing import (  # noqa: PLC0415
        ROBOTWIN_PHYSICAL_FPS,
    )

    return {
        "fps": 30.0,
        "label_fps": ROBOTWIN_PHYSICAL_FPS,
        "view_hw": (288, 384),
        "view_policy": "single_or_all",
        "p_single_view": 0.3,
        "match_encoder_views": True,
        "emit_action_valid": True,
        "archive_split": "clean",
        "exclude_tasks": list(HELDOUT_TASKS),
    }


def _member_module() -> Any:
    return datasets_module("robotwin_aligned_dataset")


class RobotwinRowSource:
    """Raw RoboTwin rows, one shard per declared ``data/`` parquet."""

    member: str = MEMBER

    def __init__(
        self,
        root: str,
        *,
        episodes_per_shard: int = EPISODES_PER_SHARD,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        seed: int = 0,
        dataset_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.root = str(root)
        self.episodes_per_shard = int(episodes_per_shard)
        self.windows_per_episode = int(windows_per_episode)
        self.seed = int(seed)
        self._dataset_kwargs: dict[str, Any] = {
            **training_kwargs(),
            **(dataset_kwargs or {}),
        }
        self._dataset: Any | None = None
        self._owner: dict[int, tuple[int, int, int]] | None = None

    def declared_width(self) -> int:
        return int(_member_module().ROBOTWIN_ACTION_DIM)

    def _info(self) -> dict[str, Any]:
        return json.loads((Path(self.root) / "meta" / "info.json").read_text())

    def _episode_owner(self) -> dict[int, tuple[int, int, int]]:
        """``episode_index -> (chunk, file, length)`` from ``meta/episodes``."""
        if self._owner is not None:
            return self._owner
        import pyarrow.parquet as pq  # noqa: PLC0415

        meta = sorted((Path(self.root) / "meta" / "episodes").rglob("*.parquet"))
        if not meta:
            raise FileNotFoundError(f"{self.root}/meta/episodes holds no parquet")
        owner: dict[int, tuple[int, int, int]] = {}
        for path in meta:
            table = pq.read_table(path, columns=list(_EPISODE_META_COLUMNS)).to_pydict()
            for episode, chunk, file_index, length in zip(
                table["episode_index"],
                table["data/chunk_index"],
                table["data/file_index"],
                table["length"],
            ):
                owner[int(episode)] = (int(chunk), int(file_index), int(length))
        self._owner = owner
        return owner

    def _declared_parts(self) -> dict[tuple[int, int], dict[str, Any]]:
        """``(chunk, file) -> {episodes, frames}`` declared by ``meta/episodes``."""
        parts: dict[tuple[int, int], dict[str, Any]] = {}
        for chunk, file_index, length in self._episode_owner().values():
            entry = parts.setdefault((chunk, file_index), {"episodes": 0, "frames": 0})
            entry["episodes"] += 1
            entry["frames"] += length
        return parts

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per declared data file, present on disk or not."""
        template = str(self._info()["data_path"])
        for (chunk, file_index), stats in sorted(self._declared_parts().items()):
            relative = template.format(chunk_index=chunk, file_index=file_index)
            path = Path(self.root) / relative
            if not path.is_file():
                logger.warning(
                    "%s: %s is declared by meta/episodes (%d episodes, %d frames) but is not on "
                    "disk; it is an empty shard",
                    MEMBER,
                    relative,
                    stats["episodes"],
                    stats["frames"],
                )
            yield ShardRef(
                member=self.member,
                key=f"chunk-{chunk:03d}/file-{file_index:03d}",
                paths=(str(path),) if path.is_file() else (),
                meta={
                    "chunk_index": chunk,
                    "file_index": file_index,
                    "declared_episodes": stats["episodes"],
                    "declared_frames": stats["frames"],
                    "present": path.is_file(),
                },
            )

    def dataset(self) -> Any:
        """The reader over the whole root, built once."""
        if self._dataset is None:
            self._dataset = raw_reader(
                action_only(_member_module().RoboTwinAlignedDataset),
                self.root,
                **self._dataset_kwargs,
            )
        return self._dataset

    def _shard_episodes(self, ref: ShardRef) -> list[int]:
        """The kept episodes this data file owns, in corpus order."""
        dataset = self.dataset()
        want = (int(ref.meta["chunk_index"]), int(ref.meta["file_index"]))
        owner = self._episode_owner()
        return [
            episode
            for episode in np.asarray(dataset._ep_vals).tolist()
            if owner.get(int(episode), (-1, -1, 0))[:2] == want
        ]

    def window_indices(self, ref: ShardRef) -> list[int]:
        """The reader's flat window indices this data file contributes."""
        if not ref.paths:
            return []
        dataset = self.dataset()
        episodes = self._shard_episodes(ref)
        if not episodes:
            logger.warning(
                "%s/%s: none of its %d declared episodes survives the reader's filters",
                MEMBER,
                ref.key,
                int(ref.meta["declared_episodes"]),
            )
            return []
        slots = {int(v): i for i, v in enumerate(np.asarray(dataset._ep_vals).tolist())}
        cum = np.asarray(dataset._valid_cum, dtype=np.int64)
        out: list[int] = []
        for position in spread_indices(len(episodes), self.episodes_per_shard):
            episode = int(episodes[position])
            slot = slots[episode]
            base = int(cum[slot - 1]) if slot else 0
            count = int(cum[slot]) - base
            if count < 1:
                continue
            rng = np.random.default_rng(episode_seed(self.seed, ref.key, episode))
            for offset in rng.integers(0, count, size=self.windows_per_episode):
                out.append(base + int(offset))
        return out

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one data file."""
        width = self.declared_width()
        dataset = self.dataset()
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        for idx in self.window_indices(ref):
            action, valid = dataset.action_window(idx)
            values.append(np.asarray(action, dtype=np.float32))
            valids.append(np.asarray(valid, dtype=np.float32))
        return stack_rows(values, valids, width)


def make_source(root: str, **kwargs: Any) -> RobotwinRowSource:
    """The RoboTwin row source over ``root``."""
    return RobotwinRowSource(root, **kwargs)
