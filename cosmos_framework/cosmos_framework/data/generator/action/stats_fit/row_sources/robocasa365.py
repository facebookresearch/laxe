# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboCasa365 rows, one shard per task, read through the reader over one data file at a time."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import ShardRef
from ._common import datasets_module, empty_rows, episode_seed, raw_reader

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "robocasa365"

CHUNK_LENGTH: int = 16
FPS: float = 20.0

EPISODES_PER_SHARD: int = 3
WINDOWS_PER_EPISODE: int = 4

DEFAULT_FILE_CACHE: int = 2


def _member_module() -> Any:
    return datasets_module("robocasa365_aligned_dataset")


@dataclass(frozen=True)
class EpisodeIndex:
    """Every episode of a root, keyed to the data parquet that holds it."""

    episode_id: np.ndarray
    task_index: np.ndarray
    length: np.ndarray
    first_row: np.ndarray
    chunk_index: np.ndarray
    file_index: np.ndarray
    tasks: dict[int, str]

    def valid_starts(self, chunk_length: int) -> np.ndarray:
        """Windows each episode can serve: ``max(0, length - chunk_length)``."""
        return np.maximum(0, self.length.astype(np.int64) - int(chunk_length))

    def file_key(self, slot: int) -> str:
        """``chunk-000/file-003`` for the data file holding episode ``slot``."""
        return f"chunk-{int(self.chunk_index[slot]):03d}/file-{int(self.file_index[slot]):03d}"


def _task_texts(root: str) -> dict[int, str]:
    """``task_index -> sentence`` from ``meta/tasks.parquet``."""
    import pandas as pd  # noqa: PLC0415

    frame = pd.read_parquet(Path(root) / "meta" / "tasks.parquet")
    texts = frame["task"] if "task" in frame.columns else frame.index
    return {int(idx): str(text) for text, idx in zip(texts, frame["task_index"])}


def _first_task(value: Any) -> str:
    """The episode's single instruction."""
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(
                f"{MEMBER}: an episode declares {len(value)} task sentences, not 1"
            )
        return str(value[0])
    return str(value)


def _check_index_contiguous(index: EpisodeIndex, last_row: np.ndarray) -> None:
    """Refuse an episode table whose row ranges are not a dense, ordered tiling of the corpus."""
    if not np.array_equal(last_row - index.first_row, index.length):
        raise ValueError(f"{MEMBER}: meta/episodes to-from does not equal length")
    if index.first_row.size > 1 and not np.array_equal(
        index.first_row[1:], last_row[:-1]
    ):
        raise ValueError(f"{MEMBER}: meta/episodes row ranges are not contiguous")
    if index.first_row.size and int(index.first_row[0]) != 0:
        raise ValueError(
            f"{MEMBER}: the first episode starts at row {int(index.first_row[0])}, not 0"
        )


def read_episode_index(root: str) -> EpisodeIndex:
    """The root's :class:`EpisodeIndex`, from ``meta/`` alone."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    paths = sorted(Path(root).glob("meta/episodes/chunk-*/file-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no meta/episodes parquet under {root}")
    cols = [
        "episode_index",
        "tasks",
        "length",
        "data/chunk_index",
        "data/file_index",
        "dataset_from_index",
        "dataset_to_index",
    ]
    parts = [pq.read_table(p, columns=cols).to_pydict() for p in paths]
    joined = {key: [v for part in parts for v in part[key]] for key in cols}
    texts = _task_texts(root)
    by_text = {text: index for index, text in texts.items()}
    order = np.argsort(
        np.asarray(joined["episode_index"], dtype=np.int64), kind="stable"
    )
    sentences = [_first_task(value) for value in joined["tasks"]]
    missing = sorted({s for s in sentences if s not in by_text})
    if missing:
        raise ValueError(
            f"{MEMBER}: {len(missing)} episode task sentences are absent from tasks.parquet "
            f"(e.g. {missing[:2]})"
        )
    index = EpisodeIndex(
        episode_id=np.asarray(joined["episode_index"], dtype=np.int64)[order],
        task_index=np.asarray([by_text[s] for s in sentences], dtype=np.int64)[order],
        length=np.asarray(joined["length"], dtype=np.int64)[order],
        first_row=np.asarray(joined["dataset_from_index"], dtype=np.int64)[order],
        chunk_index=np.asarray(joined["data/chunk_index"], dtype=np.int64)[order],
        file_index=np.asarray(joined["data/file_index"], dtype=np.int64)[order],
        tasks=texts,
    )
    _check_index_contiguous(
        index, np.asarray(joined["dataset_to_index"], dtype=np.int64)[order]
    )
    return index


class _ReaderView:
    """The reader over one data parquet of a root: ``meta/`` and that file, symlinked."""

    def __init__(
        self,
        root: str,
        key: str,
        *,
        chunk_length: int,
        fps: float,
        dataset_kwargs: dict[str, Any],
    ) -> None:
        self.key = key
        self.tmp = Path(tempfile.mkdtemp(prefix="rc365_reader_view_"))
        weakref.finalize(self, shutil.rmtree, str(self.tmp), True)
        meta = Path(root) / "meta"
        for dirpath, _dirs, files in os.walk(meta):
            for name in files:
                src = Path(dirpath) / name
                dst = self.tmp / "meta" / src.relative_to(meta)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(src)
        data = self.tmp / "data" / f"{key}.parquet"
        data.parent.mkdir(parents=True, exist_ok=True)
        data.symlink_to(Path(root) / "data" / f"{key}.parquet")
        self.dataset = raw_reader(
            _member_module().RoboCasa365AlignedDataset,
            str(self.tmp),
            chunk_length=chunk_length,
            fps=fps,
            **dataset_kwargs,
        )
        self._position = {int(v): k for k, v in enumerate(self.dataset._ep_vals)}

    def episode_block(self, episode_id: int) -> tuple[int, int] | None:
        """``(first flat index, window count)`` of a kept episode, or None if dropped."""
        k = self._position.get(int(episode_id))
        if k is None:
            return None
        cum = self.dataset._valid_cum
        prev = int(cum[k - 1]) if k > 0 else 0
        return prev, int(cum[k]) - prev

    def action_window(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        values, valid = self.dataset.action_window(int(idx))
        return values.numpy(), valid.numpy()


class RoboCasa365RowSource:
    """Raw RoboCasa365 rows, one shard per task."""

    member: str = MEMBER
    shard_by: str = "task"
    route: str = "reader"

    def __init__(
        self,
        root: str,
        *,
        episodes_per_shard: int = EPISODES_PER_SHARD,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        chunk_length: int = CHUNK_LENGTH,
        fps: float = FPS,
        seed: int = 0,
        file_cache: int = DEFAULT_FILE_CACHE,
        dataset_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.root = str(root)
        self.episodes_per_shard = int(episodes_per_shard)
        self.windows_per_episode = int(windows_per_episode)
        self.chunk_length = int(chunk_length)
        self.fps = float(fps)
        self.seed = int(seed)
        self.file_cache = max(1, int(file_cache))
        self._dataset_kwargs: dict[str, Any] = dict(dataset_kwargs or {})
        self._index: EpisodeIndex | None = None
        self._readers: dict[str, _ReaderView] = {}
        self._reader_order: list[str] = []

    def declared_width(self) -> int:
        from ..members import action_blocks  # noqa: PLC0415

        member = _member_module()
        spec_width = action_blocks(member.robocasa365_aligned_components())[-1][2]
        if int(member.ROBOCASA365_ACTION_DIM) != spec_width:
            raise ValueError(
                f"ROBOCASA365_ACTION_DIM is {member.ROBOCASA365_ACTION_DIM} but its action spec "
                f"spans {spec_width}"
            )
        return int(member.ROBOCASA365_ACTION_DIM)

    def index(self) -> EpisodeIndex:
        """The root's episode table, read once."""
        if self._index is None:
            self._index = read_episode_index(self.root)
        return self._index

    def reader_view(self, key: str) -> _ReaderView:
        """The :class:`_ReaderView` for one data file, through a small LRU."""
        cached = self._readers.get(key)
        if cached is not None:
            self._reader_order.remove(key)
            self._reader_order.append(key)
            return cached
        view = _ReaderView(
            self.root,
            key,
            chunk_length=self.chunk_length,
            fps=self.fps,
            dataset_kwargs=self._dataset_kwargs,
        )
        self._readers[key] = view
        self._reader_order.append(key)
        while len(self._reader_order) > self.file_cache:
            self._readers.pop(self._reader_order.pop(0), None)
        return view

    def _file_key_for_row(self, first_row: int) -> str:
        """The data parquet holding the global row ``first_row``."""
        index = self.index()
        slot = int(np.searchsorted(index.first_row, int(first_row), side="right")) - 1
        if slot < 0:
            raise ValueError(f"{MEMBER}: row {first_row} precedes every episode")
        return index.file_key(slot)

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per task index that has at least one episode."""
        index = self.index()
        starts = index.valid_starts(self.chunk_length)
        grouped: dict[str, list[tuple[int, int, int, int]]] = {}
        meta_for: dict[str, dict[str, Any]] = {}
        for slot in range(index.episode_id.size):
            task_index = int(index.task_index[slot])
            key = f"task-{task_index:05d}"
            grouped.setdefault(key, []).append(
                (
                    slot,
                    int(index.episode_id[slot]),
                    int(index.first_row[slot]),
                    int(starts[slot]),
                )
            )
            meta_for[key] = {
                "task_index": task_index,
                "task": index.tasks.get(task_index, ""),
            }
        if len(index.tasks) > len(grouped):
            logger.warning(
                "%s: tasks.parquet declares %d tasks and the root's episodes use %d",
                MEMBER,
                len(index.tasks),
                len(grouped),
            )
        for key in sorted(grouped):
            file_keys = sorted({index.file_key(slot) for slot, *_ in grouped[key]})
            data_paths = tuple(
                str(Path(self.root) / "data" / f"{fk}.parquet") for fk in file_keys
            )
            yield ShardRef(
                member=self.member,
                key=key,
                paths=data_paths,
                meta={**meta_for[key], "slots": grouped[key]},
            )

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one task, each window from the reader."""
        width = self.declared_width()
        slots: list[tuple[int, int, int, int]] = list(ref.meta.get("slots", ()))
        if not slots:
            return empty_rows(width)
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        used = dropped = 0
        for _slot, episode_id, first_row, valid_starts in slots:
            if used >= self.episodes_per_shard:
                break
            view = self.reader_view(self._file_key_for_row(first_row))
            block = view.episode_block(int(episode_id))
            if block is None:
                dropped += 1
                continue
            first, n_windows = block
            if n_windows != int(valid_starts):
                raise ValueError(
                    f"{MEMBER}/{ref.key}: episode {episode_id} has {n_windows} windows in the "
                    f"reader but {valid_starts} in meta/episodes"
                )
            if n_windows <= 0:
                continue
            used += 1
            rng = np.random.default_rng(
                episode_seed(self.seed, ref.key, int(episode_id))
            )
            for offset in rng.integers(0, n_windows, size=self.windows_per_episode):
                chunk, valid = view.action_window(first + int(offset))
                values.append(chunk)
                valids.append(valid)
        if dropped:
            logger.warning(
                "%s/%s: %d planned episode(s) are dropped by the reader's own filters",
                MEMBER,
                ref.key,
                dropped,
            )
        if not values:
            return empty_rows(width)
        return (
            np.concatenate(values).astype(np.float32),
            np.concatenate(valids).astype(np.float32),
        )


def make_source(root: str, **kwargs: Any) -> RoboCasa365RowSource:
    """The RoboCasa365 row source over ``root``."""
    return RoboCasa365RowSource(root, **kwargs)
