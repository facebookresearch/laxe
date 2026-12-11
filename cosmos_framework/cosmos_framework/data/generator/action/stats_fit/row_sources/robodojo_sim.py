# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboDojo sim rows, one shard per data parquet, read through the reader over the whole root."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import ShardRef
from ._common import (
    action_only,
    datasets_module,
    episode_seed,
    raw_reader,
    spread_then_rest,
    stack_rows,
)

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "robodojo_sim"

CHUNK_LENGTH: int = 16
TARGET_FPS: float = 25.0

EPISODES_PER_SHARD: int = 200
WINDOWS_PER_EPISODE: int = 4

TRAINING_KWARGS: dict[str, Any] = {
    "view_hw": (288, 384),
    "view_policy": "single_or_all",
    "p_single_view": 0.3,
    "match_encoder_views": True,
}

FALLBACK_DATA_GLOB: str = "data/chunk-*/file-*.parquet"


def _member_module() -> Any:
    return datasets_module("robodojo_sim_aligned_dataset")


def data_file_glob(root: str | Path) -> str:
    """The data-file glob, from the root's own ``meta/info.json`` ``data_path`` where present."""
    info_path = Path(root) / "meta" / "info.json"
    if not info_path.is_file():
        logger.warning(
            "%s: no meta/info.json; using %r", Path(root), FALLBACK_DATA_GLOB
        )
        return FALLBACK_DATA_GLOB
    template = str(json.loads(info_path.read_text()).get("data_path") or "")
    if not template:
        return FALLBACK_DATA_GLOB
    return re.sub(r"\{[^}]*\}", "*", template)


def read_shard_columns(path: str | Path) -> dict[str, np.ndarray]:
    """One data parquet's episode, frame, state and action columns, sorted by ``index``."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    mod = _member_module()
    table = pq.read_table(
        str(path),
        columns=[
            "index",
            "episode_index",
            "frame_index",
            mod._STATE_FEATURE,
            mod._ACTION_FEATURE,
        ],
    )
    order = np.argsort(table["index"].to_numpy().astype(np.int64), kind="stable")
    state = np.asarray(table[mod._STATE_FEATURE].to_pylist(), dtype=np.float32)
    action = np.asarray(table[mod._ACTION_FEATURE].to_pylist(), dtype=np.float32)
    for name, array in ((mod._STATE_FEATURE, state), (mod._ACTION_FEATURE, action)):
        if array.ndim != 2 or array.shape[1] != int(mod.RAW_DIM):
            raise ValueError(
                f"{path}: {name} is {array.shape[1:]} wide, not {int(mod.RAW_DIM)}; this is not "
                "the end-effector release"
            )
    episode = table["episode_index"].to_numpy().astype(np.int64)[order]
    if not np.all(np.diff(episode) >= 0):
        raise ValueError(
            f"{path}: episode_index is not non-decreasing after sorting by index"
        )
    return {
        "episode": episode,
        "frame": table["frame_index"].to_numpy().astype(np.int64)[order],
        "state": state[order],
        "action": action[order],
    }


def incomplete_episodes(episode: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """Per episode, whether this data file does not hold it whole."""
    _, starts, counts = np.unique(episode, return_index=True, return_counts=True)
    expected = np.arange(len(frame), dtype=np.int64) - np.repeat(starts, counts)
    return np.add.reduceat(frame != expected, starts) > 0


class RoboDojoSimRowSource:
    """Raw RoboDojo sim rows, one shard per data parquet."""

    member: str = MEMBER

    def __init__(
        self,
        root: str,
        *,
        episodes_per_shard: int = EPISODES_PER_SHARD,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        chunk_length: int = CHUNK_LENGTH,
        target_fps: float = TARGET_FPS,
        seed: int = 0,
        data_glob: str | None = None,
        dataset_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if chunk_length < 1:
            raise ValueError(f"chunk_length must be >= 1, got {chunk_length}")
        self.root = str(root)
        self.episodes_per_shard = int(episodes_per_shard)
        self.windows_per_episode = int(windows_per_episode)
        self.chunk_length = int(chunk_length)
        self.target_fps = float(target_fps)
        self.seed = int(seed)
        self._data_glob = data_glob
        self._dataset_kwargs: dict[str, Any] = {
            **TRAINING_KWARGS,
            **(dataset_kwargs or {}),
        }
        self._dataset: Any | None = None

    def declared_width(self) -> int:
        return int(_member_module().ROBODOJO_SIM_ACTION_DIM)

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per data parquet matched by the root's ``data_path``."""
        pattern = self._data_glob or data_file_glob(self.root)
        paths = sorted(str(p) for p in Path(self.root).glob(pattern))
        if not paths:
            raise FileNotFoundError(f"no data parquet matched {self.root}/{pattern}")
        for path in paths:
            yield ShardRef(
                member=self.member,
                key=str(Path(path).relative_to(self.root)),
                paths=(path,),
                meta={"glob": pattern},
            )

    def dataset(self) -> Any:
        """The reader over the whole root, built once."""
        if self._dataset is None:
            self._dataset = raw_reader(
                action_only(_member_module().RoboDojoSimAlignedDataset),
                self.root,
                fps=self.target_fps,
                chunk_length=self.chunk_length,
                **self._dataset_kwargs,
            )
        return self._dataset

    def window_indices(self, ref: ShardRef) -> list[int]:
        """The reader's flat window indices this data file contributes."""
        dataset = self.dataset()
        cols = read_shard_columns(ref.paths[0])
        vals, _, _ = np.unique(cols["episode"], return_index=True, return_counts=True)
        cut = incomplete_episodes(cols["episode"], cols["frame"])
        slots = {int(v): i for i, v in enumerate(np.asarray(dataset._ep_vals).tolist())}
        cum = np.asarray(dataset._valid_cum, dtype=np.int64)
        out: list[int] = []
        used = skipped_cut = skipped_reader = 0
        for pick in spread_then_rest(len(vals), self.episodes_per_shard):
            if used >= self.episodes_per_shard:
                break
            episode = int(vals[pick])
            slot = slots.get(episode)
            if cut[pick]:
                skipped_cut += 1
                continue
            base = int(cum[slot - 1]) if slot else 0
            if slot is None or int(cum[slot]) - base < 1:
                skipped_reader += 1
                continue
            used += 1
            rng = np.random.default_rng(episode_seed(self.seed, ref.key, episode))
            for offset in rng.integers(
                0, int(cum[slot]) - base, size=self.windows_per_episode
            ):
                out.append(base + int(offset))
        logger.info(
            "%s/%s: %d of %d episodes used (%d cut by the file boundary, %d without a reader "
            "window), %d windows",
            self.member,
            ref.key,
            used,
            len(vals),
            skipped_cut,
            skipped_reader,
            len(out),
        )
        return out

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one data parquet."""
        dataset = self.dataset()
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        for idx in self.window_indices(ref):
            action, valid = dataset.action_window(idx)
            values.append(np.asarray(action, dtype=np.float32))
            valids.append(np.asarray(valid, dtype=np.float32))
        return stack_rows(values, valids, self.declared_width())


def make_source(root: str, **kwargs: Any) -> RoboDojoSimRowSource:
    """The RoboDojo sim row source over ``root``."""
    return RoboDojoSimRowSource(root, **kwargs)
