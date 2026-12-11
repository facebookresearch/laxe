# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""DROID rows, read from the data parquets and built by the reader's window function."""

from __future__ import annotations

import glob
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import ShardRef
from ._common import datasets_module, empty_rows, episode_seed

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "droid"

CHUNK_LENGTH: int = 16
TARGET_FPS: float = 15.0
SPLIT_SEED: int = 42
SPLIT_VAL_RATIO: float = 0.03

EPISODES_PER_SHARD: int = 3
WINDOWS_PER_EPISODE: int = 4

CARTESIAN_ACTION_FEATURE: str = "action.cartesian_position"


def _member_module() -> Any:
    return datasets_module("droid_aligned_dataset")


def _feature_names() -> dict[str, str]:
    """The parquet columns one DROID window is built from."""
    member = _member_module()
    if member._CARTESIAN_ACTION_FEATURE != CARTESIAN_ACTION_FEATURE:
        raise ValueError(
            "the reader's commanded-cartesian column is "
            f"{member._CARTESIAN_ACTION_FEATURE!r}, not {CARTESIAN_ACTION_FEATURE!r}"
        )
    return {
        "state_cart": member.STATE_FEATURE,
        "action_grip": member.GRIP_CMD_FEATURE,
        "action_joint": member._JOINT_ACTION_FEATURE,
        "state_joint": member._JOINT_STATE_FEATURE,
        "state_grip": member._GRIPPER_STATE_FEATURE,
        "action_cart": CARTESIAN_ACTION_FEATURE,
    }


def _read_columns(path: str, columns: Sequence[str]) -> dict[str, np.ndarray]:
    """``column -> values``: float columns as float32, the index columns as int64."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    extra = ["episode_index", "frame_index"]
    table = pq.read_table(path, columns=[*columns, *extra])

    def read(key: str, dtype: Any) -> np.ndarray:
        values = table[key].to_numpy(zero_copy_only=False)
        if values.dtype == object:
            return np.stack([np.asarray(v, dtype=dtype) for v in values])
        return np.asarray(values, dtype=dtype)

    out = {key: read(key, np.float32) for key in columns}
    for key in extra:
        out[key] = read(key, np.int64)
    return out


def _assert_episode_lands(
    data: dict[str, np.ndarray], key: str, episode_id: int, start: int, stop: int
) -> None:
    """Refuse a within-file episode span that the parquet's own index columns do not confirm."""
    rows = data["episode_index"].shape[0]
    if not 0 <= start < stop <= rows:
        raise ValueError(
            f"{key}: episode {episode_id} maps to rows [{start}, {stop}) but the parquet has {rows}"
        )
    got_ep = int(data["episode_index"][start])
    got_frame = int(data["frame_index"][start])
    if got_ep != episode_id or got_frame != 0:
        raise ValueError(
            f"{key}: row {start} should be frame 0 of episode {episode_id}, but the parquet "
            f"says episode {got_ep} frame {got_frame}"
        )


def _lerobot_sample(
    data: dict[str, np.ndarray],
    names: dict[str, str],
    row: int,
    lo: int,
    hi: int,
    chunk_length: int,
) -> dict[str, np.ndarray]:
    """The loader's sample dict for the window starting at local ``row`` of episode ``[lo, hi)``."""
    obs = np.clip(np.arange(row, row + chunk_length + 1), lo, hi - 1)
    cmd = obs[:chunk_length]
    sample = {
        names[k]: data[names[k]][obs]
        for k in ("state_cart", "state_joint", "state_grip")
    }
    sample.update(
        {
            names[k]: data[names[k]][cmd]
            for k in ("action_grip", "action_joint", "action_cart")
        }
    )
    return sample


class DroidRowSource:
    """Raw DROID rows, one shard per data parquet of each selected split."""

    member: str = MEMBER

    def __init__(
        self,
        root: str,
        *,
        episodes_per_shard: int = EPISODES_PER_SHARD,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        chunk_length: int = CHUNK_LENGTH,
        target_fps: float = TARGET_FPS,
        split: str = "train",
        split_seed: int = SPLIT_SEED,
        split_val_ratio: float = SPLIT_VAL_RATIO,
        use_success_only: bool = True,
        seed: int = 0,
    ) -> None:
        if split not in ("train", "val", "full"):
            raise ValueError(f"split must be train/val/full, got {split!r}")
        self.root = str(root)
        self.episodes_per_shard = int(episodes_per_shard)
        self.windows_per_episode = int(windows_per_episode)
        self.chunk_length = int(chunk_length)
        self.target_fps = float(target_fps)
        self.split = split
        self.split_seed = int(split_seed)
        self.split_val_ratio = float(split_val_ratio)
        self.use_success_only = bool(use_success_only)
        self.seed = int(seed)
        self._latch_cache: dict[str, Any] = {}
        self._data: tuple[str, dict[str, np.ndarray]] | None = None

    def declared_width(self) -> int:
        from ..members import action_blocks  # noqa: PLC0415

        member = _member_module()
        spec_width = action_blocks(member.droid_aligned_components())[-1][2]
        if int(member.DROID_ACTION_DIM) != spec_width:
            raise ValueError(
                f"DROID_ACTION_DIM is {member.DROID_ACTION_DIM} but its action spec spans {spec_width}"
            )
        return int(member.DROID_ACTION_DIM)

    def _split_roots(self) -> list[str]:
        """The split subdirectories, after the success-only filter."""
        roots = list(_member_module().LEROBOT_ROOTS)
        if self.use_success_only:
            roots = [r for r in roots if r.split("/", 1)[0] == "success"]
        return list(roots)

    def _episode_table(self, base: Path) -> dict[str, list[Any]]:
        """One split's ``meta/episodes`` columns, concatenated over its chunk files."""
        import pyarrow.parquet as pq  # noqa: PLC0415

        columns = [
            "episode_index",
            "length",
            "data/chunk_index",
            "data/file_index",
            "dataset_from_index",
            "dataset_to_index",
        ]
        paths = sorted(glob.glob(f"{base}/meta/episodes/chunk-*/file-*.parquet"))
        if not paths:
            raise FileNotFoundError(f"{base}: no meta/episodes/chunk-*/file-*.parquet")
        out: dict[str, list[Any]] = {key: [] for key in columns}
        for path in paths:
            block = pq.read_table(path, columns=columns).to_pydict()
            for key in columns:
                out[key].extend(block[key])
        order = [int(v) for v in out["episode_index"]]
        if order != list(range(len(order))):
            raise ValueError(
                f"{base}: meta/episodes is not in episode order (first mismatch at "
                f"{next(i for i, v in enumerate(order) if i != v)})"
            )
        return out

    def _file_offsets(self, table: dict[str, list[Any]]) -> dict[tuple[int, int], int]:
        """``(chunk, file) -> the global row index of the data file's first row``."""
        offsets: dict[tuple[int, int], int] = {}
        for chunk, file_index, start in zip(
            table["data/chunk_index"],
            table["data/file_index"],
            table["dataset_from_index"],
        ):
            key = (int(chunk), int(file_index))
            offsets[key] = min(offsets.get(key, int(start)), int(start))
        return offsets

    def _selected_episodes(self, base: Path, table: dict[str, list[Any]]) -> list[int]:
        """The episode ids the split keeps, through the loader's own split function."""
        cosmos = datasets_module("cosmos3_action_lerobot")
        info = json.loads((base / "meta" / "info.json").read_text())
        ids = cosmos.split_episode_ids(
            total_episodes=int(info["total_episodes"]),
            seed=self.split_seed,
            val_ratio=self.split_val_ratio,
            split=self.split,
        )
        known = len(table["episode_index"])
        missing = [i for i in ids if i >= known]
        if missing:
            raise ValueError(
                f"{base}: info.json declares {info['total_episodes']} episodes but meta/episodes "
                f"holds {known}; {len(missing)} selected ids are unreachable"
            )
        return sorted(int(i) for i in ids)

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per data parquet named by a split's episode table, present on disk or not."""
        for sub in self._split_roots():
            base = Path(self.root) / sub if sub else Path(self.root)
            if not (base / "meta" / "info.json").is_file():
                logger.warning(
                    "%s: split %r is not under %s; its episodes are absent",
                    MEMBER,
                    sub or ".",
                    self.root,
                )
                yield ShardRef(
                    member=self.member,
                    key=f"{sub or '.'}/NOT-PRESENT",
                    paths=(),
                    meta={"split_root": sub, "reason": "no meta/info.json"},
                )
                continue
            info = json.loads((base / "meta" / "info.json").read_text())
            table = self._episode_table(base)
            offsets = self._file_offsets(table)
            keep = set(self._selected_episodes(base, table))
            cosmos = datasets_module("cosmos3_action_lerobot")
            ep_spans, _, _ = cosmos.build_episode_spans(
                table, sorted(keep), self.chunk_length, sample_stride=1
            )
            spans: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {
                key: [] for key in offsets
            }
            for episode_id, start, valid_len in ep_spans:
                key = (
                    int(table["data/chunk_index"][episode_id]),
                    int(table["data/file_index"][episode_id]),
                )
                base_row = offsets[key]
                stop = int(table["dataset_to_index"][episode_id])
                spans[key].append(
                    (
                        int(episode_id),
                        int(start) - base_row,
                        stop - base_row,
                        int(valid_len),
                    )
                )
            for chunk, file_index in sorted(spans):
                rel = str(info["data_path"]).format(
                    chunk_index=chunk, file_index=file_index
                )
                path = base / rel
                key = f"{sub or '.'}/chunk-{chunk:03d}/file-{file_index:03d}"
                if not path.is_file():
                    logger.warning(
                        "%s/%s: the episode table names %s but it is not on disk; "
                        "%d episodes are unreadable",
                        MEMBER,
                        key,
                        path,
                        len(spans[(chunk, file_index)]),
                    )
                yield ShardRef(
                    member=self.member,
                    key=key,
                    paths=(str(path),) if path.is_file() else (),
                    meta={
                        "split_root": sub,
                        "fps": float(info["fps"]),
                        "spans": spans[(chunk, file_index)],
                    },
                )

    def _row_stride(self, source_fps: float, key: str) -> int:
        """Rows per window step; only 1 is supported."""
        if not source_fps:
            raise ValueError(f"{key}: meta/info.json declares no fps")
        ratio = source_fps / self.target_fps
        stride = int(round(ratio))
        if stride < 1 or abs(ratio - stride) > 1e-6:
            raise ValueError(
                f"{key}: fps {source_fps} / {self.target_fps} = {ratio:.6f} "
                "is not a positive integer"
            )
        if stride != 1:
            raise NotImplementedError(
                f"{key}: source {source_fps} fps against target {self.target_fps} needs stride "
                f"{stride}; the episode spans assume stride 1"
            )
        return stride

    def _intent_fn(
        self,
        data: dict[str, np.ndarray],
        lo: int,
        hi: int,
        row: int,
        key: str,
        episode_id: int,
    ) -> Any:
        """``analogue gripper -> ch 19`` for one window: the reader's latched gripper intent."""
        member = _member_module()
        cache = self._latch_cache
        if cache.get("key") != (key, episode_id):
            cols = {
                member.FRAME_INDEX_FEATURE: data["frame_index"][lo:hi],
                member.EPISODE_INDEX_FEATURE: data["episode_index"][lo:hi],
                member.GRIP_VEL_FEATURE: data[member.GRIP_VEL_FEATURE][lo:hi],
                member.GRIP_CMD_FEATURE: data[member.GRIP_CMD_FEATURE][lo:hi],
                member.GRIP_STATE_FEATURE: data[member.GRIP_STATE_FEATURE][lo:hi],
            }
            cache["key"] = (key, episode_id)
            cache["entry"] = member.episode_latch(
                cols, f"{key} episode {episode_id}", expected_length=hi - lo
            )
        entry = cache["entry"]
        chunk = self.chunk_length
        return lambda _analogue: member.grip_intent_window(entry, row - lo, chunk)

    def _window_at(
        self,
        data: dict[str, np.ndarray],
        names: dict[str, str],
        lo: int,
        hi: int,
        row: int,
        key: str,
        episode_id: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``([T, 66], [T, 66])`` for the window at local ``row``: the reader's window function."""
        member = _member_module()
        anchor_pose, anchor_joint = member.droid_aligned_episode_anchor(
            {
                names["state_cart"]: data[names["state_cart"]][lo],
                names["state_joint"]: data[names["state_joint"]][lo],
            },
            names["state_cart"],
        )
        return member.droid_aligned_sample_action(
            _lerobot_sample(data, names, row, lo, hi, self.chunk_length),
            state_feature=names["state_cart"],
            action_feature=names["action_grip"],
            chunk_length=self.chunk_length,
            anchor_pose=anchor_pose,
            anchor_joint=anchor_joint,
            grip_intent=self._intent_fn(data, lo, hi, row, key, episode_id),
        )

    def _shard_data(
        self, ref: ShardRef
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        """The shard's columns, read once and kept until another shard is asked for."""
        names = _feature_names()
        if self._data is not None and self._data[0] == ref.key:
            return self._data[1], names
        self._row_stride(float(ref.meta["fps"]), ref.key)
        columns = set(names.values())
        columns.add(_member_module().GRIP_VEL_FEATURE)
        self._latch_cache = {}
        data = _read_columns(ref.paths[0], sorted(columns))
        self._data = (ref.key, data)
        return data, names

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one data parquet."""
        width = self.declared_width()
        spans: list[tuple[int, int, int, int]] = list(ref.meta.get("spans", ()))
        if not ref.paths or not spans:
            return empty_rows(width)
        data, names = self._shard_data(ref)
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        used = 0
        for episode_id, start, stop, valid_len in spans:
            if used >= self.episodes_per_shard:
                break
            _assert_episode_lands(data, ref.key, episode_id, start, stop)
            used += 1
            rng = np.random.default_rng(
                episode_seed(self.seed, ref.key, int(episode_id))
            )
            for offset in rng.integers(0, valid_len, size=self.windows_per_episode):
                chunk, valid = self._window_at(
                    data,
                    names,
                    start,
                    stop,
                    start + int(offset),
                    ref.key,
                    int(episode_id),
                )
                values.append(chunk)
                valids.append(valid)
        if not values:
            return empty_rows(width)
        return (
            np.concatenate(values).astype(np.float32),
            np.concatenate(valids).astype(np.float32),
        )


def make_source(root: str, **kwargs: Any) -> DroidRowSource:
    """The DROID row source over ``root``."""
    return DroidRowSource(root, **kwargs)
