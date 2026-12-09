# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""InternData-A1 rows, one shard per part, each window from the reader's ``action_window``."""

from __future__ import annotations

import glob
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import ShardRef
from ._common import datasets_module, empty_rows, episode_seed

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "interna1"

WINDOW_ROWS: int = 17
EPISODES_PER_SHARD: int = 3
WINDOWS_PER_EPISODE: int = 4

TARGET_FPS: float = 30.0
DEFAULT_EMBODIMENTS: tuple[str, ...] = ("genie1", "lift2", "split_aloha", "franka")


def _member_module() -> Any:
    return datasets_module("interna1_aligned_dataset")


def _episode_parquets(part: Path) -> list[str]:
    """One part's episode parquets in index order, without the reader's known-corrupt episodes."""
    mod = _member_module()
    try:
        embodiment = mod.embodiment_from_path(part)
    except Exception:  # noqa: BLE001
        return sorted(glob.glob(f"{part}/data/chunk-*/episode_*.parquet"))
    corrupt = mod.corrupt_episode_indices(part, embodiment)
    out = []
    for path in sorted(glob.glob(f"{part}/data/chunk-*/episode_*.parquet")):
        match = re.search(r"episode_(\d+)\.parquet$", path)
        if match is not None and int(match.group(1)) in corrupt:
            continue
        out.append(path)
    if corrupt:
        logger.warning(
            "%s: dropping %d corrupt episode(s) %s",
            part.name,
            len(corrupt),
            sorted(corrupt),
        )
    return out


def _embodiment_for(ref: ShardRef, table: Any) -> tuple[Any, bool]:
    """``(embodiment, has_pose)``: named by the part's path, verified against the parquet schema."""
    mod = _member_module()
    declared = str(ref.meta.get("embodiment", ""))
    named = mod.EMBODIMENTS[declared] if declared else mod.embodiment_from_path(ref.key)
    columns = list(table.schema.names)
    joint_key = mod.joint_column(named, "states", named.filled_sides[0])
    if joint_key not in columns:
        raise ValueError(
            f"{ref.key}: no {joint_key!r} column to verify the embodiment against"
        )
    n_joints = int(np.asarray(table[joint_key].to_pylist()[0]).reshape(-1).shape[0])
    grip_key = mod.gripper_column(named, "states", named.filled_sides[0])
    gripper_high = (
        float(
            np.percentile(
                np.asarray(table[grip_key].to_pylist(), dtype=np.float64).reshape(-1),
                99.5,
            )
        )
        if grip_key in columns
        else None
    )
    embodiment = mod.resolve_embodiment(
        ref.key if not declared else Path(named.key),
        columns=columns,
        n_joints=n_joints,
        gripper_high=gripper_high,
        detect_units_from=ref.meta.get("part"),
    )
    has_pose = mod.release_has_pose(embodiment, columns)
    missing = mod.missing_columns(embodiment, columns, has_pose=has_pose)
    if missing:
        raise mod.explain_missing_columns(embodiment, missing, ref.key)
    return embodiment, has_pose


class Interna1RowSource:
    """Raw InternData-A1 rows, one shard per LeRobot part."""

    member: str = MEMBER

    def __init__(
        self,
        root: str,
        *,
        episodes_per_shard: int = EPISODES_PER_SHARD,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        target_fps: float = TARGET_FPS,
        seed: int = 0,
        parts: Sequence[str] | None = None,
        embodiments: Sequence[str] | None = DEFAULT_EMBODIMENTS,
    ) -> None:
        self.root = str(root)
        self.episodes_per_shard = int(episodes_per_shard)
        self.windows_per_episode = int(windows_per_episode)
        self.target_fps = float(target_fps)
        self.seed = int(seed)
        self._parts = parts
        self._embodiments = None if embodiments is None else tuple(embodiments)

    def declared_width(self) -> int:
        return int(_member_module().INTERNA1_ACTION_DIM)

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per eligible part, through the reader's own discovery and allowlist."""
        mod = _member_module()
        discovered = mod.discover_parts(
            Path(self.root), list(self._parts) if self._parts else None
        )
        if self._embodiments is not None:
            discovered = mod.select_embodiments(discovered, list(self._embodiments))
        for part in discovered:
            paths = _episode_parquets(part)
            if not paths:
                logger.warning("%s: no episode parquet under %s/data", part.name, part)
            info = part / "meta" / "info.json"
            fps = (
                float(json.loads(info.read_text()).get("fps", 0.0))
                if info.is_file()
                else 0.0
            )
            yield ShardRef(
                member=self.member,
                key=str(part.relative_to(self.root))
                if part != Path(self.root)
                else part.name,
                paths=tuple(paths),
                meta={"part": str(part), "source_fps": fps},
            )

    def _check_schema(self, ref: ShardRef, paths: Sequence[str]) -> tuple[Any, bool]:
        """``(embodiment, has_pose)``, refusing a part whose episodes disagree on pose columns."""
        import pyarrow.parquet as pq  # noqa: PLC0415

        shard_has_pose: bool | None = None
        embodiment = None
        for path in paths:
            embodiment, has_pose = _embodiment_for(ref, pq.read_table(path))
            if shard_has_pose is None:
                shard_has_pose = has_pose
            elif has_pose != shard_has_pose:
                raise ValueError(
                    f"{ref.key}: {path} {'carries' if has_pose else 'lacks'} the tcp pose columns "
                    "while an earlier episode of the same part "
                    f"{'lacks' if has_pose else 'carries'} them"
                )
        return embodiment, bool(shard_has_pose)

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one part."""
        width = self.declared_width()
        if not ref.paths:
            return empty_rows(width)
        self._check_schema(ref, ref.paths[: max(self.episodes_per_shard, 1)])
        ds = _member_module().Interna1AlignedDataset(
            str(ref.meta["part"]),
            fps=self.target_fps,
            chunk_length=WINDOW_ROWS - 1,
            action_normalization=None,
            embodiments=list(self._embodiments) if self._embodiments is not None else None,
        )
        cum = np.asarray(ds._valid_cum, dtype=np.int64)
        prev = np.concatenate([[0], cum[:-1]])
        slot_of = {int(e): s for s, e in enumerate(ds._ep_index)}
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        used = 0
        for path in ref.paths:
            if used >= self.episodes_per_shard:
                break
            match = re.search(r"episode_(\d+)\.parquet$", path)
            slot = slot_of.get(int(match.group(1))) if match else None
            if slot is None or int(cum[slot] - prev[slot]) <= 0:
                continue
            used += 1
            rng = np.random.default_rng(episode_seed(self.seed, ref.key, path))
            budget = int(cum[slot] - prev[slot])
            for offset in rng.integers(0, budget, size=self.windows_per_episode):
                chunk, valid = ds.action_window(int(prev[slot] + offset))
                values.append(np.asarray(chunk.numpy(), dtype=np.float32))
                valids.append(np.asarray(valid.numpy(), dtype=np.float32))
        if not values:
            return empty_rows(width)
        return np.concatenate(values), np.concatenate(valids)


def make_source(root: str, **kwargs: Any) -> Interna1RowSource:
    """The InternData-A1 row source over ``root``."""
    return Interna1RowSource(root, **kwargs)
