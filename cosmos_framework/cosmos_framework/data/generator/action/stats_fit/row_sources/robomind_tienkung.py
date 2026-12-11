# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboMIND TienKung rows, one shard per repository, from the reader's episode window function."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import ShardRef
from ._common import datasets_module, episode_seed, stack_rows
from ._robomind import copy_parquets, iter_episodes, load_info, part_copies

logger: logging.Logger = logging.getLogger(__name__)

MEMBER: str = "robomind_tienkung"

COLLECTION_SUBDIR: str = "robomind_tienkung_gello_1rgb"

CHUNK_LENGTH: int = 16
WINDOW_ROWS: int = CHUNK_LENGTH + 1

EPISODES_PER_SHARD: int | None = 3
WINDOWS_PER_EPISODE: int = 4

CAMERA_KEYS: frozenset[str] = frozenset({"observation.images.camera_top"})

EXPECTED_FPS: float = 30.0


def _member_module() -> Any:
    return datasets_module("robomind_tienkung_aligned_dataset")


def _columns() -> tuple[str, str]:
    """``(joint state, joint command)`` column names, from the reader."""
    mod = _member_module()
    return (mod._STATE_FEATURE, mod._ACTION_FEATURE)


def _schema_verdict(info: dict[str, Any]) -> str | None:
    """``None`` if the repository is a TienKung one, else why not."""
    features = info.get("features", {})
    mod = _member_module()
    for name in _columns():
        got = features.get(name)
        if got is None:
            return f"no {name!r} feature"
        if list(got.get("shape", ())) != [mod._RAW_WIDTH]:
            return f"{name} has shape {got.get('shape')}, expected [{mod._RAW_WIDTH}]"
    cameras = {k for k in features if k.startswith("observation.images.")}
    if cameras != set(CAMERA_KEYS):
        return f"cameras {sorted(cameras)} differ from {sorted(CAMERA_KEYS)}"
    return None


class RoboMINDTienKungRowSource:
    """Raw RoboMIND TienKung rows, one shard per repository."""

    member: str = MEMBER

    def __init__(
        self,
        root: str,
        *,
        episodes_per_shard: int | None = EPISODES_PER_SHARD,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        seed: int = 0,
        parts: Sequence[str] | None = None,
    ) -> None:
        self.root = str(root)
        self.episodes_per_shard = (
            None if episodes_per_shard is None else int(episodes_per_shard)
        )
        self.windows_per_episode = int(windows_per_episode)
        self.seed = int(seed)
        self._parts = None if parts is None else set(parts)

    def declared_width(self) -> int:
        from ..members import action_blocks  # noqa: PLC0415

        mod = _member_module()
        declared = int(mod.ROBOMIND_TIENKUNG_ACTION_DIM)
        from_spec = int(
            action_blocks(mod.robomind_tienkung_aligned_components())[-1][2]
        )
        if declared != from_spec:
            raise ValueError(
                f"{MEMBER}: ROBOMIND_TIENKUNG_ACTION_DIM is {declared} "
                f"but its action spec spans {from_spec}"
            )
        return declared

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per TienKung repository under the root."""
        for name, copies in part_copies(Path(self.root), COLLECTION_SUBDIR).items():
            if self._parts is not None and name not in self._parts:
                continue
            info, meta_dir = load_info(copies)
            if info is None:
                logger.warning(
                    "%s/%s: no meta/info.json under %s; skipped",
                    MEMBER,
                    name,
                    [str(c) for c in copies],
                )
                continue
            verdict = _schema_verdict(info)
            if verdict is not None:
                logger.info("%s/%s: not this member (%s)", MEMBER, name, verdict)
                continue
            fps = float(info.get("fps", 0.0))
            if fps != EXPECTED_FPS:
                logger.warning(
                    "%s/%s: declares fps %s, not %s", MEMBER, name, fps, EXPECTED_FPS
                )
            paths = copy_parquets(copies)
            if not paths:
                logger.warning(
                    "%s/%s: meta/info.json present but no episode parquet under %s",
                    MEMBER,
                    name,
                    [str(c) for c in copies],
                )
            yield ShardRef(
                member=self.member,
                key=name,
                paths=tuple(paths),
                meta={
                    "part": name,
                    "meta_dir": str(meta_dir),
                    "copies": tuple(str(c) for c in copies),
                    "fps": fps,
                    "episodes": int(info.get("total_episodes", 0)),
                },
            )

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one repository."""
        mod = _member_module()
        columns = _columns()
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        used = short = 0
        for episode_key, episode in iter_episodes(ref.paths, columns, np.float32):
            if self.episodes_per_shard is not None and used >= self.episodes_per_shard:
                break
            state, action = episode[columns[0]], episode[columns[1]]
            highest = int(state.shape[0]) - 1 - CHUNK_LENGTH
            if highest < 0:
                short += 1
                continue
            used += 1
            rng = np.random.default_rng(episode_seed(self.seed, ref.key, episode_key))
            for row0 in rng.integers(0, highest + 1, size=self.windows_per_episode):
                chunk, valid = mod.robomind_tienkung_episode_window(
                    state, action, int(row0), WINDOW_ROWS
                )
                values.append(chunk)
                valids.append(valid)
        if short:
            logger.info(
                "%s/%s: %d episode(s) shorter than %d rows contribute no window",
                MEMBER,
                ref.key,
                short,
                WINDOW_ROWS,
            )
        return stack_rows(values, valids, self.declared_width())


def make_source(root: str, **kwargs: Any) -> RoboMINDTienKungRowSource:
    """The RoboMIND TienKung row source over ``root`` (a collection or one repository)."""
    return RoboMINDTienKungRowSource(root, **kwargs)
