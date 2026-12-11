# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboCOIN rows, one shard per subdataset, each window from the reader's ``action_window``."""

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

MEMBER: str = "robocoin"

WINDOW_ROWS: int = 17
WINDOWS_PER_EPISODE: int = 4
EPISODES_PER_SHARD: int = 3


def _member_module() -> Any:
    return datasets_module("robocoin_aligned_dataset")


def _episode_parquets(copies: Sequence[Path]) -> list[str]:
    """Every episode parquet of one subdataset across its copies, deduplicated by relative path."""
    seen: dict[str, str] = {}
    for copy in copies:
        for path in sorted(glob.glob(f"{copy}/data/chunk-*/episode_*.parquet")):
            seen.setdefault(str(Path(path).relative_to(copy)), path)
    return [seen[rel] for rel in sorted(seen)]


def _copies_have_video(copies: Sequence[Path]) -> bool:
    """Check whether any episode in ``copies`` has all three camera MP4s on disk (no decoding)."""
    mod = _member_module()
    meta_copy = copies[0]
    info_path = meta_copy / "meta" / "info.json"
    ep_path = meta_copy / "meta" / "episodes.jsonl"
    if not info_path.is_file() or not ep_path.is_file():
        return False
    info = json.loads(info_path.read_text())
    try:
        video_keys = mod.resolve_video_keys(info)
    except ValueError:
        return False
    video_tmpl = str(info.get("video_path", ""))
    if not video_tmpl:
        return False
    chunks_size = int(info.get("chunks_size", 1000))
    for episode in mod.read_jsonl(ep_path):
        local = int(episode["episode_index"])
        chunk = local // chunks_size
        if all(
            any(
                (
                    copy
                    / video_tmpl.format(
                        episode_chunk=chunk,
                        chunk_index=chunk,
                        episode_index=local,
                        file_index=chunk,
                        video_key=video_keys[role],
                    )
                ).is_file()
                for copy in copies
            )
            for role in mod.VIDEO_ROLES
        ):
            return True
    return False


class RobocoinRowSource:
    """Raw RoboCOIN rows, one shard per ``<collection>/<subdataset>``."""

    member: str = MEMBER
    stride_mode: str = "dataset"

    def __init__(
        self,
        root: str,
        *,
        episodes_per_shard: int = EPISODES_PER_SHARD,
        windows_per_episode: int = WINDOWS_PER_EPISODE,
        seed: int = 0,
        collections_filter: Sequence[str] | None = None,
        parts: Sequence[str] | None = None,
        require_video: bool = True,
    ) -> None:
        self.root = str(root)
        self.episodes_per_shard = int(episodes_per_shard)
        self.windows_per_episode = int(windows_per_episode)
        self.seed = int(seed)
        self._collections_filter = collections_filter
        self._parts = parts
        self.require_video = bool(require_video)

    def declared_width(self) -> int:
        return int(_member_module().ROBOCOIN_ACTION_DIM)

    def iter_shards(self) -> Iterable[ShardRef]:
        """One shard per eligible subdataset, matching training's video-presence filter."""
        found = _member_module().discover_parts(
            Path(self.root),
            collections_filter=self._collections_filter,
            parts=self._parts,
        )
        yielded = 0
        dropped_no_video = 0
        for (collection, part), copies in found.items():
            if self.require_video and not _copies_have_video(copies):
                dropped_no_video += 1
                continue
            paths = _episode_parquets(copies)
            if not paths:
                logger.warning(
                    "%s/%s: no episode parquet under %s",
                    collection,
                    part,
                    [str(c) for c in copies],
                )
            yielded += 1
            yield ShardRef(
                member=self.member,
                key=f"{collection}/{part}",
                paths=tuple(paths),
                meta={
                    "collection": collection,
                    "part": part,
                    "meta_dir": str(copies[0]),
                    "copies": tuple(str(c) for c in copies),
                },
            )
        if dropped_no_video:
            logger.warning(
                "%s: skipped %d of %d subdataset(s) without videos on disk (require_video=True)",
                MEMBER,
                dropped_no_video,
                len(found),
            )
        if self.require_video and yielded == 0 and found:
            raise FileNotFoundError(
                f"{self.root}: none of the {len(found)} RoboCOIN subdatasets carries its mp4s "
                "(pass require_video=False to fit action-only copies deliberately)"
            )

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]:
        """Raw rows and ``action_valid`` for one subdataset."""
        dataset = _member_module().RobocoinAlignedDataset(
            self.root,
            chunk_length=WINDOW_ROWS - 1,
            require_video=False,
            action_normalization=None,
            collections_filter=[str(ref.meta["collection"])],
            parts=[str(ref.meta["part"])],
        )
        if self.require_video and not any(p.has_video for p in dataset._parts):
            logger.warning(
                "%s/%s: no kept episode carries all three camera mp4s; skipping shard",
                MEMBER,
                ref.key,
            )
            return empty_rows(self.declared_width())
        cum = np.asarray(dataset._valid_cum, dtype=np.int64)
        base = np.concatenate([[0], cum[:-1]])
        values: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        for slot in range(min(len(cum), self.episodes_per_shard)):
            budget = int(cum[slot] - base[slot])
            if budget <= 0:
                continue
            rng = np.random.default_rng(episode_seed(self.seed, ref.key, f"slot{slot}"))
            for offset in rng.integers(0, budget, size=self.windows_per_episode):
                chunk, valid = dataset.action_window(int(base[slot] + offset))
                values.append(np.asarray(chunk, dtype=np.float32))
                valids.append(np.asarray(valid, dtype=np.float32))
        if not values:
            return empty_rows(self.declared_width())
        return np.concatenate(values), np.concatenate(valids)


def make_source(root: str, **kwargs: Any) -> RobocoinRowSource:
    """The RoboCOIN row source over ``root``."""
    return RobocoinRowSource(root, **kwargs)
