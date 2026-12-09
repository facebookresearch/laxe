# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Known corrupt episodes of the RoboDojo real-robot dataset, left out of training."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

QUARANTINE_REVISION = "robodojo-real-corrupt-episodes"
KNOWN_CORRUPT_EPISODES: tuple[str, ...] = (
    "sweep_blocks/piper_x/data/episode_0000028.hdf5",
    "sweep_blocks/piper_x/data/episode_0000030.hdf5",
    "sweep_blocks/piper_x/data/episode_0000032.hdf5",
    "sweep_blocks/piper_x/data/episode_0000034.hdf5",
    "sweep_blocks/piper_x/data/episode_0000035.hdf5",
    "sweep_blocks/piper_x/data/episode_0000036.hdf5",
    "sweep_blocks/piper_x/data/episode_0000038.hdf5",
    "sweep_blocks/piper_x/data/episode_0000040.hdf5",
)


def quarantine_cache_identity(root: Path, *, enabled: bool) -> str:
    """A cache-key digest of the quarantine list, its revision, the opt-out flag and the root."""
    payload = {
        "revision": QUARANTINE_REVISION,
        "episodes": KNOWN_CORRUPT_EPISODES,
        "enabled": enabled,
        "root": str(root),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def partition_episode_paths(
    root: Path, paths: Iterable[Path], *, enabled: bool
) -> tuple[list[Path], tuple[str, ...]]:
    """Keep input order and exclude only exact, root-relative manifest entries."""
    kept: list[Path] = []
    excluded: list[str] = []
    for path in paths:
        relative = path.relative_to(root).as_posix()
        if ".." in Path(relative).parts:
            raise ValueError(f"Episode path escapes the dataset root: {path}")
        if enabled and relative in KNOWN_CORRUPT_EPISODES:
            excluded.append(relative)
        else:
            kept.append(path)
    return kept, tuple(sorted(set(excluded)))
