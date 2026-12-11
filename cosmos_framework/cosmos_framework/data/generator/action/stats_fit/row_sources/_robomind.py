# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Repository discovery and episode reading shared by the RoboMIND row sources."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

logger: logging.Logger = logging.getLogger(__name__)

MAX_SEARCH_DEPTH: int = 3


def is_repo(path: Path) -> bool:
    """Whether ``path`` is a LeRobot repository (``meta/info.json`` or data parquets)."""
    return (path / "meta" / "info.json").is_file() or bool(
        next(path.glob("data/chunk-*/*.parquet"), None)
    )


def holder_dirs(root: Path, subdir: str) -> list[Path]:
    """``root`` and ``root/<subdir>``, whichever exist: the directories holding the repositories."""
    out: list[Path] = []
    for candidate in (root, root / subdir):
        if candidate.is_dir() and candidate not in out:
            out.append(candidate)
    return out


def part_copies(root: Path, subdir: str) -> dict[str, list[Path]]:
    """``repository name -> every directory holding a copy of it`` under ``root``."""
    if (root / "meta" / "info.json").is_file():
        return {root.name: [root]}
    copies: dict[str, list[Path]] = {}
    for holder in holder_dirs(root, subdir):
        for child in sorted(holder.iterdir()):
            if child.is_dir() and is_repo(child):
                copies.setdefault(child.name, []).append(child)
    return dict(sorted(copies.items()))


def load_info(copies: Sequence[Path]) -> tuple[dict[str, Any] | None, Path | None]:
    """``meta/info.json`` from the first copy that carries it, and that copy."""
    for copy in copies:
        path = copy / "meta" / "info.json"
        if path.is_file():
            return json.loads(path.read_text()), copy
    return None, None


def copy_parquets(copies: Sequence[Path]) -> list[str]:
    """Every data parquet of one repository across its copies, deduplicated by relative path."""
    seen: dict[str, str] = {}
    for copy in copies:
        for path in sorted(copy.glob("data/chunk-*/*.parquet")):
            seen.setdefault(str(path.relative_to(copy)), str(path))
    return [seen[rel] for rel in sorted(seen)]


def iter_episodes(
    paths: Sequence[str], columns: Sequence[str], dtype: Any
) -> Iterator[tuple[str, dict[str, np.ndarray]]]:
    """``(episode key, {column: values})`` for every episode in ``paths``, in file order."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    wanted = list(columns)
    for path in paths:
        table = pq.read_table(path, columns=[*wanted, "episode_index"])
        index = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
        if index.size == 0:
            continue
        edges = np.flatnonzero(np.diff(index)) + 1
        starts = np.concatenate([[0], edges])
        stops = np.concatenate([edges, [index.size]])
        for start, stop in zip(starts.tolist(), stops.tolist()):
            chunk = table.slice(int(start), int(stop - start))
            yield (
                f"{Path(path).name}#{int(index[start])}",
                {
                    name: np.asarray(chunk[name].to_pylist(), dtype=dtype)
                    for name in wanted
                },
            )


def frame_stride(info: dict[str, Any], key: str, target_fps: float) -> int:
    """``source_fps / target_fps``, refused unless it is a positive integer."""
    source_fps = float(info.get("fps", 0.0))
    if not source_fps:
        raise ValueError(
            f"{key}: meta/info.json declares no fps, so no stride can be derived"
        )
    ratio = source_fps / target_fps
    stride = int(round(ratio))
    if stride < 1 or abs(ratio - stride) > 1e-6:
        raise ValueError(
            f"{key}: fps {source_fps} / {target_fps} = {ratio:.6f} is not a positive integer"
        )
    return stride


def collection_dirs(root: Path, names: Sequence[str]) -> list[Path]:
    """Every collection directory at or below ``root`` whose name is one of ``names``."""
    if root.name in names:
        return [root]
    for depth in range(1, MAX_SEARCH_DEPTH + 1):
        pattern = "/".join(["*"] * depth)
        found = sorted(d for d in root.glob(pattern) if d.is_dir() and d.name in names)
        if found:
            return found
    return []


def looks_like_repo(path: Path) -> bool:
    """Whether ``path`` is a LeRobot repository rather than collection-level metadata."""
    return (path / "meta" / "info.json").is_file() or any(
        (path / "data").glob("chunk-*/*.parquet")
    )


def repo_copies(root: str | Path, names: Sequence[str]) -> dict[str, list[Path]]:
    """``repository name -> its copies`` under a repository or a collection directory."""
    root = Path(root)
    if looks_like_repo(root):
        return {root.name: [root]}
    collections = collection_dirs(root, names)
    if not collections:
        raise FileNotFoundError(
            f"no directory named one of {list(names)} at depth <= {MAX_SEARCH_DEPTH} under "
            f"{root}, and the root itself holds no data parquet"
        )
    found: dict[str, list[Path]] = {}
    for collection in collections:
        for child in sorted(collection.iterdir()):
            if child.is_dir():
                found.setdefault(child.name, []).append(child)
    out: dict[str, list[Path]] = {}
    for name, copies in sorted(found.items()):
        if any(looks_like_repo(copy) for copy in copies):
            out[name] = copies
        else:
            logger.warning(
                "skipping %r: no meta/info.json and no data parquet in %s",
                name,
                [str(c) for c in copies],
            )
    return out


def episode_parquets(copies: Sequence[Path]) -> list[str]:
    """Every data parquet of one repository (``file-*`` layout first), deduplicated."""
    layouts: dict[str, dict[str, str]] = {}
    for pattern in ("data/chunk-*/file-*.parquet", "data/chunk-*/episode_*.parquet"):
        seen: dict[str, str] = {}
        for copy in copies:
            for path in sorted(copy.glob(pattern)):
                seen.setdefault(str(path.relative_to(copy)), str(path))
        if seen:
            layouts[pattern] = seen
    if len(layouts) > 1:
        logger.warning(
            "%s carries both parquet layouts (%s); reading the file-* layout only",
            copies[0],
            {k: len(v) for k, v in layouts.items()},
        )
    for seen in layouts.values():
        return [seen[rel] for rel in sorted(seen)]
    return []


def episode_bounds(episode_index: np.ndarray) -> list[tuple[int, int]]:
    """``[(start, stop)]`` of each run of equal ``episode_index`` values."""
    bounds = np.flatnonzero(np.diff(episode_index)) + 1
    starts = np.concatenate([[0], bounds])
    stops = np.concatenate([bounds, [len(episode_index)]])
    return list(zip(starts.tolist(), stops.tolist()))
