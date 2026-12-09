# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Several aligned-layout members presented to the loader as ONE mixture entry."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Sequence

from cosmos_framework.utils import log
from torch.utils.data import Dataset

_SYNTHETIC_BLOCK: int = 32


class _LoadedDatasetCache:
    """One resident table budget shared by the LeRobot leaves of a bucket."""

    def __init__(self, max_loaded: int) -> None:
        if type(max_loaded) is not int or max_loaded < 1:
            raise ValueError("max_loaded_datasets must be a positive integer")
        self._max_loaded = max_loaded
        self._entries: OrderedDict[tuple[Any, int], None] = OrderedDict()

    def make_room(self) -> None:
        while len(self._entries) >= self._max_loaded:
            (leaf, source_idx), _ = self._entries.popitem(last=False)
            leaf._datasets[source_idx] = None
            leaf._loaded_lru.pop(source_idx, None)

    def touch(self, leaf: Any, source_idx: int) -> None:
        key = (leaf, source_idx)
        self._entries[key] = None
        self._entries.move_to_end(key)

    def discard(self, leaf: Any, source_idx: int) -> None:
        self._entries.pop((leaf, source_idx), None)


class BucketDataset(Dataset):
    """A flat, ordered concatenation of several already-transformed member datasets."""

    def __init__(
        self,
        children: Sequence[tuple[str, Dataset]],
        *,
        block_weight: dict[str, int] | None = None,
        max_loaded_datasets: int = 32,
    ) -> None:
        super().__init__()
        if not children:
            raise ValueError("BucketDataset needs at least one child")
        self._names: list[str] = [str(n) for n, _ in children]
        self._children: list[Dataset] = [d for _, d in children]
        self._dataset_cache = _LoadedDatasetCache(max_loaded_datasets)
        for child in self._children:
            leaf = child
            for _ in range(4):
                setter = getattr(leaf, "_set_shared_dataset_cache", None)
                if callable(setter):
                    setter(self._dataset_cache)
                    break
                leaf = getattr(leaf, "_dataset", None)
                if leaf is None:
                    break

        self._offsets: list[int] = []
        self._blocks: list[tuple[int, int]] = []
        total = 0
        per_member_blocks: dict[str, int] = {}
        synthetic: list[str] = []
        for name, child in children:
            n = len(child)
            if n <= 0:
                raise ValueError(
                    f"bucket member {name!r} reports len()=={n}. Either the root is wrong, or no "
                    "episode is long enough to host one window at this chunk_length -- the caller "
                    "is supposed to have dropped the second case already, so reaching this raise "
                    "means a bucket was built without that filter."
                )
            self._offsets.append(total)
            blocks = _child_blocks(name, child, n)
            if not _tiles_exactly(blocks, n):
                raise ValueError(
                    f"bucket member {name!r}: get_shuffle_blocks() does not tile its flat index "
                    f"[0,{n}) exactly once. The bucket's index arithmetic assumes it does, and a "
                    "partial tiling would silently drop or duplicate windows."
                )
            if len(blocks) > 1 and {ln for _, ln in blocks[:-1]} == {_SYNTHETIC_BLOCK}:
                synthetic.append(name)
            weight = max(1, int((block_weight or {}).get(name, 1)))
            for _ in range(weight):
                self._blocks.extend((total + s, ln) for s, ln in blocks)
            per_member_blocks[name] = len(blocks) * weight
            total += n
        self._total = total

        self.shard_world_size = 1
        self.shard_rank = 0

        nblk = max(1, len(self._blocks))
        blk_share = {k: v / nblk for k, v in per_member_blocks.items()}
        win_share = {
            n: len(c) / max(1, total) for n, c in zip(self._names, self._children)
        }
        skewed = [
            n
            for n in self._names
            if win_share[n] > 0 and abs(blk_share[n] / win_share[n] - 1.0) > 0.25
        ]
        log.info(
            "BucketDataset: %d members, %d windows, %d blocks\n%s%s%s"
            % (
                len(self._names),
                self._total,
                len(self._blocks),
                "\n".join(
                    f"  {n:<24} windows={len(c):>9,} ({win_share[n]:>6.2%})"
                    f"  blocks={per_member_blocks[n]:>8,} ({blk_share[n]:>6.2%})"
                    f"  sampled={blk_share[n] / max(win_share[n], 1e-12):>5.2f}x per window"
                    for n, c in zip(self._names, self._children)
                ),
                (
                    "\n  ⚠️ block share and window share diverge >25% for: "
                    + ", ".join(skewed)
                    + " -- these members are sampled at a different rate than their size implies"
                    if skewed
                    else ""
                ),
                (
                    f"\n  ⚠️ synthesised {_SYNTHETIC_BLOCK}-window blocks for: "
                    + ", ".join(synthetic)
                    if synthetic
                    else ""
                ),
            )
        )

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, idx: int) -> dict[str, Any]:
        k = self._child_of(int(idx))
        return self._children[k][int(idx) - self._offsets[k]]

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """``(start, length)`` spans over the BUCKET's flat index, one list across all members."""
        return list(self._blocks)

    def _child_of(self, idx: int) -> int:
        if not 0 <= idx < self._total:
            raise IndexError(f"{idx} out of range for bucket of {self._total}")
        k = 0
        for j, off in enumerate(self._offsets):
            if idx >= off:
                k = j
            else:
                break
        return k

    def member_of(self, idx: int) -> str:
        """Which member a bucket-flat index belongs to."""
        return self._names[self._child_of(int(idx))]

    @property
    def _dp_epoch_hint(self) -> int:
        return getattr(self, "_dp_epoch_hint_value", 0)

    @_dp_epoch_hint.setter
    def _dp_epoch_hint(self, epoch: int) -> None:
        self._dp_epoch_hint_value = int(epoch)
        for child in self._children:
            leaf: Any = child
            for _ in range(4):
                try:
                    leaf._dp_epoch_hint = int(epoch)
                except Exception:  # noqa: BLE001 -- a child that refuses the hint is not fatal
                    pass
                nxt = getattr(leaf, "_dataset", None)
                if nxt is None or nxt is leaf:
                    break
                leaf = nxt


def _child_blocks(name: str, child: Dataset, n: int) -> list[tuple[int, int]]:
    """The child's own shuffle blocks, or fixed-length spans if its LEAF declares none."""
    getter = getattr(child, "get_shuffle_blocks", None)
    if callable(getter):
        try:
            blocks = [(int(s), int(ln)) for s, ln in getter()]
        except AttributeError:
            blocks = []
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"bucket member {name!r}: get_shuffle_blocks() raised {type(exc).__name__}: {exc}. "
                "Refusing to fall back to synthetic blocks -- a member that HAS blocks and fails "
                "to produce them is a broken root, and hiding it behind the fallback makes a wrong "
                "corpus look like a working one."
            ) from exc
        if blocks:
            return blocks
    return [(s, min(_SYNTHETIC_BLOCK, n - s)) for s in range(0, n, _SYNTHETIC_BLOCK)]


def _tiles_exactly(blocks: Iterable[tuple[int, int]], n: int) -> bool:
    """Every index in ``[0, n)`` is covered by exactly one block."""
    spans = sorted(blocks)
    cursor = 0
    for start, length in spans:
        if start != cursor or length <= 0:
            return False
        cursor += length
    return cursor == n


_MAX_BUCKET_CHILDREN_SCANNED = 64


def assert_root_serves_hdf5_episodes(
    label: str,
    root: str,
    *,
    episode_glob: str = "*/*/data/episode_*.hdf5",
) -> None:
    """Refuse an HDF5-backed root that has no episode files or lacks embedded vision frames."""
    base = Path(root)
    matches = sorted(base.glob(episode_glob)) if base.is_dir() else []
    if not matches:
        raise ValueError(
            f"bucket child {label!r}: {root} has no HDF5 episode matching {episode_glob!r} "
            f"(exists={base.is_dir()})."
        )
    try:
        import h5py  # noqa: PLC0415
    except ImportError:
        return
    probe = matches[0]
    with h5py.File(probe, "r") as handle:
        if "vision" not in handle:
            raise ValueError(
                f"bucket child {label!r}: {probe} has no 'vision' group (expected HDF5 JPEG "
                "frames under vision/<cam>/colors)."
            )


def assert_root_serves_video(
    label: str,
    root: str,
    *,
    action_free: bool = False,
    video_dirnames: tuple[str, ...] = ("videos",),
    max_depth: int = 1,
) -> None:
    """Refuse a root that has no video directory -- at CONSTRUCTION, not on the first decode."""
    if action_free:
        return

    def _has_video(base: Path, depth: int) -> bool:
        if any((base / n).is_dir() for n in video_dirnames):
            return True
        if depth <= 0 or not base.is_dir():
            return False
        for child in sorted(base.iterdir())[:_MAX_BUCKET_CHILDREN_SCANNED]:
            if child.is_dir() and _has_video(child, depth - 1):
                return True
        return False

    if _has_video(Path(root), max_depth):
        return
    raise ValueError(
        f"bucket child {label!r}: {root} has no {'/'.join(video_dirnames)}/ -- neither at the root "
        f"nor within {max_depth} level(s), scanning the first {_MAX_BUCKET_CHILDREN_SCANNED} "
        f"children at each. This root is ACTION-ONLY, so the dataset "
        "would build its index, report a plausible window count, and then fail on the first "
        "decode (or, on a member that tolerates it, train on nothing)."
    )


def expand_repo_globs(roots: dict[str, str]) -> dict[str, str]:
    """Turn a ``.../*`` root into one child per LeRobot repo underneath it."""
    out: dict[str, str] = {}
    for label, root in roots.items():
        if not root.endswith("/*"):
            out[label] = root
            continue
        parent = Path(root[:-2])
        repos = (
            sorted(
                d
                for d in parent.iterdir()
                if d.is_dir() and (d / "meta" / "info.json").is_file()
            )
            if parent.is_dir()
            else []
        )
        if not repos:
            raise ValueError(
                f"bucket child {label!r}: {parent} expanded to NO LeRobot repo "
                f"(exists={parent.is_dir()}). A glob that matches nothing is a wrong root, not a "
                "member with no data."
            )
        for repo in repos:
            out[f"{label}/{repo.name}"] = str(repo)
        log.info(
            f"bucket child {label}: expanded to {len(repos)} repo(s) under {parent}"
        )
    return out
