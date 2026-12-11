# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-frame per-hand validity for EgoDex, and its expansion to the 29-D aligned layout."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

RIGHT_SLICE = slice(0, 10)
LEFT_SLICE = slice(10, 20)
CAMERA_SLICE = slice(20, 29)
RAW_ACTION_DIM = 29


_PART_ROOT = re.compile(r"^(?P<task>.+)-part(?P<part>\d+)$")


def assert_mask_dir_usable(
    root_dir: str | Path,
    split: str | None = None,
    required_roots: Sequence[str] | None = None,
) -> int:
    """Return the number of root masks usable at ``split``, requiring coverage for ``required_roots``."""
    d = Path(root_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"ghost mask dir {str(root_dir)!r} is not a directory.")
    total = sum(1 for _ in d.glob("*.npz"))
    if total == 0:
        raise FileNotFoundError(
            f"ghost mask dir {str(root_dir)!r} contains no .npz. Expected one per LeRobot root "
            "(240 for the full corpus), named <split>__<root>.npz."
        )
    if split is not None:
        n = sum(1 for _ in d.glob(f"{split}__*.npz"))
        if n == 0:
            present = sorted(
                {p.name.split("__", 1)[0] for p in d.glob("*.npz") if "__" in p.name}
            )
            raise FileNotFoundError(
                f"ghost mask dir {str(root_dir)!r} holds {total} .npz but NONE for split "
                f"{split!r} -- every one would fall back to all-valid and the mask would be inert "
                f"while the config said it was on. Splits present: {present or ['<unnamed>']}."
            )
    else:
        n = total
    if required_roots is not None:
        missing: list[str] = []
        for entry in required_roots:
            if "/" in entry:
                req_split, req_root = entry.split("/", 1)
            elif split is not None:
                req_split, req_root = split, entry
            else:
                raise ValueError(
                    f"required_roots entry {entry!r} has no split prefix and split=None"
                )
            key = f"{req_split}__{req_root}"
            if not (d / f"{key}.npz").is_file():
                missing.append(f"{req_split}/{req_root}")
        if missing:
            raise FileNotFoundError(
                f"ghost mask dir {str(root_dir)!r} is missing mask files for {len(missing)} "
                f"selected root(s): {missing[:5]}"
                f"{' ...' if len(missing) > 5 else ''}. Rebuild the masks with "
                "`dataset_tools/egodex_ghost_masks.py`."
            )
    return n


class EgoDexGhostMask:
    """Per-root ghost mask, loaded lazily from ``<dir>/<split>__<root>.npz``."""

    def __init__(self, root_dir: str | Path) -> None:
        self._dir = Path(root_dir)
        self._cache: dict[str, dict] = {}

    def _load(self, split: str, root: str) -> dict:
        """Read one root's mask directly; missing directory or mask file is fatal."""
        key = f"{split}__{root}"
        if key in self._cache:
            return self._cache[key]
        if not self._dir.is_dir():
            raise FileNotFoundError(
                f"ghost mask dir {self._dir} does not exist or is not a directory."
            )
        p = self._dir / f"{key}.npz"
        if not p.is_file():
            raise FileNotFoundError(
                f"ghost mask missing for selected root {split}/{root}: expected {p}. "
                "Uncovered roots are refused rather than silently treated as all-valid."
            )
        with np.load(p, allow_pickle=False) as z:
            offset = np.asarray(z["offset"], dtype=np.int64)
            left = np.asarray(z["left_ghost"], dtype=bool)
            right = np.asarray(z["right_ghost"], dtype=bool)
            ep_index = (
                np.asarray(z["episode_index"], dtype=np.int64)
                if "episode_index" in z.files
                else None
            )
        if (
            offset.ndim != 1
            or offset.size == 0
            or int(offset[0]) != 0
            or np.any(np.diff(offset) < 0)
            or int(offset[-1]) != left.shape[0]
            or int(offset[-1]) != right.shape[0]
        ):
            raise ValueError(f"{p}: offset does not partition left_ghost / right_ghost")
        n_episodes = int(offset.shape[0]) - 1
        if ep_index is not None:
            if ep_index.ndim != 1 or ep_index.shape[0] != n_episodes:
                raise ValueError(
                    f"{p}: episode_index has shape {ep_index.shape}, expected ({n_episodes},)"
                )
            ep_list = ep_index.tolist()
            if len(set(ep_list)) != n_episodes:
                raise ValueError(f"{p}: duplicate entries in episode_index")
            ep_to_slot = {int(e): i for i, e in enumerate(ep_list)}
        else:
            ep_to_slot = {i: i for i in range(n_episodes)}
        entry = {
            "offset": offset,
            "left": left,
            "right": right,
            "ep_to_slot": ep_to_slot,
        }
        self._cache[key] = entry
        return entry

    def _slot_of(self, d: dict, split: str, root: str, episode_index: int) -> int:
        slot = d["ep_to_slot"].get(int(episode_index))
        if slot is None:
            raise KeyError(
                f"ghost mask {split}/{root} has no entry for episode_index={episode_index}"
            )
        return slot

    def episode_validity(
        self, split: str, root: str, episode_index: int
    ) -> np.ndarray:
        """``[n_action_rows, 2]`` bool, columns (right_valid, left_valid)."""
        d = self._load(split, root)
        slot = self._slot_of(d, split, root, episode_index)
        off = d["offset"]
        s, e = int(off[slot]), int(off[slot + 1])
        lg, rg = d["left"][s:e], d["right"][s:e]
        if lg.shape[0] < 2:
            return np.ones((0, 2), dtype=bool)
        return np.stack([~rg[1:], ~lg[1:]], axis=1)

    def episode_frames(self, split: str, root: str, episode_index: int) -> int:
        """SOURCE-frame count of one episode's mask."""
        d = self._load(split, root)
        slot = self._slot_of(d, split, root, episode_index)
        off = d["offset"]
        return int(off[slot + 1]) - int(off[slot])

    def window_channel_validity(
        self,
        split: str,
        root: str,
        episode_index: int,
        start: int,
        length: int,
        stride: int = 1,
    ) -> np.ndarray:
        """``[length, 29]`` float32 in {0,1}: 1 where the channel may be trained on."""
        out = np.ones((length, RAW_ACTION_DIM), dtype=np.float32)
        if length == 0:
            return out
        v = self.episode_validity(split, root, episode_index)
        idx = int(start) + np.arange(int(length), dtype=np.int64) * int(stride)
        if v.shape[0] == 0 or int(idx[0]) < 0 or int(idx[-1]) >= v.shape[0]:
            raise IndexError(
                f"ghost mask {split}/{root} episode {episode_index} has {v.shape[0]} action "
                f"frame(s), but window requested [{int(idx[0])}..{int(idx[-1])}]"
            )
        sel = v[idx]
        out[:, RIGHT_SLICE] = sel[:, 0:1].astype(np.float32)
        out[:, LEFT_SLICE] = sel[:, 1:2].astype(np.float32)
        return out


def build_root_mask(
    out_path: str | Path,
    n_frames_per_episode: np.ndarray,
    left_ghost: np.ndarray,
    right_ghost: np.ndarray,
    episode_index: np.ndarray | None = None,
) -> None:
    """Write one root's mask with explicit ``episode_index`` keys."""
    lengths = np.asarray(n_frames_per_episode, dtype=np.int64)
    off = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=off[1:])
    if off[-1] != left_ghost.shape[0] or off[-1] != right_ghost.shape[0]:
        raise ValueError(
            f"frame totals disagree: offset says {off[-1]}, "
            f"left {left_ghost.shape[0]}, right {right_ghost.shape[0]}"
        )
    if episode_index is None:
        ep_idx = np.arange(len(lengths), dtype=np.int64)
    else:
        ep_idx = np.asarray(episode_index, dtype=np.int64)
        if ep_idx.ndim != 1 or ep_idx.shape[0] != len(lengths):
            raise ValueError(
                f"episode_index has shape {ep_idx.shape}, expected ({len(lengths)},)"
            )
        if len(set(ep_idx.tolist())) != len(lengths):
            raise ValueError("episode_index contains duplicates")
    np.savez_compressed(
        out_path,
        episode_index=ep_idx,
        offset=off,
        left_ghost=np.asarray(left_ghost, dtype=bool),
        right_ghost=np.asarray(right_ghost, dtype=bool),
    )


def split_part_root(root: str) -> tuple[str, int] | None:
    """``"basic_pick_place-part3"`` -> ``("basic_pick_place", 3)``; None for a root that is not split."""
    match = _PART_ROOT.match(root)
    if match is None:
        return None
    return match.group("task"), int(match.group("part"))


def _contiguous(order: Sequence[str], part_sizes: Sequence[int]) -> list[list[str]]:
    if sum(part_sizes) != len(order) or min(part_sizes, default=1) < 1:
        raise ValueError(
            f"part sizes {list(part_sizes)} do not partition {len(order)} stems"
        )
    out, start = [], 0
    for size in part_sizes:
        out.append(list(order[start : start + size]))
        start += size
    return out


def lerobot_split_part_stems(
    n_stems: int, part_sizes: Sequence[int]
) -> list[list[str]]:
    """The Apple stems of each part, in that part's LeRobot ``episode_index`` order."""
    numeric = [str(i) for i in range(n_stems)]
    return [sorted(chunk) for chunk in _contiguous(numeric, part_sizes)]


def mask_episode_lengths(mask: Mapping[str, np.ndarray]) -> np.ndarray:
    """Per-episode SOURCE-frame counts of one root's mask (``np.diff(offset)``)."""
    return np.diff(np.asarray(mask["offset"], dtype=np.int64))
