# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Window enumeration for latent extraction and policy training over the DROID leaf."""

from __future__ import annotations

import warnings
from typing import Any, NamedTuple

import numpy as np

KEY_CONVENTION = "shuffle_blocks"
KEY_CONVENTIONS: tuple[str, ...] = (KEY_CONVENTION,)


class WindowSpec(NamedTuple):
    """One training or extraction window (`episode` is the shuffle-block index, `start` its offset)."""

    flat: int
    episode: int
    start: int


_TRANSFORMING_WRAPPERS: tuple[str, ...] = (
    "ActionIterableShuffleDataset",
    "ActionSFTDataset",
)

_LEAF_CAPABILITIES: tuple[str, ...] = ("get_shuffle_blocks", "__getitem__", "__len__")

_SLOT_SUPPLIED_KEYS: tuple[str, ...] = ("encoder_slot_supplied",)


def unwrap_leaf(ds: Any, max_depth: int = 6) -> Any:
    """The real leaf under `instantiate(ds_cfg)`, past every transforming wrapper."""
    cur = ds
    seen: list[str] = []
    for _ in range(max_depth):
        seen.append(type(cur).__name__)
        if type(cur).__name__ not in _TRANSFORMING_WRAPPERS:
            break
        nxt = getattr(cur, "_dataset", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    if type(cur).__name__ in _TRANSFORMING_WRAPPERS:
        raise AttributeError(
            f"could not reach the leaf under {' -> '.join(seen)}; the last object is still a "
            "transforming wrapper, so every sample would come back already transformed and be "
            "transformed a second time."
        )
    missing = [a for a in _LEAF_CAPABILITIES if getattr(cur, a, None) is None]
    if missing:
        raise AttributeError(
            f"the leaf {type(cur).__name__} (via {' -> '.join(seen)}) is missing {missing}. "
            "Latent extraction needs the dataset's own item builder and its per-episode block "
            "index."
        )
    cur._dp_epoch_hint = 0
    return cur


def leaf_blocks(leaf: Any) -> list[tuple[int, int]]:
    """`[(flat_start, length)]` per episode, validated as an exact partition of `[0, len(leaf))`."""
    blocks = [(int(s), int(n)) for s, n in leaf.get_shuffle_blocks()]
    total = len(leaf)
    prev = 0
    for i, (start, length) in enumerate(blocks):
        if length < 0:
            raise ValueError(f"block {i} has negative length {length}")
        if start != prev:
            raise ValueError(
                f"get_shuffle_blocks() is not a partition: block {i} starts at {start} but block "
                f"{i - 1} ended at {prev}. Windows tiled from a gapped index silently omit "
                "entries and still report every shard complete."
            )
        prev = start + length
    if prev != total:
        raise ValueError(
            f"get_shuffle_blocks() covers {prev} of the leaf's {total} samples. Extraction would "
            "be short by the difference with nothing reporting it."
        )
    return blocks


def _check_plan_args(shard: int, num_shards: int, stride: int, convention: str) -> None:
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    if not 0 <= shard < num_shards:
        raise ValueError(f"shard {shard} out of range for num_shards {num_shards}")
    if convention not in ("auto", *KEY_CONVENTIONS):
        raise ValueError(
            f"convention must be 'auto' or one of {KEY_CONVENTIONS}, got {convention!r}"
        )


def check_stride_alignment(
    stride: int,
    chunk: int,
    *,
    obs_history: int = 0,
    obs_interval: int = 0,
    sample_stride: int = 1,
) -> None:
    """Warn if extraction `stride` breaks previous-window lookback or observation history."""
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    if sample_stride <= 0:
        raise ValueError(f"sample_stride must be positive, got {sample_stride}")
    if chunk > 0:
        if chunk % sample_stride != 0:
            warnings.warn(
                f"leaf sample_stride={sample_stride} does not divide chunk_length={chunk}: "
                f"previous-window lookback ({chunk} frames) has no exact strided key offset "
                "and will fall back to the empty placeholder.",
                UserWarning,
                stacklevel=2,
            )
        else:
            prev_step = chunk // sample_stride
            if prev_step % stride != 0:
                warnings.warn(
                    f"extraction stride={stride} does not divide previous-window key step "
                    f"{prev_step} (chunk_length={chunk} frames at sample_stride={sample_stride}): "
                    f"previous-window latent lookups at (start - {prev_step}) will miss extracted "
                    f"windows and fall back to the empty placeholder. Use a divisor of {prev_step}.",
                    UserWarning,
                    stacklevel=2,
                )
    if obs_history > 0 and obs_interval > 0 and chunk > 0:
        lookback = (obs_history - 1) * obs_interval
        if lookback > chunk:
            warnings.warn(
                f"observation history lookback ({obs_history} frames at interval {obs_interval} = "
                f"{lookback} frames) exceeds chunk_length={chunk}.",
                UserWarning,
                stacklevel=2,
            )


def plan_windows(
    leaf: Any,
    *,
    shard: int = 0,
    num_shards: int = 1,
    stride: int = 1,
    convention: str = "auto",
) -> tuple[list[WindowSpec], str]:
    """`(windows for this shard, the key convention used)`; a key is `(episode, start)`."""
    _check_plan_args(shard, num_shards, stride, convention)
    out: list[WindowSpec] = []
    for b, (start, length) in enumerate(leaf_blocks(leaf)):
        if b % num_shards != shard:
            continue
        for off in range(0, length, stride):
            out.append(WindowSpec(start + off, b, off))
    return out, KEY_CONVENTION


def plan_window_columns(
    leaf: Any,
    *,
    shard: int = 0,
    num_shards: int = 1,
    stride: int = 1,
    convention: str = "auto",
) -> tuple[dict[str, np.ndarray], str]:
    """`plan_windows` as int64 COLUMNS (`WindowSpec._fields`), with no per-window object."""
    _check_plan_args(shard, num_shards, stride, convention)
    blocks = leaf_blocks(leaf)
    nb = len(blocks)
    starts = np.fromiter((int(s) for s, _ in blocks), dtype=np.int64, count=nb)
    lengths = np.fromiter((int(n) for _, n in blocks), dtype=np.int64, count=nb)
    bidx = np.arange(nb, dtype=np.int64)
    counts = np.where(lengths > 0, (lengths + stride - 1) // stride, 0)
    counts[(bidx % num_shards) != shard] = 0
    total = int(counts.sum())
    b_rep = np.repeat(bidx, counts)
    first = np.cumsum(counts) - counts
    off = (np.arange(total, dtype=np.int64) - np.repeat(first, counts)) * stride
    flat = starts[b_rep] + off
    cols = {"flat": flat, "episode": b_rep, "start": off}
    return cols, KEY_CONVENTION


def build_sample(leaf: Any, flat: int) -> dict[str, Any]:
    """The leaf's own untransformed sample for window `flat`."""
    return leaf[int(flat)]


def supplied_report(sample: dict[str, Any]) -> tuple[int, int]:
    """`(slots supplied, slots total)` for one sample, read off its encoder-slot supply mask."""
    supplied = None
    for key in _SLOT_SUPPLIED_KEYS:
        supplied = sample.get(key)
        if supplied is not None:
            break
    if supplied is None:
        raise KeyError(
            "the sample carries no encoder-slot supply mask, so how many cameras the encoder "
            "actually saw cannot be established. Three causes, in order of likelihood: (1) the "
            "sample came from a TRANSFORMING WRAPPER rather than the leaf -- "
            "`ActionSFTDataset.__getitem__` consumes the encoder-slot keys, so use "
            "`unwrap_leaf()`; (2) `latent_action` is off on this dataset node; (3) the leaf does "
            "not build encoder slots. Sample keys: "
            + ",".join(sorted(map(str, sample.keys()))[:24])
        )
    return int(supplied.sum()), int(supplied.numel())
