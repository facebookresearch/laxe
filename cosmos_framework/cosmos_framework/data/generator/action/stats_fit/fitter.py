# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Block-affine action-normalization fit for aligned-layout members."""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import numpy as np

logger: logging.Logger = logging.getLogger(__name__)

Block = tuple[str, int, int]

SHARED_ACTION_BLOCKS: tuple[Block, ...] = (
    ("left_pos", 0, 3),
    ("left_rot", 3, 9),
    ("left_gripper", 9, 10),
    ("right_pos", 10, 13),
    ("right_rot", 13, 19),
    ("right_gripper", 19, 20),
    ("left_rel_pos", 20, 23),
    ("left_rel_quat", 23, 27),
    ("right_rel_pos", 27, 30),
    ("right_rel_quat", 30, 34),
    ("left_rel_joint", 34, 41),
    ("right_rel_joint", 41, 48),
)
REL_SLICE: slice = slice(20, 48)

GLOBAL_BLOCK = "pos"
RAW_BLOCKS: tuple[str, ...] = ("rot", "gripper")
ARM_PREFIXES: tuple[str, ...] = ("left_", "right_")
RAW_NATIVE_BLOCKS: tuple[str, ...] = (
    "ctrl_mode_0",
    "native_cmd_gripper",
    "osc_pos",
    "base_pos",
    "native_effector",
    "native_gripper",
    "native_grip_cmd",
    "native_grip_meas",
    "native_jaw_meas",
    "native_pinch_m",
    "native_grip_closure",
    "cmd_rot",
    "osc_rot",
    "base_yaw",
    "base_achieved_yaw",
    "native_rel_rot",
    "native_eefrot",
    "native_world_quat",
    "native_armbase_quat",
    "native_osc",
    "native_reserved_0",
)
NATIVE_BLOCKS_NEEDING_A_SPLIT: tuple[str, ...] = ("native_joint",)
REL_GLOBAL_BLOCKS: tuple[str, ...] = ("rel_pos", "rel_joint")
REL_RAW_BLOCKS: tuple[str, ...] = ("rel_quat",)
REL_GLOBAL_SCOPE = "global_rel_scale"
BLANK_SCOPE = "blank_zero_and_masked"
PER_CHANNEL_NATIVE_BLOCKS: tuple[str, ...] = ("native_rig_extra",)
PER_CHANNEL_SCOPE = "per_channel"
SHARED_POS_SCOPE = "shared_scale_own_centre"
ALIGNED_SCOPES: frozenset[str] = frozenset(
    {
        SHARED_POS_SCOPE,
        REL_GLOBAL_SCOPE,
        "per_dataset",
        PER_CHANNEL_SCOPE,
        "raw",
        BLANK_SCOPE,
    }
)

Q_LO, Q_HI = 1.0, 99.0
DEGENERATE_SPREAD = 1e-6
POS_POOL_SEED, REL_POS_POOL_SEED, REL_JOINT_POOL_SEED = 0, 1_000_000, 2_000_000


def base_label(label: str) -> str:
    """The block label without its ``left_`` / ``right_`` arm prefix."""
    for prefix in ARM_PREFIXES:
        if label.startswith(prefix):
            return label[len(prefix) :]
    return label


def shared_width(blocks: Sequence[Block]) -> int:
    """Width of the leading run of shared ``pos`` / ``rot`` / ``gripper`` blocks."""
    shared = (GLOBAL_BLOCK, *RAW_BLOCKS)
    width = 0
    for label, lo, hi in blocks:
        if base_label(label) not in shared or lo != width:
            break
        width = hi
    return width


def is_aligned_spec(blocks: Sequence[Block]) -> bool:
    """Whether the blocks open with the aligned-layout shared prefix."""
    return tuple(tuple(b) for b in blocks[: len(SHARED_ACTION_BLOCKS)]) == SHARED_ACTION_BLOCKS


def in_rel_block(lo: int, hi: int) -> bool:
    """Whether ``[lo:hi]`` lies inside the relative block ``[20:48]``."""
    return REL_SLICE.start <= lo and hi <= REL_SLICE.stop


def robust_spread(values: np.ndarray) -> float:
    """Half the q01..q99 span of the finite values."""
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return 1.0
    lo, hi = np.percentile(flat, [Q_LO, Q_HI])
    return float(hi - lo) / 2.0


def subsample(arr: np.ndarray, n: int, seed: int) -> np.ndarray:
    """At most ``n`` rows of ``arr``, drawn without replacement with ``seed``."""
    if len(arr) <= n:
        return arr
    rng = np.random.default_rng(seed)
    return arr[rng.choice(len(arr), size=n, replace=False)]


def as_mask(mask: Any, rows: np.ndarray, name: str) -> np.ndarray | None:
    """A member's ``action_valid`` as a boolean array of exactly the rows' shape."""
    if mask is None:
        return None
    arr = np.asarray(mask)
    if arr.shape != rows.shape:
        raise ValueError(
            f"{name}: action_valid is {arr.shape} but its rows are {rows.shape}"
        )
    return arr.astype(bool)


def valid_cells(chunk: np.ndarray, valid: np.ndarray | None) -> np.ndarray:
    """Every unmasked cell of a block, flattened."""
    if valid is None:
        return np.asarray(chunk, dtype=np.float64).reshape(-1)
    return np.asarray(chunk, dtype=np.float64)[valid].reshape(-1)


def masked_median(chunk: np.ndarray, valid: np.ndarray | None) -> np.ndarray:
    """Per-channel median over each channel's valid rows (0.0 for a channel with none)."""
    data = np.asarray(chunk, dtype=np.float64)
    if valid is None:
        return np.median(data, axis=0)
    out = np.zeros(data.shape[1], dtype=np.float64)
    for c in range(data.shape[1]):
        column = data[:, c][valid[:, c]]
        if column.size:
            out[c] = float(np.median(column))
    return out


def position_blocks(blocks: Sequence[Block]) -> list[tuple[int, int]]:
    """Every shared absolute position block, across both arms."""
    shared_hi = shared_width(blocks)
    return [
        (lo, hi)
        for label, lo, hi in blocks
        if base_label(label) == GLOBAL_BLOCK and lo < shared_hi
    ]


def position_rows(
    rows: np.ndarray, valid: np.ndarray | None, blocks: Sequence[Block]
) -> np.ndarray:
    """One ``[3]`` row per (arm, frame) whose three position channels are all valid."""
    spans = position_blocks(blocks)
    widths = {hi - lo for lo, hi in spans}
    if len(widths) > 1:
        raise ValueError(
            f"shared position blocks have differing widths {sorted(widths)}"
        )
    chunks: list[np.ndarray] = []
    for lo, hi in spans:
        chunk = rows[:, lo:hi]
        if valid is not None:
            chunk = chunk[valid[:, lo:hi].all(axis=1)]
        if len(chunk):
            chunks.append(chunk)
    if not chunks:
        return np.zeros((0, next(iter(widths), 3)), dtype=np.float64)
    return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)


def rel_family_cells(
    rows: np.ndarray,
    valid: np.ndarray | None,
    blocks: Sequence[Block],
    base: str,
) -> np.ndarray:
    """Every unmasked cell of one relative family (both arms), flattened."""
    cells = [
        valid_cells(rows[:, lo:hi], None if valid is None else valid[:, lo:hi])
        for label, lo, hi in blocks
        if base_label(label) == base and in_rel_block(lo, hi)
    ]
    cells = [c for c in cells if c.size]
    if not cells:
        return np.zeros(0, dtype=np.float64)
    return cells[0] if len(cells) == 1 else np.concatenate(cells)


def pooled_rel_scale(
    samples: Mapping[str, np.ndarray],
    masks: Mapping[str, np.ndarray | None],
    specs: Mapping[str, Sequence[Block]],
    base: str,
    pool_per_dataset: int,
    seed: int,
) -> tuple[float | None, list[str]]:
    """One scalar for a relative family, pooled with equal weight per member, and who gave cells."""
    parts: list[np.ndarray] = []
    contributors: list[str] = []
    for i, (name, rows) in enumerate(sorted(samples.items())):
        blocks = specs[name]
        if not is_aligned_spec(blocks):
            continue
        cells = rel_family_cells(rows, masks.get(name), blocks, base)
        if cells.size == 0:
            continue
        parts.append(subsample(cells, pool_per_dataset, seed + i))
        contributors.append(name)
    if not parts:
        return None, []
    return robust_spread(np.concatenate(parts)), contributors


def global_position_block(
    samples: Mapping[str, np.ndarray],
    valids: Mapping[str, np.ndarray | None],
    specs: Mapping[str, Sequence[Block]],
    pool_per_dataset: int,
    seed: int,
    pinned: Mapping[str, Any] | None,
) -> tuple[np.ndarray, float, list[str]]:
    """The reference centre, the shared position scale and the members it was fitted from."""
    if pinned is not None:
        pos_offset = np.asarray(pinned["offset"][0:3], dtype=np.float64)
        pos_scale = float(pinned["scale"][0])
        contributors = list(pinned.get("shared_fitted_from", []))
    else:
        pos_pool = np.concatenate(
            [
                subsample(
                    position_rows(rows, valids[name], specs[name]),
                    pool_per_dataset,
                    seed + i + POS_POOL_SEED,
                )
                for i, (name, rows) in enumerate(sorted(samples.items()))
            ]
        )
        pos_offset = np.median(pos_pool, axis=0)
        pos_scale = robust_spread(pos_pool - pos_offset)
        contributors = sorted(samples)
    if pos_scale < DEGENERATE_SPREAD:
        raise ValueError(
            f"pooled shared-position spread is {pos_scale:g}, which is degenerate"
        )
    return pos_offset, pos_scale, contributors


def adopted_rel_scales(pinned: Mapping[str, Any] | None) -> dict[str, float]:
    """The relative scalars a pin file carries with the global scope."""
    if not pinned:
        return {}
    out: dict[str, float] = {}
    for label, info in (pinned.get("block_scales") or {}).items():
        base = base_label(label)
        if base in REL_GLOBAL_BLOCKS and info.get("scope") == REL_GLOBAL_SCOPE:
            out[base] = float(info["scale"])
    return out


def global_rel_scales(
    samples: Mapping[str, np.ndarray],
    valids: Mapping[str, np.ndarray | None],
    specs: Mapping[str, Sequence[Block]],
    pool_per_dataset: int,
    seed: int,
    pinned: Mapping[str, Any] | None,
    adopted_rel: Mapping[str, float],
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """The ``rel_pos`` and ``rel_joint`` scalars, adopted from the pin or pooled."""
    rel_scales: dict[str, float] = {}
    rel_contributors: dict[str, list[str]] = {}
    for base, pool_seed in (
        ("rel_pos", REL_POS_POOL_SEED),
        ("rel_joint", REL_JOINT_POOL_SEED),
    ):
        if base in adopted_rel:
            rel_scales[base] = adopted_rel[base]
            inherited = (pinned or {}).get("rel_fitted_from") or {}
            rel_contributors[base] = list(inherited.get(base, []))
            continue
        fitted, who = pooled_rel_scale(
            samples, valids, specs, base, pool_per_dataset, seed + pool_seed
        )
        if fitted is None:
            continue
        rel_scales[base] = 1.0 if fitted < DEGENERATE_SPREAD else fitted
        rel_contributors[base] = who
    return rel_scales, rel_contributors


def fit_relative_block(
    label: str,
    base: str,
    lo: int,
    hi: int,
    scale: np.ndarray,
    blk_valid: np.ndarray | None,
    rel_scales: Mapping[str, float],
) -> dict[str, Any]:
    """One block of ``[20:48]``: offset 0, the global scalar or the identity."""
    zeros = [0.0] * (hi - lo)
    if blk_valid is not None and not blk_valid.any():
        return {"scale": 1.0, "scope": BLANK_SCOPE, "offset": zeros}
    if base in REL_RAW_BLOCKS:
        return {"scale": 1.0, "scope": "raw", "offset": zeros}
    if base in REL_GLOBAL_BLOCKS:
        value = rel_scales.get(base, 1.0)
        scale[lo:hi] = value
        return {
            "scale": float(value),
            "scope": REL_GLOBAL_SCOPE if base in rel_scales else "unpooled_identity",
            "offset": zeros,
        }
    raise ValueError(
        f"{label!r} lies inside the relative block [{REL_SLICE.start}:{REL_SLICE.stop}] but is "
        f"not one of {REL_GLOBAL_BLOCKS + REL_RAW_BLOCKS}"
    )


def fit_per_channel_block(
    chunk: np.ndarray,
    valid: np.ndarray | None,
    lo: int,
    offset: np.ndarray,
    scale: np.ndarray,
) -> dict[str, Any]:
    """A native block fitted channel by channel: own median and own half q01..q99 span."""
    data = np.asarray(chunk, dtype=np.float64)
    scales: list[float] = []
    offsets: list[float] = []
    floored: list[bool] = []
    blank: list[bool] = []
    for c in range(data.shape[1]):
        column = data[:, c] if valid is None else data[:, c][valid[:, c]]
        column = column[np.isfinite(column)]
        if column.size == 0:
            med, spread, low, empty = 0.0, 1.0, False, True
        else:
            med = float(np.median(column))
            spread = robust_spread(column - med)
            low, empty = bool(spread < DEGENERATE_SPREAD), False
            if low:
                spread = 1.0
        offset[lo + c] = med
        scale[lo + c] = spread
        scales.append(float(spread))
        offsets.append(float(med))
        floored.append(low)
        blank.append(empty)
    return {
        "scope": PER_CHANNEL_SCOPE,
        "scale": scales,
        "offset": offsets,
        "floored": floored,
        "blank": blank,
    }


def frame_distance(position: np.ndarray, reference: np.ndarray) -> float | None:
    """Distance in metres between a member's position median and the reference centre."""
    if len(position) == 0:
        return None
    return float(np.linalg.norm(np.median(position, axis=0) - reference))


def check_rel_offsets_are_zero(name: str, offset: np.ndarray) -> None:
    """Refuse a fit that moved any offset of the relative block away from zero."""
    if not np.any(offset[REL_SLICE] != 0.0):
        return
    moved = [int(c) for c in np.flatnonzero(offset[REL_SLICE])]
    raise AssertionError(
        f"{name}: the relative block must carry offset 0 on every channel, but "
        f"{len(moved)} of them are non-zero (local indices {moved[:8]})"
    )


def fit(
    samples: Mapping[str, np.ndarray],
    specs: Mapping[str, Sequence[Block]],
    pool_per_dataset: int,
    seed: int,
    *,
    provenance: Mapping[str, Any] | None = None,
    pinned: Mapping[str, Any] | None = None,
    masks: Mapping[str, np.ndarray | None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fit one block-affine stats dict per member from its raw rows and ``action_valid`` mask."""
    masks = dict(masks or {})
    specs = {name: [tuple(b) for b in specs[name]] for name in samples}
    for name, blocks in specs.items():
        if not is_aligned_spec(blocks):
            raise ValueError(
                f"{name}: its blocks do not open with the aligned-layout shared prefix"
            )
    valids = {
        name: as_mask(masks.get(name), rows, name) for name, rows in samples.items()
    }
    for name in sorted(specs):
        if valids[name] is None:
            logger.warning(
                "%s is fitted without an action_valid mask; blank channels count as zeros",
                name,
            )
    pos_offset, pos_scale, contributors = global_position_block(
        samples, valids, specs, pool_per_dataset, seed, pinned
    )
    adopted_rel = adopted_rel_scales(pinned)
    rel_scales, rel_contributors = global_rel_scales(
        samples, valids, specs, pool_per_dataset, seed, pinned, adopted_rel
    )

    out: dict[str, dict[str, Any]] = {}
    for name, rows in sorted(samples.items()):
        blocks = specs[name]
        valid = valids[name]
        dim = blocks[-1][2]
        if rows.shape[-1] != dim:
            raise ValueError(
                f"{name}: rows are {rows.shape[-1]} wide but its action spec is {dim}"
            )
        offset = np.zeros(dim, dtype=np.float64)
        scale = np.ones(dim, dtype=np.float64)
        per_block: dict[str, dict[str, Any]] = {}
        shared_hi = shared_width(blocks)
        for label, lo, hi in blocks:
            base = base_label(label)
            blk_valid = None if valid is None else valid[:, lo:hi]
            if in_rel_block(lo, hi):
                per_block[label] = fit_relative_block(
                    label, base, lo, hi, scale, blk_valid, rel_scales
                )
                continue
            if base == GLOBAL_BLOCK and lo < shared_hi:
                if blk_valid is not None and not blk_valid.any():
                    per_block[label] = {"scale": 1.0, "scope": BLANK_SCOPE}
                    continue
                offset[lo:hi] = masked_median(rows[:, lo:hi], blk_valid)
                scale[lo:hi] = pos_scale
                per_block[label] = {
                    "scale": float(pos_scale),
                    "scope": SHARED_POS_SCOPE,
                    "offset": [float(v) for v in offset[lo:hi]],
                }
                continue
            if lo >= shared_hi and base in PER_CHANNEL_NATIVE_BLOCKS:
                per_block[label] = fit_per_channel_block(
                    rows[:, lo:hi], blk_valid, lo, offset, scale
                )
                continue
            if (base in RAW_BLOCKS and lo < shared_hi) or base in RAW_NATIVE_BLOCKS:
                per_block[label] = {"scale": 1.0, "scope": "raw"}
                continue
            chunk = rows[:, lo:hi]
            if blk_valid is not None and not blk_valid.any():
                per_block[label] = {"scale": 1.0, "scope": BLANK_SCOPE}
                continue
            med = masked_median(chunk, blk_valid)
            spread = robust_spread(valid_cells(chunk - med, blk_valid))
            floored = bool(spread < DEGENERATE_SPREAD)
            if floored:
                spread = 1.0
            offset[lo:hi] = med
            scale[lo:hi] = spread
            per_block[label] = {
                "scale": float(spread),
                "scope": "per_dataset",
                "floored": floored,
                "offset": [float(v) for v in np.atleast_1d(med)],
            }
            if base in NATIVE_BLOCKS_NEEDING_A_SPLIT:
                per_block[label]["split_review"] = True
        check_rel_offsets_are_zero(name, offset)
        out[name] = {
            "offset": offset.tolist(),
            "scale": scale.tolist(),
            "method": "block_affine",
            "action_dim": dim,
            "blocks": [{"label": b[0], "start": b[1], "stop": b[2]} for b in blocks],
            "block_scales": per_block,
            "shared_fitted_from": contributors,
            "shared_adopted": name not in contributors,
            "frame_dist_from_reference_m": frame_distance(
                position_rows(rows, valid, blocks), pos_offset
            ),
            "rows_used": int(len(rows)),
            "pool_per_dataset": int(pool_per_dataset),
            "provenance": dict(provenance or {}),
            "rel_scales": {k: float(v) for k, v in sorted(rel_scales.items())},
            "rel_fitted_from": {
                k: list(v) for k, v in sorted(rel_contributors.items())
            },
            "rel_adopted": sorted(adopted_rel),
        }
    return out


def is_identity_affine(blob: Mapping[str, Any]) -> bool:
    """Whether every offset is 0 and every scale is 1."""
    offset = np.asarray(blob["offset"], dtype=np.float64)
    scale = np.asarray(blob["scale"], dtype=np.float64)
    return bool(np.all(offset == 0.0) and np.all(scale == 1.0))
