# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The pin ``action_scale_pin.json``: dataset-equal fit over droid, robocasa365 and robotwin."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .fitter import (
    adopted_rel_scales,
    as_mask,
    base_label,
    Block,
    fit,
    in_rel_block,
    position_rows,
    rel_family_cells,
    SHARED_POS_SCOPE,
)

SHARED_POOL: tuple[str, ...] = ("droid", "robocasa365", "robotwin")
PIN_MEMBER = "robotwin"
PIN_NAME = "action_scale_pin.json"
POOLS: tuple[str, ...] = ("abs_pos", "rel_pos", "rel_joint")
FAMILY_SEED = 42


def family_blocks(blob: Mapping[str, Any], family: str) -> list[tuple[str, int, int]]:
    """The relative blocks of ``family`` (both arms) in a fitted stats dict."""
    return [
        (b["label"], int(b["start"]), int(b["stop"]))
        for b in blob["blocks"]
        if base_label(b["label"]) == family
        and in_rel_block(int(b["start"]), int(b["stop"]))
    ]


def shared_pool_counts(
    samples: Mapping[str, np.ndarray],
    masks: Mapping[str, Any],
    specs: Mapping[str, Sequence[Block]],
    pool: Sequence[str] = SHARED_POOL,
) -> dict[str, dict[str, int]]:
    """Per shared-pool member: valid absolute-position rows and valid relative cells."""
    counts = {}
    for name in pool:
        rows = samples[name]
        blocks = [tuple(b) for b in specs[name]]
        valid = as_mask(masks.get(name), rows, name)
        counts[name] = {
            "abs_pos": int(len(position_rows(rows, valid, blocks))),
            "rel_pos": int(rel_family_cells(rows, valid, blocks, "rel_pos").size),
            "rel_joint": int(rel_family_cells(rows, valid, blocks, "rel_joint").size),
        }
    return counts


def compose_shared_pin(
    samples: Mapping[str, np.ndarray],
    masks: Mapping[str, Any],
    specs: Mapping[str, Sequence[Block]],
    *,
    seed: int = FAMILY_SEED,
    stamp: str = "",
    pool: Sequence[str] = SHARED_POOL,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit the pin: robotwin's abs-pos fit carrying the rel scalars of the two capped rel fits.

    ``pool`` replaces the shared pool (droid, robocasa365, robotwin) when not all three are
    trained; the pin is then the file of robotwin, or of the pool's last member without it.
    """
    members = tuple(pool)
    missing = [name for name in members if name not in samples]
    if missing:
        raise ValueError(f"the shared pool needs {list(members)}; missing {missing}")
    pin_member = PIN_MEMBER if PIN_MEMBER in members else members[-1]
    counts = shared_pool_counts(samples, masks, specs, members)
    caps: dict[str, int] = {}
    for pool in POOLS:
        present = [c[pool] for c in counts.values() if c[pool] > 0]
        if not present:
            raise ValueError(f"no shared-pool member has a valid {pool} cell")
        caps[pool] = min(present)
    shared = {name: samples[name] for name in members}
    shared_masks = {name: masks.get(name) for name in members}
    shared_specs = {name: specs[name] for name in members}
    fits = {
        pool: fit(shared, shared_specs, caps[pool], seed, masks=shared_masks)
        for pool in POOLS
    }
    pin = copy.deepcopy(fits["abs_pos"][pin_member])
    _shared_position_on_left_arm(pin)
    for family in ("rel_pos", "rel_joint"):
        source = fits[family][pin_member]
        value = float(source["rel_scales"][family])
        pin["rel_scales"][family] = value
        pin["rel_fitted_from"][family] = list(source["rel_fitted_from"][family])
        for label, lo, hi in family_blocks(pin, family):
            pin["scale"][lo:hi] = [value] * (hi - lo)
            pin["block_scales"][label]["scale"] = value
    pin["pool_per_dataset"] = caps["abs_pos"]
    note = (
        f"dataset-equal shared-pool fit over {'+'.join(n for n in members)} "
        "(absolute position fitted, "
        f"not adopted); caps abs_pos={caps['abs_pos']} rows, rel_pos={caps['rel_pos']} cells, "
        f"rel_joint={caps['rel_joint']} cells per member; seed {seed}; {pin_member}'s file from the "
        "abs-pos fit carrying the rel_pos / rel_joint scalars of the two capped rel fits"
    )
    pin["provenance"] = {
        "fitted_on": stamp,
        "fitter": "cosmos_framework.data.generator.action.stats_fit.pin",
        "shared_pool": list(members),
        "pool_counts": counts,
        "caps": caps,
        "seed": seed,
    }
    pin["_composed_note"] = note
    check_pin(pin, f"the pin fitted from {list(members)}")
    info = {
        **pin_scalars(pin),
        "caps": caps,
        "pool_counts": counts,
        "contributors": {
            "abs_pos": list(pin["shared_fitted_from"]),
            **{k: list(v) for k, v in pin["rel_fitted_from"].items()},
        },
    }
    return pin, info


def _shared_position_on_left_arm(pin: dict[str, Any]) -> None:
    """Carry the shared position block on the left arm, where the pin's readers look for it.

    A single-arm member (DROID) stores its arm in the right-arm slot and leaves ``left_pos`` blank;
    ``pin_scalars`` and the member fit read the shared scale from ``left_pos`` (``scale[0]``).
    """
    blocks = pin["block_scales"]
    if blocks["left_pos"].get("scope") == SHARED_POS_SCOPE:
        return
    right = blocks.get("right_pos") or {}
    if right.get("scope") != SHARED_POS_SCOPE:
        raise ValueError(
            "the pin member has no arm with a fitted shared position block"
        )
    blocks["left_pos"] = copy.deepcopy(right)
    pin["scale"][0:3] = [float(right["scale"])] * 3
    pin["offset"][0:3] = [float(v) for v in right["offset"]]


def pin_scalars(pin: Mapping[str, Any]) -> dict[str, float]:
    """The shared absolute-position scale and the two relative scalars a pin carries."""
    return {
        "abs_pos": float(pin["block_scales"]["left_pos"]["scale"]),
        "rel_pos": float(pin["rel_scales"]["rel_pos"]),
        "rel_joint": float(pin["rel_scales"]["rel_joint"]),
    }


def check_pin(pin: Mapping[str, Any], where: str) -> dict[str, float]:
    """Refuse a pin file that cannot hand on the shared scale and both relative scalars."""
    problems: list[str] = []
    try:
        scalars = pin_scalars(pin)
        left_pos = pin["block_scales"]["left_pos"]
        if pin.get("method") != "block_affine":
            problems.append(f"method is {pin.get('method')!r}, not 'block_affine'")
        if left_pos.get("scope") != SHARED_POS_SCOPE:
            problems.append(
                f"left_pos has scope {left_pos.get('scope')!r}, not {SHARED_POS_SCOPE!r}"
            )
        if float(pin["scale"][0]) != scalars["abs_pos"]:
            problems.append("scale[0] differs from block_scales.left_pos.scale")
        offset = [float(v) for v in pin["offset"][0:3]]
        if len(offset) != 3 or not all(math.isfinite(v) for v in offset):
            problems.append("offset[0:3] is not three finite numbers")
        adopted = adopted_rel_scales(pin)
        for family in ("rel_pos", "rel_joint"):
            if adopted.get(family) != scalars[family]:
                problems.append(
                    f"{family} is not carried by its relative blocks with scope 'global_rel_scale'"
                )
        if not all(math.isfinite(v) and v > 0.0 for v in scalars.values()):
            problems.append(f"non-positive or non-finite pinned scalars {scalars}")
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{where}: not a usable pin file ({type(exc).__name__}: {exc})"
        ) from exc
    if problems:
        raise ValueError(f"{where}: not a usable pin file: " + "; ".join(problems))
    return scalars


def load_pin(path: str | Path) -> tuple[dict[str, Any], dict[str, float]]:
    """A pin file and its three scalars, checked."""
    pin = json.loads(Path(path).read_text())
    return pin, check_pin(pin, str(path))
