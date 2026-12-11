# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Helpers shared by the row sources."""

from __future__ import annotations

import hashlib
import importlib
from typing import Any

import numpy as np

DATASETS_PACKAGE = "cosmos_framework.data.generator.action.datasets"


def datasets_module(name: str) -> Any:
    """A reader module, imported on first use."""
    return importlib.import_module(f"{DATASETS_PACKAGE}.{name}")


def episode_seed(seed: int, *parts: Any) -> int:
    """A process-independent seed for one episode of one shard."""
    text = "|".join(str(p) for p in (seed, *parts))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def spread_indices(count: int, wanted: int) -> list[int]:
    """``wanted`` indices spread evenly across ``range(count)``, ends included."""
    if count <= 0 or wanted <= 0:
        return []
    if wanted >= count:
        return list(range(count))
    if wanted == 1:
        return [0]
    return sorted({int(round(i * (count - 1) / (wanted - 1))) for i in range(wanted)})


def spread_then_rest(n_items: int, wanted: int) -> list[int]:
    """Indices ``0..n_items-1``: evenly spread picks first, the remainder after."""
    if n_items <= 0:
        return []
    k = max(1, min(int(wanted), n_items))
    picks = [round(i * (n_items - 1) / max(k - 1, 1)) for i in range(k)]
    seen: dict[int, None] = {}
    for i in [*picks, *range(n_items)]:
        seen.setdefault(int(i), None)
    return list(seen)


def empty_rows(width: int) -> tuple[np.ndarray, None]:
    """A shard that yields no rows."""
    return np.zeros((0, width), np.float32), None


def stack_rows(
    values: list[np.ndarray], valids: list[np.ndarray], width: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """Concatenated float32 rows and ``action_valid``, or an empty shard."""
    if not values:
        return empty_rows(width)
    return (
        np.concatenate(values).astype(np.float32),
        np.concatenate(valids).astype(np.float32),
    )


def raw_reader(cls: type, root: str, **kwargs: Any) -> Any:
    """``cls`` over ``root`` emitting raw, unnormalized actions."""
    if kwargs.get("action_normalization") is not None:
        raise ValueError("row sources read raw rows; action_normalization must be None")
    return cls(str(root), **{**kwargs, "action_normalization": None})


def action_only(cls: type) -> type:
    """``cls`` with its video-decoder setup skipped; actions do not decode frames."""

    class ActionOnly(cls):
        def _patch_decoder_cache(self) -> None:
            return

    return ActionOnly
