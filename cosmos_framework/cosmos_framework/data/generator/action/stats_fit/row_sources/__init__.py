# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Row sources: each member's raw aligned-layout action rows, built through the member's reader."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class ShardRef:
    """One unit of coverage of a member: a key stable across runs, its files and its plan."""

    member: str
    key: str
    paths: tuple[str, ...]
    meta: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class RowSource(Protocol):
    """What the extractor needs from a member's row source."""

    member: str
    root: str

    def iter_shards(self) -> Iterable[ShardRef]: ...

    def rows_for_shard(self, ref: ShardRef) -> tuple[np.ndarray, np.ndarray | None]: ...

    def declared_width(self) -> int: ...


def load_source(member: str, root: str, **kwargs: Any) -> RowSource:
    """Build ``member``'s row source over ``root`` and check its width against the member's spec."""
    from ..members import MEMBERS  # noqa: PLC0415

    if member not in MEMBERS:
        raise KeyError(f"{member!r} is not a member; known: {sorted(MEMBERS)}")
    module = importlib.import_module(f"{__name__}.{member}")
    source: RowSource = module.make_source(root, **kwargs)
    check_declared_width(member, source)
    return source


def check_declared_width(member: str, source: RowSource) -> int:
    """Refuse a row source whose declared width differs from the member's action spec."""
    from ..members import expected_width  # noqa: PLC0415

    want = expected_width(member)
    got = int(source.declared_width())
    if got != want:
        raise ValueError(
            f"{source.member}: the row source declares width {got} but its action spec is {want}"
        )
    return want


def sampler_knobs(source: RowSource) -> dict[str, Any]:
    """The source's sampling settings that change which rows are drawn."""
    out: dict[str, Any] = {}
    for attr in (
        "episodes_per_shard",
        "windows_per_episode",
        "window_rows",
        "chunk_length",
        "stride_mode",
        "route",
        "shard_by",
        "split",
        "seed",
    ):
        value = getattr(source, attr, None)
        if callable(value):
            continue
        if isinstance(value, (str, int, float, bool)):
            out[attr] = value
    return out
