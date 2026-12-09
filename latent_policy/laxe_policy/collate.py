# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Portions of this file are adapted from Xiaomi-Robotics-1
# (Copyright (C) 2026 Xiaomi Corporation), licensed under the Apache License 2.0.

"""Packing of tokenized samples into one sequence.

Which samples fit under the token cap, each sample's segment boundaries, and its `<z_k>` rows.
"""

from __future__ import annotations

from dataclasses import dataclass

from laxe_policy.latent_tokens import LATENT_END_ID, LATENT_START_ID


@dataclass
class PackResult:
    """What `plan_pack` decided."""

    kept: list[int]
    dropped: list[int]
    total_tokens: int
    n_predropped: int = 0

    @property
    def n_offered(self) -> int:
        return len(self.kept) + len(self.dropped) + self.n_predropped

    @property
    def keep_fraction(self) -> float:
        return len(self.kept) / self.n_offered if self.n_offered else 0.0


def plan_pack(lengths: list[int], max_length: int) -> PackResult:
    """XR-1's accumulate-and-skip rule: keep samples, in order, while the total fits in `max_length`."""
    kept: list[int] = []
    dropped: list[int] = []
    total = 0
    for i, n in enumerate(lengths):
        if total + n > max_length:
            dropped.append(i)
            continue
        kept.append(i)
        total += n
    return PackResult(kept=kept, dropped=dropped, total_tokens=total)


def assert_keep_fraction(
    result: PackResult, floor: float, where: str = "collate"
) -> None:
    """Refuse a batch that quietly lost more than `floor` of its samples."""
    if result.n_offered == 0:
        raise ValueError(f"{where}: an empty batch reached the collate")
    if result.keep_fraction < floor:
        raise ValueError(
            f"{where}: only {len(result.kept)}/{result.n_offered} samples fit within the token "
            f"cap ({result.keep_fraction:.0%} < floor {floor:.0%}), so the effective batch is "
            f"{len(result.kept)}, not {result.n_offered}. Raise data.params.max_length or lower "
            "data.params.batch_size."
        )


def summarise(result: PackResult) -> dict[str, float | int]:
    """Packing statistics of one batch, logged with the loss."""
    return {
        "collate/offered": result.n_offered,
        "collate/kept": len(result.kept),
        "collate/dropped": len(result.dropped),
        "collate/decode_failed": result.n_predropped,
        "collate/keep_fraction": round(result.keep_fraction, 4),
        "collate/total_tokens": result.total_tokens,
    }


IM_START_ID = 151644
STATE_ID = 151670
LATENT_LO, LATENT_HI = LATENT_START_ID, LATENT_END_ID - 1


def condition_boundary(
    ids: list[int],
    im_start_id: int = IM_START_ID,
    state_id: int = STATE_ID,
) -> int:
    """The LOCAL index of the last `<|im_start|>` before the first `<state>`."""
    try:
        first_state = ids.index(state_id)
    except ValueError:
        raise ValueError(
            "no <state> token in the sequence, so the action-conditioning turn cannot be "
            "located."
        ) from None
    starts = [i for i, t in enumerate(ids[:first_state]) if t == im_start_id]
    if not starts:
        raise ValueError("cannot locate the action-conditioning turn")
    return starts[-1]


def latent_positions(
    ids: list[int], lo: int = LATENT_LO, hi: int = LATENT_HI
) -> list[int]:
    """LOCAL indices of this sample's `<z_k>` rows, verified to be one ordered contiguous run."""
    pos = [i for i, t in enumerate(ids) if lo <= t <= hi]
    if not pos:
        raise ValueError("no <z_k> tokens in the sequence")
    if pos != list(range(pos[0], pos[0] + len(pos))):
        raise ValueError(f"the latent block is not contiguous: positions {pos}")
    if [ids[p] - lo for p in pos] != list(range(len(pos))):
        raise ValueError(
            f"latent indices are out of order: {[ids[p] - lo for p in pos]}. The readout gathers "
            "by POSITION, so a permutation regresses each latent against the wrong hidden state."
        )
    return pos


@dataclass
class PackedGeometry:
    """Everything downstream needs to index into the concatenated sequence."""

    offsets: list[int]
    action_segments: list[tuple[int, int]]
    condition_segments: list[tuple[int, int]]
    latent_rows: list[list[int]]

    @property
    def total_tokens(self) -> int:
        return self.offsets[-1]


def build_geometry(
    sequences: list[list[int]],
    lo: int = LATENT_LO,
    hi: int = LATENT_HI,
) -> PackedGeometry:
    """Segment boundaries and readout rows for a list of already-tokenized samples."""
    if not sequences:
        raise ValueError("no sequences to pack")
    offsets = [0]
    for ids in sequences:
        offsets.append(offsets[-1] + len(ids))
    action_segments = list(zip(offsets[:-1], offsets[1:]))
    condition_segments = [
        (offsets[i], offsets[i] + condition_boundary(ids))
        for i, ids in enumerate(sequences)
    ]
    latent_rows = [
        [offsets[i] + p for p in latent_positions(ids, lo=lo, hi=hi)]
        for i, ids in enumerate(sequences)
    ]
    return PackedGeometry(
        offsets=offsets,
        action_segments=action_segments,
        condition_segments=condition_segments,
        latent_rows=latent_rows,
    )


def assert_geometry_sane(geo: PackedGeometry, n_latent: int) -> None:
    """Structural invariants that a wrong offset breaks and nothing else reports."""
    for i, (lo, hi) in enumerate(geo.action_segments):
        if not lo < hi:
            raise ValueError(f"sample {i} has an empty action segment {(lo, hi)}")
        c_lo, c_hi = geo.condition_segments[i]
        if c_lo != lo:
            raise ValueError(
                f"sample {i}: conditioning segment starts at {c_lo}, not at the sample start {lo}"
            )
        if not c_lo <= c_hi <= hi:
            raise ValueError(
                f"sample {i}: conditioning segment {(c_lo, c_hi)} escapes its sample {(lo, hi)}; "
                "the vision-language half would condition on a NEIGHBOUR's tokens."
            )
        rows = geo.latent_rows[i]
        if len(rows) != n_latent:
            raise ValueError(
                f"sample {i} has {len(rows)} latent rows, expected {n_latent}"
            )
        if not all(lo <= r < hi for r in rows):
            raise ValueError(
                f"sample {i}: latent rows {rows} fall outside its span {(lo, hi)}; the readout "
                "would gather another sample's hidden states."
            )
        if any(r <= c_hi for r in rows):
            raise ValueError(
                f"sample {i}: a latent row is inside the conditioning prefix, which means the "
                "answer turn was placed before the state turn."
            )
