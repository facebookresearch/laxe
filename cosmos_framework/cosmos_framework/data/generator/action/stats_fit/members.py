# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The aligned-layout members, with each one's reader module and stats file name."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Sequence

from .fitter import Block, REL_SLICE, SHARED_ACTION_BLOCKS

DATASETS_PACKAGE = "cosmos_framework.data.generator.action.datasets"

PER_SHARD = "per_shard"
WHOLE_ROOT = "whole_root"
SLICED = "sliced"


@dataclass(frozen=True)
class MemberSpec:
    """One member: reader module, component factory, stats file name and extraction schedule."""

    reader_module: str
    components: str
    stats_file: str
    schedule: str = PER_SHARD
    slices: int = 0


MEMBERS: dict[str, MemberSpec] = {
    "droid": MemberSpec(
        "droid_aligned_dataset", "droid_aligned_components", "droid_aligned_stats.json"
    ),
    "robocasa365": MemberSpec(
        "robocasa365_aligned_dataset",
        "robocasa365_aligned_components",
        "robocasa365_aligned_stats.json",
        schedule=SLICED,
        slices=36,
    ),
    "robotwin": MemberSpec(
        "robotwin_aligned_dataset",
        "robotwin_aligned_components",
        "robotwin_aligned_stats.json",
        schedule=WHOLE_ROOT,
    ),
    "egodex": MemberSpec(
        "egodex_aligned_dataset",
        "egodex_aligned_components",
        "egodex_aligned_stats.json",
    ),
    "interna1": MemberSpec(
        "interna1_aligned_dataset",
        "interna1_aligned_components",
        "interna1_aligned_stats.json",
    ),
    "robocoin": MemberSpec(
        "robocoin_aligned_dataset",
        "robocoin_aligned_components",
        "robocoin_aligned_stats.json",
    ),
    "robodojo_sim": MemberSpec(
        "robodojo_sim_aligned_dataset",
        "robodojo_sim_aligned_components",
        "robodojo_sim_aligned_stats.json",
        schedule=WHOLE_ROOT,
    ),
    "robodojo_real": MemberSpec(
        "robodojo_real_aligned_dataset",
        "robodojo_real_aligned_components",
        "robodojo_real_aligned_stats.json",
        schedule=WHOLE_ROOT,
    ),
    "libero": MemberSpec(
        "libero_aligned_dataset",
        "libero_aligned_components",
        "libero_aligned_stats.json",
        schedule=WHOLE_ROOT,
    ),
    "oxe_bridge": MemberSpec(
        "oxe_bridge_aligned_dataset",
        "oxe_bridge_aligned_components",
        "oxe_bridge_aligned_stats.json",
    ),
    "human2robot": MemberSpec(
        "human2robot_aligned_dataset",
        "human2robot_aligned_components",
        "human2robot_aligned_stats.json",
        schedule=WHOLE_ROOT,
    ),
    "robomind_agilex": MemberSpec(
        "robomind_agilex_aligned_dataset",
        "robomind_agilex_aligned_components",
        "robomind_agilex_aligned_stats.json",
    ),
    "agibot": MemberSpec(
        "agibot_aligned_dataset",
        "agibot_aligned_components",
        "agibot_aligned_stats.json",
    ),
    "robomind_tienkung": MemberSpec(
        "robomind_tienkung_aligned_dataset",
        "robomind_tienkung_aligned_components",
        "robomind_tienkung_aligned_stats.json",
    ),
    "robomind_ur": MemberSpec(
        "robomind_ur_aligned_dataset",
        "robomind_ur_aligned_components",
        "robomind_ur_aligned_stats.json",
    ),
    "robomind_franka_1rgb": MemberSpec(
        "robomind_franka_1rgb_aligned_dataset",
        "robomind_franka_1rgb_aligned_components",
        "robomind_franka_1rgb_aligned_stats.json",
    ),
    "robomind_franka_3rgb": MemberSpec(
        "robomind_franka_3rgb_aligned_dataset",
        "robomind_franka_3rgb_aligned_components",
        "robomind_franka_3rgb_aligned_stats.json",
    ),
    "robotwin_humangen": MemberSpec(
        "robotwin_humangen_aligned_dataset",
        "robotwin_humangen_aligned_components",
        "robotwin_humangen_aligned_stats.json",
        schedule=WHOLE_ROOT,
    ),
}

# Members whose actions are permanently blank/masked (action_normalization=None) and need no stats file.
UNNORMALIZED_MEMBERS: frozenset[str] = frozenset({"humangen_human"})


def fit_name(member: str) -> str:
    """The canonical name a member's rows and fitted stats carry."""
    return member


def member_of(name: str) -> str:
    """The table key for a fitted name."""
    return name


def action_blocks(components: Sequence[Any]) -> list[Block]:
    """``[(label, start, stop)]``, one entry per action-spec component, in channel order."""
    out: list[Block] = []
    start = 0
    for component in components:
        names = component.names()
        if not names:
            continue
        label = names[0].rsplit("_", 1)[0] if len(names) > 1 else names[0]
        out.append((label, start, start + len(names)))
        start += len(names)
    return out


def reader_module(member: str) -> Any:
    """The member's reader module."""
    return importlib.import_module(
        f"{DATASETS_PACKAGE}.{MEMBERS[member].reader_module}"
    )


def blocks_for(member: str) -> list[Block]:
    """The member's action blocks, from its reader's component factory."""
    factory = getattr(reader_module(member), MEMBERS[member].components)
    return action_blocks(factory())


def expected_width(member: str) -> int:
    """The member's total action width."""
    return blocks_for(member)[-1][2]


def check_layout() -> None:
    """Refuse a reader package whose aligned-layout shared prefix differs from the fitter's."""
    layout = importlib.import_module(f"{DATASETS_PACKAGE}.aligned_action")
    prefix = tuple(action_blocks(layout.shared_spec_blocks()))
    if prefix != SHARED_ACTION_BLOCKS or layout.REL_SLICE != REL_SLICE:
        raise ValueError(
            f"the readers' aligned-layout prefix {prefix} / {layout.REL_SLICE} differs from the "
            f"fitter's {SHARED_ACTION_BLOCKS} / {REL_SLICE}"
        )
