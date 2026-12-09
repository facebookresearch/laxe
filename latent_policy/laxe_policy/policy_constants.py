# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Observation-history rule and state width of the Xiaomi-Robotics-1 policy backbone."""

from __future__ import annotations

MODEL_STATE_DIM = 60

OBS_HISTORY = 4
OBS_INTERVAL = 2


def history_indices(
    start: int,
    episode_start: int,
    length: int = OBS_HISTORY,
    interval: int = OBS_INTERVAL,
) -> list[int]:
    """Absolute frame indices for the observation history ending AT `start`."""
    if length < 1:
        raise ValueError(f"length must be >= 1, got {length}")
    if interval < 1:
        raise ValueError(f"interval must be >= 1, got {interval}")
    if start < episode_start:
        raise ValueError(f"start {start} precedes episode_start {episode_start}")
    return [
        max(episode_start, start - (length - 1 - i) * interval) for i in range(length)
    ]
