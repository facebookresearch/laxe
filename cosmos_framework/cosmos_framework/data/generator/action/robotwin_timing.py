# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The PHYSICAL frame rate of the RoboTwin 2.0 corpus."""

from __future__ import annotations

ROBOTWIN_SIM_HZ: float = 250.0
ROBOTWIN_SAVE_FREQ: int = 15
ROBOTWIN_PHYSICAL_FPS: float = ROBOTWIN_SIM_HZ / ROBOTWIN_SAVE_FREQ

__all__ = [
    "ROBOTWIN_PHYSICAL_FPS",
    "ROBOTWIN_SAVE_FREQ",
    "ROBOTWIN_SIM_HZ",
]
