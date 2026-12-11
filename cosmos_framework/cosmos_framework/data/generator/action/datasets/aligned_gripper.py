# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Aligned-layout gripper intent: the one definition of shared channels 9/19, and the per-member rules."""

from __future__ import annotations

from collections import deque, OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Union

import numpy as np


@dataclass(frozen=True)
class Threshold:
    """``c = x >= thr``."""

    thr: float = 0.5


SCHMITT_RELEASE_FALL: float = 0.10


@dataclass(frozen=True)
class Schmitt:
    """Hysteresis on an analogue COMMAND: on at ``x >= on``, off at ``x <= off``, hold between."""

    on: float
    off: float
    fall: float | None = None

    def __post_init__(self) -> None:
        if not self.off < self.on:
            raise ValueError(f"Schmitt needs off < on; got on={self.on} off={self.off}")
        if self.fall is not None and not self.fall > 0:
            raise ValueError(f"Schmitt fall must be > 0; got {self.fall}")


@dataclass(frozen=True)
class Rise:
    """Edge latch on a MEASURED closure: set on a rise of ``delta`` over the last ``window`` frames."""

    delta: float
    window: int
    open_level: float | None = None
    open_frames: int | None = None

    def __post_init__(self) -> None:
        if self.delta <= 0 or self.window < 1:
            raise ValueError(f"Rise needs delta > 0 and window >= 1; got {self}")
        if (self.open_level is None) != (self.open_frames is None):
            raise ValueError("Rise guard needs open_level and open_frames together")


@dataclass(frozen=True)
class Direction:
    """Direction latch on a COMMANDED ramp: 1 while it rises, 0 while it falls, hold on plateaus."""

    eps: float = 1e-3


Rule = Union[Threshold, Schmitt, Rise, Direction]


class IntentLatch:
    """One episode's intent, one sample at a time."""

    def __init__(self, rule: Rule, *, init: bool, x_prev: float | None = None) -> None:
        if not isinstance(rule, (Threshold, Schmitt, Rise, Direction)):
            raise TypeError(f"unknown intent rule {rule!r}")
        self.rule = rule
        self.state = int(bool(init))
        self._prev = None if x_prev is None or np.isnan(x_prev) else float(x_prev)
        self._buf: deque[float] = deque(
            maxlen=rule.window + 1 if isinstance(rule, Rise) else 1
        )
        if isinstance(rule, Rise) and self._prev is not None:
            self._buf.append(self._prev)
        self._open_run = 0
        self._peak: float | None = None
        self._trough: float | None = None
        self._fell = False

    def step(self, x: float) -> int:
        x = float(x)
        if np.isnan(x):
            return self.state
        rule = self.rule
        if isinstance(rule, Threshold):
            self.state = int(x >= rule.thr)
        elif isinstance(rule, Schmitt) and rule.fall is not None:
            self._step_schmitt_fall(rule, x)
        elif isinstance(rule, Schmitt):
            if x >= rule.on:
                self.state = 1
            elif x <= rule.off:
                self.state = 0
        elif isinstance(rule, Rise):
            self._buf.append(x)
            if x - min(self._buf) >= rule.delta:
                self.state = 1
            elif max(self._buf) - x >= rule.delta:
                self.state = 0
            if rule.open_level is not None:
                self._open_run = self._open_run + 1 if x <= rule.open_level else 0
                if self._open_run > int(rule.open_frames or 0):
                    self.state = 0
        else:
            if self._prev is not None:
                if x > self._prev + rule.eps:
                    self.state = 1
                elif x < self._prev - rule.eps:
                    self.state = 0
            self._prev = x
        return self.state

    def _step_schmitt_fall(self, rule: Schmitt, x: float) -> None:
        fall = float(rule.fall or 0.0)
        if self.state == 1:
            self._peak = x if self._peak is None else max(self._peak, x)
            if x <= rule.off or self._peak - x >= fall:
                self.state, self._fell, self._trough, self._peak = (
                    0,
                    x > rule.off,
                    x,
                    None,
                )
            return
        self._trough = x if self._trough is None else min(self._trough, x)
        if x <= rule.off:
            self._fell = False
        if x >= rule.on and (not self._fell or x - self._trough >= fall):
            self.state, self._fell, self._peak, self._trough = 1, False, x, None


def episode_intent(
    x: Any, rule: Rule, *, init: bool, x_prev: float | None = None
) -> np.ndarray:
    """``[L]`` int8 intent for ONE episode, frames in order: :class:`IntentLatch` stepped over ``x``."""
    values = np.asarray(x, dtype=np.float64).reshape(-1)
    if isinstance(rule, Threshold):
        out = (values >= rule.thr).astype(np.int8)
        nan = np.isnan(values)
        if nan.any():
            cur = int(bool(init))
            for t in range(values.shape[0]):
                cur = cur if nan[t] else int(out[t])
                out[t] = cur
        return out
    latch = IntentLatch(rule, init=init, x_prev=x_prev)
    return np.fromiter(
        (latch.step(v) for v in values), dtype=np.int8, count=values.shape[0]
    )


def intent_at(c: np.ndarray, frames: Any, *, init: bool) -> np.ndarray:
    """``c`` at episode-relative ``frames`` as float32; a frame ``< 0`` (before the episode) is ``init``."""
    idx = np.asarray(frames, dtype=np.int64).reshape(-1)
    c = np.asarray(c).reshape(-1)
    if idx.size and int(idx.max()) >= c.shape[0]:
        raise IndexError(
            f"frame {int(idx.max())} is past the episode's {c.shape[0]} frames"
        )
    out = np.where(idx < 0, float(bool(init)), 0.0).astype(np.float32)
    live = idx >= 0
    out[live] = c[idx[live]].astype(np.float32)
    return out


class EpisodeIntentCache:
    """A bounded LRU of ``key -> per-episode intent`` (an array, or ``(intent, init)``); one entry per episode per worker."""

    def __init__(self, maxsize: int = 4096) -> None:
        self._maxsize = int(maxsize)
        self._d: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any, build: Callable[[], Any]) -> Any:
        hit = self._d.get(key)
        if hit is not None:
            self._d.move_to_end(key)
            return hit
        value = build()
        self._d[key] = value
        while len(self._d) > self._maxsize:
            self._d.popitem(last=False)
        return value

    def __len__(self) -> int:
        return len(self._d)


__all__ = [
    "SCHMITT_RELEASE_FALL",
    "Direction",
    "EpisodeIntentCache",
    "IntentLatch",
    "Rise",
    "Rule",
    "Schmitt",
    "Threshold",
    "episode_intent",
    "intent_at",
]
