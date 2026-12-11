# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-window and per-key tables stored as numpy columns."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from itertools import chain as _ichain
from typing import Any

import numpy as np

_I32_MIN, _I32_MAX = -(2**31), 2**31 - 1
_ITER_CHUNK = 65536


def compact_int(a: Any) -> np.ndarray:
    """`a` as a 1-D integer array, int32 when every value fits, else int64."""
    arr = np.asarray(a)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.int32)
    if arr.dtype.kind not in "iu":
        if arr.dtype.kind == "b":
            arr = arr.astype(np.int64)
        else:
            raise TypeError(f"expected an integer column, got dtype {arr.dtype}")
    lo, hi = int(arr.min()), int(arr.max())
    if _I32_MIN <= lo and hi <= _I32_MAX:
        return arr.astype(np.int32, copy=False)
    return arr.astype(np.int64, copy=False)


def _as_int(x: Any) -> int | None:
    """`x` as an int when a dict keyed by ints would match it (ints, numpy ints, integral floats)."""
    try:
        return operator.index(x)
    except TypeError:
        pass
    try:
        i = int(x)
    except (TypeError, ValueError, OverflowError):
        return None
    return i if i == x else None


def key_columns(keys: Any) -> tuple[np.ndarray, np.ndarray]:
    """`(episode, start)` int64 columns of window keys -- a `WindowKeys` or any pair sequence."""
    if isinstance(keys, WindowKeys):
        return (
            np.asarray(keys.episode, dtype=np.int64),
            np.asarray(keys.start, dtype=np.int64),
        )
    n = len(keys)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    flat = np.fromiter(
        (int(v) for v in _ichain.from_iterable(keys)), dtype=np.int64, count=2 * n
    ).reshape(n, 2)
    return np.ascontiguousarray(flat[:, 0]), np.ascontiguousarray(flat[:, 1])


class WindowKeys(Sequence):
    """Extracted-latent `(episode, start)` keys as two int columns."""

    __slots__ = ("episode", "start")

    def __init__(self, episode: Any, start: Any) -> None:
        ep = np.asarray(episode)
        st = np.asarray(start)
        if ep.shape != st.shape or ep.ndim != 1:
            raise ValueError(
                f"episode/start must be equal-length 1-D columns, got {ep.shape} and {st.shape}"
            )
        for name, col in (("episode", ep), ("start", st)):
            if col.size and col.dtype.kind not in "iu":
                raise TypeError(f"{name} column must be integer, got {col.dtype}")
        self.episode = ep
        self.start = st

    def __len__(self) -> int:
        return int(self.episode.shape[0])

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return list(
                zip(self.episode[i].tolist(), self.start[i].tolist(), strict=True)
            )
        j = operator.index(i)
        return (int(self.episode[j]), int(self.start[j]))

    def __iter__(self) -> Any:
        n = len(self)
        for s in range(0, n, _ITER_CHUNK):
            yield from zip(
                self.episode[s : s + _ITER_CHUNK].tolist(),
                self.start[s : s + _ITER_CHUNK].tolist(),
                strict=True,
            )

    def __contains__(self, key: Any) -> bool:
        try:
            e, s = key
            e, s = int(e), int(s)
        except (TypeError, ValueError):
            return False
        return bool(np.any((self.episode == e) & (self.start == s)))

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, WindowKeys):
            return bool(
                np.array_equal(self.episode, other.episode)
                and np.array_equal(self.start, other.start)
            )
        if isinstance(other, (list, tuple)):
            return len(other) == len(self) and all(
                a == tuple(b) for a, b in zip(self, other)
            )
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        """`[N, 2]` int64, as `np.asarray` gives for a list of `(episode, start)` pairs."""
        out = np.stack(
            [
                np.asarray(self.episode, dtype=np.int64),
                np.asarray(self.start, dtype=np.int64),
            ],
            axis=1,
        ).reshape(-1, 2)
        return out if dtype is None else out.astype(dtype)

    def __reduce__(self) -> Any:
        return (WindowKeys, (self.episode, self.start))

    def __repr__(self) -> str:
        return (
            f"WindowKeys({len(self):,} keys, {self.episode.dtype}/{self.start.dtype})"
        )

    @property
    def nbytes(self) -> int:
        return int(self.episode.nbytes + self.start.nbytes)


class KeyIndex:
    """`(episode, start) -> row` lookup over sorted int columns, with a dict-like interface."""

    __slots__ = (
        "_codes",
        "_order",
        "_ep_min",
        "_st_min",
        "_ep_max",
        "_st_max",
        "_span",
        "_n_unique",
    )

    def __init__(self, episode: Any, start: Any) -> None:
        ep = np.asarray(episode, dtype=np.int64)
        st = np.asarray(start, dtype=np.int64)
        if ep.shape != st.shape or ep.ndim != 1:
            raise ValueError(
                f"episode/start must be equal-length 1-D columns, got {ep.shape} and {st.shape}"
            )
        n = int(ep.shape[0])
        if n == 0:
            self._ep_min = self._st_min = 0
            self._ep_max = self._st_max = -1
            self._span = 1
            self._codes = np.zeros(0, dtype=np.int64)
            self._order = np.zeros(0, dtype=np.int32)
            self._n_unique = 0
            return
        self._ep_min, self._ep_max = int(ep.min()), int(ep.max())
        self._st_min, self._st_max = int(st.min()), int(st.max())
        self._span = self._st_max - self._st_min + 1
        if (self._ep_max - self._ep_min + 1) * self._span >= 2**63:
            raise ValueError(
                f"key ranges too wide for an int64 code: episodes [{self._ep_min}, "
                f"{self._ep_max}], starts [{self._st_min}, {self._st_max}]"
            )
        codes = (ep - self._ep_min) * self._span + (st - self._st_min)
        order = np.argsort(codes, kind="stable")
        self._codes = codes[order]
        self._order = order.astype(np.int32) if n <= _I32_MAX else order
        self._n_unique = int(1 + np.count_nonzero(np.diff(self._codes))) if n else 0

    @classmethod
    def from_keys(cls, keys: Any) -> "KeyIndex":
        ep, st = key_columns(keys)
        return cls(ep, st)

    def _code(self, key: Any) -> int | None:
        try:
            e, s = key
        except (TypeError, ValueError):
            return None
        e, s = _as_int(e), _as_int(s)
        if e is None or s is None:
            return None
        if not (
            self._ep_min <= e <= self._ep_max and self._st_min <= s <= self._st_max
        ):
            return None
        return (e - self._ep_min) * self._span + (s - self._st_min)

    def get(self, key: Any, default: Any = None) -> Any:
        c = self._code(key)
        if c is None:
            return default
        j = int(np.searchsorted(self._codes, c, side="right")) - 1
        if j < 0 or int(self._codes[j]) != c:
            return default
        return int(self._order[j])

    def __getitem__(self, key: Any) -> int:
        row = self.get(key)
        if row is None:
            raise KeyError(key)
        return row

    def __contains__(self, key: Any) -> bool:
        return self.get(key) is not None

    def __len__(self) -> int:
        """Distinct keys, as `len(dict)` would report."""
        return self._n_unique

    def __iter__(self) -> Any:
        raise TypeError(
            "KeyIndex is not iterable; look keys up with [key] / .get / `in`, or use the "
            "latent store's own key columns"
        )

    def rows_for(self, episode: Any, start: Any) -> np.ndarray:
        """Vectorised `.get`: an int64 row per `(episode[i], start[i])`, -1 where absent."""
        ep = np.asarray(episode, dtype=np.int64)
        st = np.asarray(start, dtype=np.int64)
        out = np.full(ep.shape, -1, dtype=np.int64)
        if not ep.size or not self._codes.size:
            return out
        ok = (
            (ep >= self._ep_min)
            & (ep <= self._ep_max)
            & (st >= self._st_min)
            & (st <= self._st_max)
        )
        if not ok.any():
            return out
        c = (ep[ok] - self._ep_min) * self._span + (st[ok] - self._st_min)
        j = np.searchsorted(self._codes, c, side="right") - 1
        jc = np.clip(j, 0, None)
        hit = (j >= 0) & (self._codes[jc] == c)
        rows = np.where(hit, self._order[jc].astype(np.int64), -1)
        out[ok] = rows
        return out

    def __reduce__(self) -> Any:
        state = {k: getattr(self, k) for k in self.__slots__}
        return (_rebuild_key_index, (state,))

    def __repr__(self) -> str:
        return (
            f"KeyIndex({self._codes.shape[0]:,} rows, {self._n_unique:,} distinct keys)"
        )

    @property
    def nbytes(self) -> int:
        return int(self._codes.nbytes + self._order.nbytes)


def _rebuild_key_index(state: dict) -> KeyIndex:
    obj = KeyIndex.__new__(KeyIndex)
    for k, v in state.items():
        setattr(obj, k, v)
    return obj


class WindowTable(Sequence):
    """A dataset's windows as int columns; `[i]` builds the window NamedTuple."""

    __slots__ = ("_cls", "_cols", "_n")

    def __init__(self, cls: type, columns: Any) -> None:
        fields = tuple(cls._fields)
        if isinstance(columns, dict):
            missing = [f for f in fields if f not in columns]
            if missing:
                raise ValueError(f"{cls.__name__} columns missing {missing}")
            cols = [columns[f] for f in fields]
        else:
            cols = list(columns)
        if len(cols) != len(fields):
            raise ValueError(
                f"{cls.__name__} has {len(fields)} fields {fields}, got {len(cols)} columns"
            )
        cols = [compact_int(c) for c in cols]
        n = int(cols[0].shape[0]) if cols else 0
        if any(int(c.shape[0]) != n for c in cols):
            raise ValueError(
                f"{cls.__name__} columns disagree in length: {[int(c.shape[0]) for c in cols]}"
            )
        for c in cols:
            c.flags.writeable = False
        self._cls = cls
        self._cols = tuple(cols)
        self._n = n

    @property
    def window_type(self) -> type:
        return self._cls

    def column(self, name: str) -> np.ndarray:
        """The read-only column for field `name`."""
        return self._cols[self._cls._fields.index(name)]

    def __len__(self) -> int:
        return self._n

    def _row(self, j: int) -> Any:
        return self._cls(*[int(c[j]) for c in self._cols])

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return [self._row(j) for j in range(*i.indices(self._n))]
        j = operator.index(i)
        if j < 0:
            j += self._n
        if not 0 <= j < self._n:
            raise IndexError(f"window {i} out of range for {self._n}")
        return self._row(j)

    def __iter__(self) -> Any:
        make = self._cls._make
        for s in range(0, self._n, _ITER_CHUNK):
            for vals in zip(*[c[s : s + _ITER_CHUNK].tolist() for c in self._cols]):
                yield make(vals)

    def take(self, idx: Any) -> "WindowTable":
        """The windows at `idx` (an int index array or a boolean mask), in that order."""
        idx = np.asarray(idx)
        return WindowTable(self._cls, [c[idx] for c in self._cols])

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, WindowTable):
            return (
                self._cls is other._cls
                and self._n == other._n
                and all(np.array_equal(a, b) for a, b in zip(self._cols, other._cols))
            )
        if isinstance(other, (list, tuple)):
            return len(other) == self._n and all(a == b for a, b in zip(self, other))
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]

    def __reduce__(self) -> Any:
        return (WindowTable, (self._cls, list(self._cols)))

    def __repr__(self) -> str:
        return f"WindowTable({self._cls.__name__}, {self._n:,} windows)"

    @property
    def nbytes(self) -> int:
        return int(sum(c.nbytes for c in self._cols))


def window_episodes(windows: Any) -> np.ndarray:
    """The `episode` field of every window, as an int64 array (any window sequence)."""
    if isinstance(windows, WindowTable):
        return np.asarray(windows.column("episode"), dtype=np.int64)
    return np.fromiter(
        (int(w.episode) for w in windows), dtype=np.int64, count=len(windows)
    )
