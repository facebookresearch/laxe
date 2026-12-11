# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Extracted latents written by `laxe_policy.extract_latents`: index, manifest and checks.

An extracted-latents directory holds, per shard, `z_full_shard{S}_part{P}.npz` parts with their
`.keys.json` sidecars and one `stats_shard{S}.json` manifest. Build its one-file index once,
after extraction:

    python -m laxe_policy.latent_index LATENTS_DIR

`load_latents` reads the latents through the index without opening every part, and the `assert_*`
checks refuse extracted latents with missing, duplicated or inconsistent windows.
"""

from __future__ import annotations

import argparse
import atexit
import collections
import glob
import json
import os
import struct
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, BinaryIO

import numpy as np
from laxe_policy.latent_tokens import NUM_LATENT_TOKENS
from laxe_policy.window_table import WindowKeys

LATENT_DIM = 4096

PART_PATTERN = "z_full_shard*_part*.npz"
STATS_PATTERN = "stats_shard*.json"
SIDECAR_SUFFIX = ".keys.json"
INDEX_FILENAME = "latent_index.npz"

# Threads that read part headers when the index is built.
_IO_WORKERS = min(8, os.cpu_count() or 1)
# Cap open part-file descriptors per process so large stores stay well below ulimit -n.
_MAX_OPEN_FDS = 64


def _sidecar_of(path: str) -> str:
    stem = path[: -len(".npz")] if path.endswith(".npz") else path
    return stem + SIDECAR_SUFFIX


def split_orphan_parts(directory: str, files: list[str]) -> tuple[list[str], list[str]]:
    """`(committed, orphans)`: `files` (order kept) split by whether `<stem>.keys.json` exists.

    The extractor writes a part's npz before its sidecar, so a part without one was interrupted;
    the resumed shard recomputes its windows in a later part.
    """
    listed: dict[str, set[str]] = {}
    has: list[bool] = []
    for f in files:
        d = os.path.dirname(f)
        if d not in listed:
            listed[d] = set(os.listdir(d or "."))
        has.append(os.path.basename(_sidecar_of(f)) in listed[d])
    if files and not any(has):
        print(
            f"[latents] no {SIDECAR_SUFFIX} sidecar beside any of the {len(files)} part(s) under "
            f"{directory}; reading every part without the orphan check.",
            flush=True,
        )
        return list(files), []
    committed = [f for f, h in zip(files, has) if h]
    orphans = [f for f, h in zip(files, has) if not h]
    if orphans:
        print(
            f"[latents] skipping {len(orphans)} of {len(files)} part(s) under {directory}: no "
            f"{SIDECAR_SUFFIX} sidecar, so their writes were interrupted. Their keys are checked "
            "against the committed parts below.",
            flush=True,
        )
        for f in orphans:
            print(f"[latents]   orphan (skipped): {os.path.basename(f)}", flush=True)
    return committed, orphans


def _read_part_keys(path: str) -> tuple[np.ndarray, np.ndarray]:
    """`(episode, start)` of one part: two small members, no `z`."""
    with zipfile.ZipFile(path) as zf:
        with zf.open("episode.npy") as fh:
            ep = np.load(fh)
        with zf.open("start.npy") as fh:
            st = np.load(fh)
    return ep, st


def _key_codes(ep: np.ndarray, st: np.ndarray) -> np.ndarray:
    """One int64 per `(episode, start)`; both fit int32 (the index stores them as int32)."""
    return (np.asarray(ep, dtype=np.int64) << 32) | (
        np.asarray(st, dtype=np.int64) & 0xFFFFFFFF
    )


def _refuse_orphans_with_unique_keys(
    directory: str,
    orphans: list[str],
    committed_ep: np.ndarray,
    committed_st: np.ndarray,
) -> None:
    """An orphan is skippable only if every one of its keys is in a committed part."""
    if not orphans:
        return
    c_ep = np.asarray(committed_ep, dtype=np.int64)
    c_st = np.asarray(committed_st, dtype=np.int64)
    bad: list[str] = []
    for path in orphans:
        base = os.path.basename(path)
        try:
            o_ep, o_st = _read_part_keys(path)
            if len(o_ep) != len(o_st):
                raise ValueError(
                    f"episode/start lengths disagree ({len(o_ep)}, {len(o_st)})"
                )
        except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile) as e:
            bad.append(f"{base}: keys unreadable ({type(e).__name__}: {e})")
            continue
        o_ep, o_st = o_ep.astype(np.int64), o_st.astype(np.int64)
        near = np.isin(c_ep, np.unique(o_ep))
        held = np.isin(_key_codes(o_ep, o_st), _key_codes(c_ep[near], c_st[near]))
        if held.all():
            print(
                f"[latents]   orphan {base}: all {len(held):,} keys are in committed parts -- a "
                "duplicate, skipped.",
                flush=True,
            )
            continue
        i = int(np.flatnonzero(~held)[0])
        bad.append(
            f"{base}: {int((~held).sum())} of {len(held)} keys in no committed part "
            f"(e.g. ({int(o_ep[i])}, {int(o_st[i])}))"
        )
    if bad:
        raise ValueError(
            f"{len(bad)} orphan part(s) (no {SIDECAR_SUFFIX}) under {directory} cannot be skipped "
            f"safely: {bad[:3]}. Skipping would drop those windows; loading would trust a part "
            "whose write never completed. Re-run the shard (a resumed shard recomputes every "
            "window without a sidecar), or verify that every part's sidecar is present."
        )


def _refuse_orphans_against_keys(
    directory: str, orphans: list[str], keys: list[tuple[int, int]]
) -> None:
    """`_refuse_orphans_with_unique_keys` for the part-by-part load, which holds keys as a list."""
    if not orphans:
        return
    arr = np.asarray(keys, dtype=np.int64).reshape(-1, 2)
    _refuse_orphans_with_unique_keys(directory, orphans, arr[:, 0], arr[:, 1])


@dataclass
class LatentStore:
    """`(episode, start) -> z`, plus everything needed to refuse broken extracted latents."""

    keys: Any = field(default_factory=list)
    z: Any = None
    source: dict[tuple[int, int], str] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.keys)

    def by_episode(self) -> dict[int, list[int]]:
        """`{episode: sorted starts}`, episodes in first-appearance order (both key types)."""
        if isinstance(self.keys, WindowKeys):
            ep = np.asarray(self.keys.episode, dtype=np.int64)
            st = np.asarray(self.keys.start, dtype=np.int64)
            if not ep.size:
                return {}
            order = np.lexsort((st, ep))
            e_s, s_s = ep[order], st[order]
            uniq, first_sorted = np.unique(e_s, return_index=True)
            stop = np.r_[first_sorted[1:], e_s.size]
            _u, first_seen = np.unique(ep, return_index=True)
            out: dict[int, list[int]] = {}
            for k in np.argsort(first_seen, kind="stable").tolist():
                out[int(uniq[k])] = s_s[first_sorted[k] : stop[k]].tolist()
            return out
        out = {}
        for ep, start in self.keys:
            out.setdefault(ep, []).append(start)
        for v in out.values():
            v.sort()
        return out


class LazyLatents:
    """`[N, K, LATENT_DIM]` backed by row readers into the part files, never materialised."""

    def __init__(self, parts: list[tuple[Any, int]], k: int, dim: int) -> None:
        self._maps = [m for m, _ in parts]
        self._starts = np.cumsum([0] + [n for _, n in parts])
        self._n = int(self._starts[-1])
        self.shape = (self._n, k, dim)
        self.dtype = self._maps[0].dtype if self._maps else np.dtype(np.float16)
        self.ndim = 3

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int) -> np.ndarray:
        if i < 0:
            i += self._n
        if not 0 <= i < self._n:
            raise IndexError(f"row {i} out of range for {self._n} windows")
        p = int(np.searchsorted(self._starts, i, side="right")) - 1
        return np.asarray(self._maps[p][i - int(self._starts[p])])

    def sample_flat(self, sample: int) -> np.ndarray:
        """A strided sample of elements, taken row-wise so nothing large is materialised."""
        if self._n == 0:
            return np.empty(0, dtype=np.float32)
        per_row = self.shape[1] * self.shape[2]
        want_rows = max(1, min(self._n, (sample + per_row - 1) // per_row))
        step = max(1, self._n // want_rows)
        rows = [self[i].reshape(-1) for i in range(0, self._n, step)][:want_rows]
        return np.concatenate(rows).astype(np.float32)


LABEL_MEMBERS = ("action", "action_valid")


def _has_label_pair(members: set[str], path: str) -> bool:
    """True iff the part carries both label members; raises on exactly one (a writer fault)."""
    have = [m for m in LABEL_MEMBERS if m in members]
    if not have:
        return False
    if len(have) != len(LABEL_MEMBERS):
        raise ValueError(
            f"{os.path.basename(path)} carries {have} but not "
            f"{[m for m in LABEL_MEMBERS if m not in have]}. The writer stores both or neither."
        )
    return True


def _label_zipinfos(
    zf: zipfile.ZipFile, path: str
) -> "dict[str, zipfile.ZipInfo] | None":
    """The `ZipInfo` of each label member, or None when the part carries none."""
    members = {n[: -len(".npy")] for n in zf.namelist() if n.endswith(".npy")}
    if not _has_label_pair(members, path):
        return None
    out = {}
    for m in LABEL_MEMBERS:
        zi = zf.getinfo(f"{m}.npy")
        if zi.compress_type != zipfile.ZIP_STORED:
            raise ValueError(
                f"{os.path.basename(path)}: {m}.npy is compressed, so it cannot be read by offset. "
                "The writer must use `np.savez`, not `np.savez_compressed`."
            )
        out[m] = zi
    return out


def _member_payload(
    fh: BinaryIO, zi: zipfile.ZipInfo, path: str
) -> tuple[int, tuple, np.dtype]:
    """`(payload offset, shape, dtype)` of one stored member, from its local header."""
    fh.seek(zi.header_offset)
    head = fh.read(30)
    name = zi.filename
    if head[:4] != b"PK\x03\x04":
        raise ValueError(f"{os.path.basename(path)}: bad local header for {name}")
    nlen, elen = struct.unpack("<HH", head[26:30])
    fh.seek(zi.header_offset + 30 + nlen + elen)
    version = np.lib.format.read_magic(fh)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(fh)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(fh)
    else:
        raise ValueError(
            f"{os.path.basename(path)}: unsupported .npy format version {version} for {name}"
        )
    if fortran:
        raise ValueError(f"{os.path.basename(path)}: {name} is Fortran-ordered")
    return int(fh.tell()), tuple(int(s) for s in shape), np.dtype(dtype)


def _check_label_part(
    path: str,
    headers: dict,
    n_rows: int,
    rowshape: "tuple[int, int] | None",
) -> tuple[int, int]:
    """One part's label headers against its own `z` row count and the store's `(T, W)`."""
    base = os.path.basename(path)
    a_shape = headers["action"][1]
    v_shape = headers["action_valid"][1]
    if len(a_shape) != 3:
        raise ValueError(f"{base}: action is {a_shape}, expected [N, T, W]")
    if tuple(v_shape) != tuple(a_shape):
        raise ValueError(f"{base}: action_valid is {v_shape} but action is {a_shape}")
    if int(a_shape[0]) != int(n_rows):
        raise ValueError(
            f"{base}: action has {a_shape[0]} rows but z has {n_rows}. Labels are read by global "
            "row, so this part would shift every later window onto its neighbour's action."
        )
    got = (int(a_shape[1]), int(a_shape[2]))
    if rowshape is not None and got != tuple(rowshape):
        raise ValueError(
            f"{base}: labels are [T, W] = {list(got)} but earlier parts are {list(rowshape)}. "
            "One latent store is one dataset at one chunk length, so its label rows cannot "
            "change shape."
        )
    return got


def _npz_member_rows(path: str, member: str = "z") -> tuple["_PreadRows", int]:
    """A row reader over one uncompressed member of an `.npz`, and its row count."""
    name = f"{member}.npy"
    with zipfile.ZipFile(path) as zf:
        zi = zf.getinfo(name)
        if zi.compress_type != zipfile.ZIP_STORED:
            raise ValueError(
                f"{os.path.basename(path)}: {name} is compressed, so it cannot be read by offset. "
                "The writer must use `np.savez`, not `np.savez_compressed`."
            )
        with open(path, "rb") as fh:
            payload, shape, dtype = _member_payload(fh, zi, path)
    return _PreadRows(path, payload, shape, dtype), int(shape[0])


class _FdCache:
    """Process-local bounded LRU of read-only file descriptors for `os.pread`."""

    def __init__(self, max_open: int = _MAX_OPEN_FDS) -> None:
        self._max_open = max(1, int(max_open))
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._fds: collections.OrderedDict[str, int] = collections.OrderedDict()

    def _reset_if_forked(self) -> None:
        pid = os.getpid()
        if pid != self._pid:
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()
            self._pid = pid

    def pread(self, path: str, size: int, offset: int) -> bytes:
        with self._lock:
            self._reset_if_forked()
            fd = self._fds.get(path)
            if fd is None:
                while len(self._fds) >= self._max_open:
                    _, old_fd = self._fds.popitem(last=False)
                    try:
                        os.close(old_fd)
                    except OSError:
                        pass
                fd = os.open(path, os.O_RDONLY)
                self._fds[path] = fd
            else:
                self._fds.move_to_end(path)
            return os.pread(fd, size, offset)

    def close_all(self) -> None:
        with self._lock:
            self._reset_if_forked()
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()

    def __len__(self) -> int:
        with self._lock:
            self._reset_if_forked()
            return len(self._fds)


_FD_CACHES_LOCK = threading.Lock()
_FD_CACHES: dict[tuple[int, int], _FdCache] = {}


def _get_fd_cache(max_open: int = _MAX_OPEN_FDS) -> _FdCache:
    """Return the process-local `_FdCache` keyed by `(os.getpid(), max_open)`."""
    limit = max(1, int(max_open))
    pid = os.getpid()
    key = (pid, limit)
    cache = _FD_CACHES.get(key)
    if cache is not None:
        return cache
    with _FD_CACHES_LOCK:
        stale_keys = [k for k in _FD_CACHES if k[0] != pid]
        for stale_key in stale_keys:
            stale = _FD_CACHES.pop(stale_key)
            stale.close_all()
        cache = _FD_CACHES.get(key)
        if cache is None:
            cache = _FdCache(limit)
            _FD_CACHES[key] = cache
        return cache


def _close_all_fd_caches() -> None:
    pid = os.getpid()
    with _FD_CACHES_LOCK:
        for (cache_pid, _), cache in list(_FD_CACHES.items()):
            if cache_pid == pid:
                cache.close_all()
        _FD_CACHES.clear()


def _reset_fd_caches_after_fork() -> None:
    global _FD_CACHES_LOCK
    _FD_CACHES_LOCK = threading.Lock()
    for cache in list(_FD_CACHES.values()):
        for fd in cache._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        cache._fds.clear()
    _FD_CACHES.clear()


atexit.register(_close_all_fd_caches)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_fd_caches_after_fork)


class _PreadRows:
    """One part file's rows, read with `os.pread` through a process-local bounded FD LRU."""

    __slots__ = (
        "_path",
        "_max_open_fds",
        "_payload",
        "_rowbytes",
        "_dtype",
        "_rowshape",
        "shape",
        "dtype",
        "ndim",
    )

    def __init__(
        self,
        path: str,
        payload: int,
        shape: tuple,
        dtype: np.dtype,
        max_open_fds: int = _MAX_OPEN_FDS,
    ) -> None:
        self._path = str(path)
        self._max_open_fds = max(1, int(max_open_fds))
        self._payload = int(payload)
        self._rowshape = tuple(shape[1:])
        self._rowbytes = int(np.prod(self._rowshape)) * dtype.itemsize
        self._dtype = dtype
        self.shape, self.dtype, self.ndim = tuple(shape), dtype, len(shape)

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            type(self),
            (self._path, self._payload, self.shape, self._dtype, self._max_open_fds),
        )

    def __len__(self) -> int:
        return int(self.shape[0])

    def __getitem__(self, i: int) -> np.ndarray:
        buf = _get_fd_cache(self._max_open_fds).pread(
            self._path, self._rowbytes, self._payload + i * self._rowbytes
        )
        if len(buf) != self._rowbytes:
            raise OSError(
                f"short read on latent row {i}: got {len(buf)} of {self._rowbytes} bytes. "
                "Zero-filling would train against zeros, so this refuses instead."
            )
        return np.frombuffer(buf, dtype=self._dtype).reshape(self._rowshape)


def build_latent_index(
    directory: str,
    pattern: str = PART_PATTERN,
    *,
    output_path: str | None = None,
) -> str:
    """Write `latent_index.npz`: every committed part's keys, `z` offset, row count and labels."""
    files = sorted(glob.glob(os.path.join(directory, pattern)))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern!r} under {directory}")
    files, orphans = split_orphan_parts(directory, files)
    _t = time.time()
    with ThreadPoolExecutor(max_workers=_IO_WORKERS) as pool:
        got = list(pool.map(_read_part_index, files))
    print(
        f"[latent-index] read {len(files)} parts in {time.time() - _t:.1f}s "
        f"with {_IO_WORKERS} workers",
        flush=True,
    )

    eps, starts, part_of, offsets, rows, names = [], [], [], [], [], []
    dtypes: set[str | None] = set()
    lab_present: list[int] = []
    lab_a_off: list[int] = []
    lab_v_off: list[int] = []
    lab_rowshape: tuple[int, int] | None = None
    lab_dtypes: set[tuple[str, str]] = set()
    for i, (path, ep, st, off, n_rows, dt, lab) in enumerate(got):
        if len(ep) != len(st) or len(ep) != n_rows:
            raise ValueError(
                f"{os.path.basename(path)}: episode/start/z lengths disagree"
            )
        eps.append(ep)
        starts.append(st)
        part_of.append(np.full(n_rows, i, dtype=np.int32))
        offsets.append(int(off))
        rows.append(int(n_rows))
        dtypes.add(dt)
        names.append(os.path.basename(path))
        if lab is None:
            lab_present.append(0)
            lab_a_off.append(-1)
            lab_v_off.append(-1)
            continue
        lab_rowshape = _check_label_part(path, lab, int(n_rows), lab_rowshape)
        lab_dtypes.add((str(lab["action"][2]), str(lab["action_valid"][2])))
        lab_present.append(1)
        lab_a_off.append(int(lab["action"][0]))
        lab_v_off.append(int(lab["action_valid"][0]))
    if orphans:
        _refuse_orphans_with_unique_keys(
            directory, orphans, np.concatenate(eps), np.concatenate(starts)
        )

    if len(dtypes) != 1:
        raise ValueError(
            f"parts disagree on the z dtype: {sorted(dtypes)}. One index cannot describe them."
        )
    if len(lab_dtypes) > 1:
        raise ValueError(
            f"parts disagree on the label dtypes: {sorted(lab_dtypes)}. One index cannot "
            "describe them."
        )
    label_arrays: dict[str, np.ndarray] = {}
    if lab_rowshape is not None:
        _a_dt, _v_dt = sorted(lab_dtypes)[0]
        label_arrays = {
            "label_present": np.asarray(lab_present, dtype=np.uint8),
            "action_offset": np.asarray(lab_a_off, dtype=np.int64),
            "action_valid_offset": np.asarray(lab_v_off, dtype=np.int64),
            "label_shape": np.asarray(lab_rowshape, dtype=np.int64),
            "action_dtype": np.asarray(_a_dt),
            "action_valid_dtype": np.asarray(_v_dt),
        }
    out = output_path or os.path.join(directory, INDEX_FILENAME)
    fd, temporary = tempfile.mkstemp(
        prefix=".latent_index.",
        suffix=".npz",
        dir=os.path.dirname(os.path.abspath(out)),
    )
    os.close(fd)
    try:
        np.savez(
            temporary,
            episode=np.concatenate(eps),
            start=np.concatenate(starts),
            part=np.concatenate(part_of),
            part_offset=np.asarray(offsets, dtype=np.int64),
            part_rows=np.asarray(rows, dtype=np.int64),
            part_name=np.asarray(names),
            z_dtype=np.asarray(sorted(dtypes)[0]),
            **label_arrays,
        )
        os.replace(temporary, out)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(
        f"[latent-index] {out}: {len(files)} parts, {sum(rows):,} windows, "
        f"{os.path.getsize(out) / 1e6:.0f} MB"
        + (f" ({len(orphans)} orphan part(s) left out)" if orphans else ""),
        flush=True,
    )
    return out


def load_latents(directory: str, pattern: str = PART_PATTERN) -> LatentStore:
    """Every committed part's keys and lazily read latents under `directory`.

    Reads through `latent_index.npz` when it matches the parts on disk; otherwise opens every part
    and refuses duplicate keys as it goes.
    """
    files = sorted(glob.glob(os.path.join(directory, pattern)))
    if not files:
        raise FileNotFoundError(
            f"no files matching {pattern!r} under {directory}. An empty latent store would read "
            "as a small dataset rather than as a failure, so this refuses instead."
        )
    files, orphans = split_orphan_parts(directory, files)
    if os.path.isfile(os.path.join(directory, INDEX_FILENAME)):
        idx_store = _load_latents_from_index(directory, files, orphans=orphans)
        if idx_store is not None:
            return idx_store

    keys: list[tuple[int, int]] = []
    lazy_parts: list[tuple[Any, int]] = []
    source: dict[tuple[int, int], str] = {}
    no_z: list[str] = []
    for path in files:
        with np.load(path) as data:
            if "z" not in data.files:
                no_z.append(os.path.basename(path))
                continue
            ep, start = data["episode"], data["start"]
        zrows, n_rows = _npz_member_rows(path)
        if (
            zrows.ndim != 3
            or zrows.shape[1] != NUM_LATENT_TOKENS
            or zrows.shape[2] != LATENT_DIM
        ):
            raise ValueError(
                f"{os.path.basename(path)}: z is {zrows.shape}, expected "
                f"[N, {NUM_LATENT_TOKENS}, {LATENT_DIM}]"
            )
        if not (len(ep) == len(start) == n_rows):
            raise ValueError(
                f"{os.path.basename(path)}: episode/start/z lengths disagree "
                f"({len(ep)}, {len(start)}, {n_rows})"
            )
        lazy_parts.append((zrows, n_rows))
        for i in range(len(ep)):
            key = (int(ep[i]), int(start[i]))
            if key in source:
                raise ValueError(
                    f"duplicate key {key} in {os.path.basename(path)}; already present from "
                    f"{source[key]}. A re-run can leave the previous attempt's file in place "
                    "beside the new one."
                )
            source[key] = os.path.basename(path)
            keys.append(key)
    if no_z:
        raise ValueError(
            f"{len(no_z)} of {len(files)} part(s) under {directory} carry no `z` "
            f"(e.g. {no_z[:3]}); this is not an extracted-latents directory."
        )
    _refuse_orphans_against_keys(directory, orphans, keys)
    return LatentStore(
        keys=keys,
        z=LazyLatents(lazy_parts, NUM_LATENT_TOKENS, LATENT_DIM),
        source=source,
    )


@dataclass
class Manifest:
    """The agreed content of every shard's `stats_shard*.json`."""

    chunk_length: int
    stride: int
    k: int
    windows_total: int
    shards: list[int]
    experiment: str
    checkpoint: str | None
    dataset: str | None = None
    key_convention: str | None = None
    dataset_key: str | None = None
    weight_branch: str | None = None
    use_ema_weights: bool | None = None
    labels: dict | None = None
    layout: dict | None = None
    dataset_root: str | None = None
    dataset_roots: list[str] = field(default_factory=list)


_LABELS_PER_SHARD_KEYS = ("stored", "live_channels")
_LABELS_NULLABLE_KEYS = ("rows", "width", "case", "domain_id")


def _merge_labels(seen: list[tuple[str, int, object]]) -> dict | None:
    """Agree the per-shard `labels` blocks."""
    present = [(b, s, v) for b, s, v in seen if v is not None]
    if not present:
        return None
    for b, _s, v in present:
        if not isinstance(v, dict) or "stored" not in v:
            raise ValueError(
                f"{b}: `labels` is {v!r}; the writer contract is a dict with a `stored` flag."
            )
    stored = [(b, s, v) for b, s, v in present if bool(v["stored"])]
    if not stored:
        return {"stored": False}
    ref_b, _ref_s, ref = stored[0]
    merged = dict(ref)
    src = {key: ref_b for key in ref}
    for b, _s, v in stored[1:]:
        for key in sorted(set(merged) | set(v)):
            if key in _LABELS_PER_SHARD_KEYS:
                continue
            have, got = merged.get(key, "<absent>"), v.get(key, "<absent>")
            if (
                key in _LABELS_NULLABLE_KEYS
                and key in merged
                and key in v
                and (have is None or got is None)
            ):
                if have is None and got is not None:
                    merged[key], src[key] = got, b
                continue
            if have != got:
                raise ValueError(
                    f"shards disagree on labels[{key!r}]: {have!r} in {src.get(key, ref_b)} "
                    f"vs {got!r} in {b}. Rows, width, case, dtypes, domain and normalization "
                    "are properties of one dataset under one recipe; extracted latents mixing two "
                    "were written by two different extractions."
                )
    if any("live_channels" in v for _b, _s, v in stored):
        merged["live_channels"] = sorted(
            {int(c) for _b, _s, v in stored for c in (v.get("live_channels") or [])}
        )
    without = sorted(s for _b, s, v in seen if v is None or not bool(v["stored"]))
    if without:
        merged["stored"] = False
        merged["shards_without_labels"] = without
    return merged


def _agree_layout(seen: list[tuple[str, int, object]]) -> dict | None:
    """Exact agreement of the per-shard `layout` blocks (shards without one are skipped)."""
    present = [(b, v) for b, _s, v in seen if v is not None]
    if not present:
        return None
    ref_b, ref = present[0]
    if not isinstance(ref, dict):
        raise ValueError(f"{ref_b}: `layout` is {ref!r}, expected a dict")
    for b, v in present[1:]:
        if v != ref:
            raise ValueError(
                f"shards disagree on 'layout': {ref!r} in {ref_b} vs {v!r} in {b}. The layout "
                "fixes K and which frames each latent token covers; two layouts in one directory "
                "come from different encoders whose latents mean different things at the same "
                "row index."
            )
    return dict(ref)


def _agree_dataset_root(
    seen: list[tuple[str, int, object]],
) -> tuple[str | None, list[str]]:
    """Shards must agree on the `dataset_root` basename; different directory paths are accepted."""
    present = [(b, str(v)) for b, _s, v in seen if v is not None]
    if not present:
        return None, []
    roots = sorted({v for _b, v in present})
    names = {os.path.basename(v.rstrip("/")) for v in roots}
    if len(names) != 1:
        raise ValueError(
            f"shards disagree on the dataset_root basename: {sorted(names)} ({roots}). The "
            "basename is the dataset identity, so this directory mixes two datasets under one "
            "manifest."
        )
    if len(roots) > 1:
        print(
            f"[latents] dataset_root spelled {len(roots)} ways across shards ({roots}); same "
            f"basename {names.pop()!r}, accepted; `Manifest.dataset_roots` keeps every spelling.",
            flush=True,
        )
    return present[0][1], roots


def load_manifest(directory: str, pattern: str = STATS_PATTERN) -> Manifest:
    """Read every shard's stats file and require the shards to agree."""
    files = sorted(glob.glob(os.path.join(directory, pattern)))
    if not files:
        raise FileNotFoundError(
            f"no {pattern!r} under {directory}. Without it `chunk_length` is unknown and the "
            "contiguity check would have to guess."
        )
    agreed: dict[str, object] = {}
    windows_total, shards = 0, []
    seen_labels: list[tuple[str, int, object]] = []
    seen_layout: list[tuple[str, int, object]] = []
    seen_root: list[tuple[str, int, object]] = []
    for path in files:
        with open(path) as fh:
            stats = json.load(fh)
        for field_name in (
            "chunk_length",
            "stride",
            "K",
            "experiment",
            "checkpoint",
            "pins",
        ):
            if field_name not in stats:
                if field_name == "pins":
                    continue
                if field_name == "stride" and "chunk_length" in stats:
                    stats["stride"] = stats["chunk_length"]
                else:
                    raise ValueError(f"{os.path.basename(path)} has no {field_name!r}")
            if field_name in agreed and agreed[field_name] != stats[field_name]:
                raise ValueError(
                    f"shards disagree on {field_name!r}: {agreed[field_name]!r} vs "
                    f"{stats[field_name]!r} in {os.path.basename(path)}. Mixing two "
                    "checkpoints or two chunk lengths is valid in every other respect and "
                    "undetectable downstream."
                )
            agreed[field_name] = stats[field_name]
        for optional_name in (
            "dataset",
            "key_convention",
            "dataset_key",
            "weight_branch",
            "use_ema_weights",
        ):
            if optional_name not in stats:
                continue
            if (
                optional_name in agreed
                and agreed[optional_name] != stats[optional_name]
            ):
                raise ValueError(
                    f"shards disagree on {optional_name!r}: {agreed[optional_name]!r} vs "
                    f"{stats[optional_name]!r} in {os.path.basename(path)}. "
                    + (
                        "The same checkpoint holds both `net.*` and `net_ema.*`, so these "
                        "shards agree on every other field and were still produced by different "
                        "encoder weights."
                        if optional_name in ("weight_branch", "use_ema_weights")
                        else "Mixing two datasets, or two spellings of their keys, pairs "
                        "windows with the wrong latents."
                    )
                )
            agreed[optional_name] = stats[optional_name]
        windows_total += int(stats.get("windows", 0))
        shards.append(int(stats.get("shard", -1)))
        _b = os.path.basename(path)
        _s = int(stats.get("shard", -1))
        seen_labels.append((_b, _s, stats.get("labels")))
        seen_layout.append((_b, _s, stats.get("layout")))
        seen_root.append((_b, _s, stats.get("dataset_root")))
    _labels = _merge_labels(seen_labels)
    _layout = _agree_layout(seen_layout)
    _root, _roots = _agree_dataset_root(seen_root)
    _dataset = agreed.get("dataset")
    _convention = agreed.get("key_convention")
    _dataset_key = agreed.get("dataset_key")
    _branch = agreed.get("weight_branch")
    _use_ema = agreed.get("use_ema_weights")
    _checkpoint = agreed["checkpoint"]
    return Manifest(
        chunk_length=int(agreed["chunk_length"]),  # type: ignore[arg-type]
        stride=int(agreed.get("stride", agreed["chunk_length"])),  # type: ignore[arg-type]
        k=int(agreed["K"]),  # type: ignore[arg-type]
        windows_total=windows_total,
        shards=sorted(shards),
        experiment=str(agreed["experiment"]),
        checkpoint=None if _checkpoint is None else str(_checkpoint),
        dataset=None if _dataset is None else str(_dataset),
        key_convention=None if _convention is None else str(_convention),
        dataset_key=None if _dataset_key is None else str(_dataset_key),
        weight_branch=None if _branch is None else str(_branch),
        use_ema_weights=None if _use_ema is None else bool(_use_ema),
        labels=_labels,
        layout=_layout,
        dataset_root=_root,
        dataset_roots=_roots,
    )


def assert_manifest_agrees(store: LatentStore, manifest: Manifest) -> None:
    """Rows on disk must cover the rows the shards say they wrote, and K must match."""
    if len(store) < manifest.windows_total:
        raise ValueError(
            f"latent store holds {len(store)} windows but the shard manifests claim "
            f"{manifest.windows_total}. A part file is missing or truncated."
        )
    if len(store) > manifest.windows_total:
        print(
            f"[latents] {len(store)} windows on disk vs {manifest.windows_total} claimed by the "
            f"stats files (+{len(store) - manifest.windows_total}). Expected when a shard "
            "resumed: its stats count only the final attempt. Contiguity, duplicate and "
            "shard-count checks still apply to every row.",
            flush=True,
        )
    if store.z is not None and int(store.z.shape[1]) != manifest.k:
        raise ValueError(
            f"latents are K={store.z.shape[1]} but the manifest says K={manifest.k}"
        )


def assert_expected_shards(manifest: Manifest, num_shards: int) -> None:
    """Every shard index in `range(num_shards)` must be present, exactly once."""
    missing = sorted(set(range(num_shards)) - set(manifest.shards))
    if missing:
        raise ValueError(
            f"shards {missing} never wrote a stats file out of {num_shards}; the extraction is "
            "partial."
        )
    if len(manifest.shards) != num_shards:
        raise ValueError(
            f"{len(manifest.shards)} stats files for {num_shards} shards: {manifest.shards}"
        )


def _contiguity_violations(store: LatentStore, chunk: int):
    """`(episode, sorted starts, gaps, first bad i)` for the first episode `assert_contiguous` refuses."""
    keys = getattr(store, "keys", None)
    if isinstance(keys, WindowKeys):
        ep = np.asarray(keys.episode, dtype=np.int64)
        st = np.asarray(keys.start, dtype=np.int64)
        if ep.size < 2:
            return
        order = np.lexsort((st, ep))
        e_s, s_s = ep[order], st[order]
        bad = (e_s[1:] == e_s[:-1]) & ((s_s[1:] - s_s[:-1]) != chunk)
        if not bad.any():
            return
        bad_pos = np.flatnonzero(bad)
        uniq, first_seen = np.unique(ep, return_index=True)
        rank = first_seen[np.searchsorted(uniq, e_s[bad_pos])]
        e_bad = int(e_s[bad_pos[int(np.argmin(rank))]])
        lo, hi = np.searchsorted(e_s, [e_bad, e_bad + 1])
        starts = s_s[lo:hi].tolist()
        gaps = np.diff(np.asarray(starts, dtype=np.int64))
        i = int(np.nonzero(gaps != chunk)[0][0])
        yield e_bad, starts, gaps, i
        return
    for ep, starts in store.by_episode().items():
        if len(starts) < 2:
            continue
        gaps = np.diff(np.asarray(starts, dtype=np.int64))
        bad = np.nonzero(gaps != chunk)[0]
        if bad.size:
            yield ep, starts, gaps, int(bad[0])
            return


def assert_contiguous(store: LatentStore, chunk: int) -> None:
    """Every episode's starts must be evenly spaced with no gaps."""
    for ep, starts, gaps, i in _contiguity_violations(store, chunk):
        if int(gaps[i]) == 0:
            raise ValueError(
                f"episode {ep}: start {starts[i]} appears twice. Two parts carry the same "
                "window (a re-run left the previous attempt's part in place); the index-based "
                "load has no duplicate check of its own, so it is caught here."
            )
        raise ValueError(
            f"episode {ep}: starts jump {starts[i]} -> {starts[i + 1]} (stride {gaps[i]}, "
            f"expected {chunk}). An interior gap means a window failed and was skipped."
        )


def latent_scale(store: LatentStore, sample: int = 100_000) -> dict[str, float]:
    """Per-element statistics of a strided sample of the extracted latents."""
    if store.z is None or len(store.z) == 0:
        raise ValueError("empty latent store")
    flat = store.z.sample_flat(sample)
    return {
        "elem_mean": float(flat.mean()),
        "elem_std": float(flat.std()),
        "elem_absmax": float(np.abs(flat).max()),
        "n_sampled": int(flat.size),
        "finite": bool(np.isfinite(flat).all()),
    }


def _load_latents_from_index(
    directory: str,
    files: list[str],
    *,
    orphans: list[str] | None = None,
) -> "LatentStore | None":
    """Rebuild the store from `latent_index.npz`, or return None if it does not match the parts."""
    path = os.path.join(directory, INDEX_FILENAME)
    lab_ix = None
    with np.load(path, allow_pickle=False) as ix:
        names = [str(x) for x in ix["part_name"]]
        offsets = ix["part_offset"]
        rows = ix["part_rows"]
        ep, st = ix["episode"], ix["start"]
        z_dtype = np.dtype(str(ix["z_dtype"]))
        if "label_present" in ix.files:
            lab_ix = (
                ix["label_present"].astype(bool),
                ix["action_offset"].astype(np.int64),
                ix["action_valid_offset"].astype(np.int64),
                tuple(int(x) for x in ix["label_shape"]),
                np.dtype(str(ix["action_dtype"])),
                np.dtype(str(ix["action_valid_dtype"])),
            )
    if names != [os.path.basename(f) for f in files]:
        _listed = sorted(set(names) & {os.path.basename(f) for f in orphans or []})
        if _listed:
            print(
                f"[latent-index] {path} lists {len(_listed)} part(s) without a "
                f"{SIDECAR_SUFFIX} sidecar (e.g. {_listed[:3]}). Rebuild the index with "
                "`python -m laxe_policy.latent_index`, or verify that every part's sidecar is "
                "present. Reading the parts directly (slow).",
                flush=True,
            )
            return None
        print(
            f"[latent-index] {path} lists {len(names)} parts but the directory has {len(files)}; "
            "ignoring the index and reading the parts directly.",
            flush=True,
        )
        return None

    label_specs: list | None = None
    if lab_ix is not None:
        _present, _a_off, _v_off, (_lt, _lw), _a_dt, _v_dt = lab_ix
        label_specs = [
            {
                "action": (int(_a_off[i]), (int(n), _lt, _lw), _a_dt),
                "action_valid": (int(_v_off[i]), (int(n), _lt, _lw), _v_dt),
            }
            if bool(_present[i])
            else None
            for i, n in enumerate(rows.tolist())
        ]

    _row_bytes = NUM_LATENT_TOKENS * LATENT_DIM * np.dtype(z_dtype).itemsize
    for _i, (_f, _off, _n) in enumerate(zip(files, offsets.tolist(), rows.tolist())):
        try:
            _size = os.path.getsize(_f)
        except OSError as e:
            print(
                f"[latent-index] cannot stat {_f}: {e}; ignoring the index.", flush=True
            )
            return None
        _need = int(_off) + int(_n) * _row_bytes
        _spec = label_specs[_i] if label_specs is not None else None
        if _spec is not None:
            for _m in LABEL_MEMBERS:
                _loff, _lshape, _ldt = _spec[_m]
                _need = max(
                    _need,
                    int(_loff) + int(np.prod(_lshape)) * np.dtype(_ldt).itemsize,
                )
        if _size < _need:
            print(
                f"[latent-index] {os.path.basename(_f)}: index claims {int(_n)} rows at offset "
                f"{int(_off)} = {_need} bytes, but the file is only {_size}: the part was "
                "rewritten shorter than the index records. Ignoring the index.",
                flush=True,
            )
            return None
        if _size - _need >= _row_bytes:
            print(
                f"[latent-index] {os.path.basename(_f)}: index claims {int(_n)} rows but the file "
                f"has room for {(_size - int(_off)) // _row_bytes}: the part was rewritten "
                "longer than the index records, so every key after this part would map to the "
                "wrong window. Ignoring the index.",
                flush=True,
            )
            return None
    if orphans:
        _refuse_orphans_with_unique_keys(directory, orphans, ep, st)

    lazy_parts = [
        _map_one_part((f, off, n, z_dtype))
        for f, off, n in zip(files, offsets.tolist(), rows.tolist())
    ]

    keys = WindowKeys(ep, st)
    if len(keys) != int(rows.sum()):
        print(
            f"[latent-index] {path}: {len(keys)} keys but parts total {int(rows.sum())}; ignoring.",
            flush=True,
        )
        return None
    print(
        f"[latent-index] {path}: {len(files)} parts, {len(keys):,} windows loaded from the index",
        flush=True,
    )
    return LatentStore(
        keys=keys,
        z=LazyLatents(lazy_parts, NUM_LATENT_TOKENS, LATENT_DIM),
        source={},
    )


def _read_part_index(path: str) -> tuple:
    """One part's (path, episode, start, z-offset, n_rows, dtype, labels) from a single open."""
    with zipfile.ZipFile(path) as zf:
        zi = zf.getinfo("z.npy") if "z.npy" in zf.namelist() else None
        if zi is not None and zi.compress_type != zipfile.ZIP_STORED:
            raise ValueError(
                f"{os.path.basename(path)}: z.npy is compressed and cannot be read by offset. "
                "The writer must use `np.savez`, not `np.savez_compressed`."
            )
        with zf.open("episode.npy") as fh:
            ep = np.load(fh).astype(np.int32)
        with zf.open("start.npy") as fh:
            st = np.load(fh).astype(np.int32)
        lab_zis = _label_zipinfos(zf, path)
    if zi is None:
        raise ValueError(
            f"{os.path.basename(path)} carries no `z`; this is not an extracted-latents file."
        )
    with open(path, "rb") as fh:
        payload, shape, dtype = _member_payload(fh, zi, path)
        lab = (
            None
            if lab_zis is None
            else {m: _member_payload(fh, lzi, path) for m, lzi in lab_zis.items()}
        )
    return path, ep, st, payload, int(shape[0]), str(dtype), lab


def _map_one_part(spec: tuple) -> tuple:
    """`(path, z-offset, n_rows, dtype)` -> `(row reader, n_rows)`."""
    path, off, n_rows, dtype = spec
    shape = (int(n_rows), NUM_LATENT_TOKENS, LATENT_DIM)
    return _PreadRows(path, int(off), shape, dtype), int(n_rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Build the one-file index (latent_index.npz) of extracted latents."
    )
    p.add_argument(
        "latents_dir", help="directory written by laxe_policy.extract_latents"
    )
    p.add_argument(
        "--output",
        default=None,
        help=f"index path (default: LATENTS_DIR/{INDEX_FILENAME})",
    )
    a = p.parse_args(argv)
    print(
        build_latent_index(a.latents_dir.rstrip("/"), output_path=a.output), flush=True
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
