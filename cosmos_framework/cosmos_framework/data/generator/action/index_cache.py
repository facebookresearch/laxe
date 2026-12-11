# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Optional on-disk cache for dataset row indexes.

Building the row index of a large dataset (reading every episode's parquet or HDF5 headers) can
take minutes per process. With ``LAXE_INDEX_CACHE=1`` the built index is stored under
``LAXE_INDEX_CACHE_DIR`` (default: ``~/.cache/laxe_index_cache``) and reused by later runs.

Cache keys include the resolved dataset root path, reader class, source-file digest, and schema
version, all reader options (including list/dict/dataclass values), and an ordered stat fingerprint
of every nested data/metadata file (relative path, size, mtime, inode) plus nested video-file
existence so distinct roots, modified code/files, or changed options never collide.

Security / trust model: cache entries serialize NumPy arrays and reader-owned index dataclasses
using Python's ``pickle`` format wrapped in a SHA-256 integrity envelope and loaded through a
restricted unpickler that rejects dotted attribute traversal and permits only standard
container/NumPy/pathlib types, ``numpy.dtypes.*DType`` classes, and classes defined under
``cosmos_framework.data.generator.action``. Point ``LAXE_INDEX_CACHE_DIR`` only at a trusted,
user-owned directory (never a world-writable or untrusted shared location). With
``LAXE_INDEX_CACHE`` unset (or not ``"1"``), indexes are always rebuilt. Under multi-rank
partitioning, only the dataset lead rank (``COSMOS_RANK_DATASET_LEAD == "1"``, default ``"1"``)
writes new cache files.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import io
import json
import os
import pickle
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, TypeVar

T = TypeVar("T")

_ENV_DIR = "LAXE_INDEX_CACHE_DIR"
_ENV_ON = "LAXE_INDEX_CACHE"
_ENV_LEAD = "COSMOS_RANK_DATASET_LEAD"
_CACHE_SCHEMA_VERSION = "3"
_ENVELOPE_MAGIC = b"LAXEIDX2"

_DATA_META_SUFFIXES: tuple[str, ...] = (".parquet", ".hdf5", ".h5", ".json", ".jsonl")
_VIDEO_DIR_NAMES: frozenset[str] = frozenset({"videos", "preview_video"})
_SKIP_STATE_ATTRS: frozenset[str] = frozenset(
    {
        "_root",
        "_info",
        "_episodes",
        "_tasks",
        "_rows_cache",
        "_window_starts_cache",
        "_file_cache",
        "_norm_stats",
        "_grip_cache",
        "_probed_frame_counts",
    }
)

_SAFE_BUILTINS: frozenset[str] = frozenset(
    {
        "bool",
        "bytearray",
        "bytes",
        "complex",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "object",
        "range",
        "set",
        "slice",
        "str",
        "tuple",
    }
)
_SAFE_MODULES: dict[str, frozenset[str]] = {
    "builtins": _SAFE_BUILTINS,
    "_codecs": frozenset({"encode"}),
    "copyreg": frozenset({"_reconstructor"}),
    "collections": frozenset({"OrderedDict", "defaultdict"}),
    "pathlib": frozenset({"Path", "PosixPath", "PurePosixPath", "WindowsPath", "PureWindowsPath"}),
    "pathlib._local": frozenset({"Path", "PosixPath", "PurePosixPath", "WindowsPath", "PureWindowsPath"}),
    "numpy": frozenset({"ndarray", "dtype", "frombuffer"}),
    "numpy.core.multiarray": frozenset({"_reconstruct", "scalar"}),
    "numpy._core.multiarray": frozenset({"_reconstruct", "scalar"}),
    "numpy.core.numeric": frozenset({"_frombuffer"}),
    "numpy._core.numeric": frozenset({"_frombuffer"}),
}
_SAFE_PACKAGE_PREFIX = "cosmos_framework.data.generator.action."


class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler restricted to basic containers, NumPy arrays, paths, and action-reader types."""

    def find_class(self, module: str, name: str) -> Any:
        if "." in name:
            raise pickle.UnpicklingError(f"disallowed dotted symbol {module}.{name}")
        if name.startswith("__"):
            raise pickle.UnpicklingError(f"disallowed dunder symbol {module}.{name}")
        if not module or not all(part.isidentifier() for part in module.split(".")):
            raise pickle.UnpicklingError(f"disallowed module {module}.{name}")
        if module in _SAFE_MODULES:
            if name in _SAFE_MODULES[module]:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"disallowed symbol {module}.{name}")
        if module == "numpy.dtypes":
            obj = super().find_class(module, name)
            if (
                isinstance(obj, type)
                and getattr(obj, "__module__", None) == "numpy.dtypes"
                and name.endswith("DType")
            ):
                return obj
            raise pickle.UnpicklingError(f"disallowed symbol {module}.{name}")
        if module.startswith(_SAFE_PACKAGE_PREFIX):
            obj = super().find_class(module, name)
            if isinstance(obj, type) and getattr(obj, "__module__", None) == module:
                return obj
            raise pickle.UnpicklingError(f"disallowed symbol {module}.{name}")
        raise pickle.UnpicklingError(f"disallowed module {module}.{name}")


def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def enabled() -> bool:
    return os.environ.get(_ENV_ON, "").strip() == "1"


def _is_lead_rank() -> bool:
    return os.environ.get(_ENV_LEAD, "1").strip() == "1"


def source_hash(cls: type) -> str:
    """Short SHA-256 digest of ``cls``'s defining source file(s) and ``index_cache.py``."""
    paths: set[Path] = {Path(__file__).resolve()}
    for klass in cls.__mro__:
        mod_name = getattr(klass, "__module__", "")
        if klass is not cls and not mod_name.startswith("cosmos_framework."):
            continue
        try:
            src = inspect.getsourcefile(klass)
        except TypeError:
            src = None
        if src:
            paths.add(Path(src).resolve())
    h = hashlib.sha256()
    for path in sorted(paths, key=str):
        try:
            data = path.read_bytes()
            h.update(f"SRC\0{path.name}\0{len(data)}\0".encode("utf-8"))
            h.update(data)
            h.update(b"\0")
        except OSError:
            h.update(f"SRCMISS\0{path.name}\0".encode("utf-8"))
    return h.hexdigest()[:16]


def _cache_dir() -> Path:
    explicit = os.environ.get(_ENV_DIR, "").strip()
    return Path(explicit) if explicit else Path.home() / ".cache" / "laxe_index_cache"


def _canonicalize(val: Any) -> Any:
    """Deterministic JSON-serializable representation of reader options/arguments."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, Path):
        try:
            return ["Path", str(val.resolve())]
        except OSError:
            return ["Path", str(val)]
    if isinstance(val, list):
        return ["list", [_canonicalize(v) for v in val]]
    if isinstance(val, tuple):
        return ["tuple", [_canonicalize(v) for v in val]]
    if isinstance(val, (set, frozenset)):
        items = [_canonicalize(v) for v in val]
        return [type(val).__name__, sorted(items, key=lambda x: json.dumps(x, sort_keys=True))]
    if isinstance(val, Mapping):
        return [
            "dict",
            sorted(
                ([str(k), _canonicalize(v)] for k, v in val.items()),
                key=lambda kv: kv[0],
            ),
        ]
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        return [
            f"dataclass:{type(val).__module__}.{type(val).__qualname__}",
            [[f.name, _canonicalize(getattr(val, f.name))] for f in dataclasses.fields(val)],
        ]
    return f"object:{type(val).__module__}.{type(val).__qualname__}"


def _reader_state(obj: Any) -> str:
    """Canonical JSON digest of all option attributes set on ``obj`` before indexing."""
    state = {
        k: _canonicalize(v)
        for k, v in sorted(vars(obj).items())
        if k not in _SKIP_STATE_ATTRS
    }
    return json.dumps(state, sort_keys=True, separators=(",", ":"))


def _fingerprint_video_tree(
    vdir: Path,
    root_resolved: Path,
    h: Any,
    visited_dirs: set[tuple[int, int]],
) -> None:
    """Hash nested subdirectory and filename existence under a video tree without reading media."""
    rel_v = vdir.relative_to(root_resolved).as_posix()
    h.update(f"VDIR\0{rel_v}\0".encode())
    for dp, dns, fns in os.walk(vdir, followlinks=True):
        cur_v = Path(dp)
        try:
            st = cur_v.stat()
        except OSError:
            dns[:] = []
            continue
        vid = (st.st_dev, st.st_ino)
        if vid in visited_dirs:
            dns[:] = []
            continue
        visited_dirs.add(vid)
        dns[:] = sorted(d for d in dns if d not in ("__pycache__", ".git", ".hg", ".sl"))
        sub_rel = cur_v.relative_to(root_resolved).as_posix()
        h.update(f"VSUB\0{sub_rel}\0".encode())
        for name in sorted(fns):
            h.update(f"VF\0{name}\0".encode())


def fingerprint(root: Path, *, extra: str = "") -> str:
    """Identify the root and every nested data/metadata input by path, size, mtime, and inode."""
    root_resolved = Path(root).resolve()
    h = hashlib.sha256()
    h.update(f"schema={_CACHE_SCHEMA_VERSION}\0root={root_resolved}\0extra={extra}\0".encode())
    if not root_resolved.is_dir():
        h.update(b"NOT_A_DIR\0")
        return h.hexdigest()[:32]

    visited_dirs: set[tuple[int, int]] = set()
    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=True):
        cur = Path(dirpath)
        try:
            dir_st = cur.stat()
        except OSError:
            dirnames[:] = []
            continue
        dir_id = (dir_st.st_dev, dir_st.st_ino)
        if dir_id in visited_dirs:
            dirnames[:] = []
            continue
        visited_dirs.add(dir_id)

        dirnames.sort()
        kept_dirs: list[str] = []
        for d in dirnames:
            if d in ("__pycache__", ".git", ".hg", ".sl"):
                continue
            if d in _VIDEO_DIR_NAMES:
                _fingerprint_video_tree(cur / d, root_resolved, h, visited_dirs)
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for name in sorted(filenames):
            if not name.endswith(_DATA_META_SUFFIXES):
                continue
            path = cur / name
            rel = path.relative_to(root_resolved).as_posix()
            try:
                st = path.stat()
            except OSError:
                continue
            h.update(
                f"F\0{rel}\0{st.st_size}\0{st.st_mtime_ns}\0{st.st_ino}\0".encode()
            )
            if name == "info.json":
                try:
                    h.update(b"INFO\0")
                    h.update(path.read_bytes())
                    h.update(b"\0")
                except OSError:
                    pass
    return h.hexdigest()[:32]


def _read(path: Path) -> Any | None:
    try:
        raw = path.read_bytes()
        header_len = len(_ENVELOPE_MAGIC) + 32
        if len(raw) < header_len or raw[: len(_ENVELOPE_MAGIC)] != _ENVELOPE_MAGIC:
            raise ValueError("unrecognized or legacy cache header")
        expected_digest = raw[len(_ENVELOPE_MAGIC) : header_len]
        payload = raw[header_len:]
        if hashlib.sha256(payload).digest() != expected_digest:
            raise ValueError("SHA-256 mismatch (truncated or corrupted cache entry)")
        return _RestrictedUnpickler(io.BytesIO(payload)).load()
    except Exception as exc:  # noqa: BLE001 -- a damaged or untrusted entry is rebuilt
        _say(f"[index-cache] unreadable, rebuilding: {path} -- {type(exc).__name__}: {exc}")
        return None


def _write(path: Path, obj: Any) -> bool:
    """Write via a unique same-directory temp file, then atomically replace ``path``."""
    if not _is_lead_rank():
        return False
    tmp_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        digest = hashlib.sha256(payload).digest()
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(_ENVELOPE_MAGIC)
            fh.write(digest)
            fh.write(payload)
            fh.flush()
        os.replace(tmp_path, path)
        return True
    except Exception as exc:  # noqa: BLE001 -- caching is an optimisation; never fatal
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        _say(f"[index-cache] could not write {path}: {type(exc).__name__}: {exc}")
        return False


def _attr_state(v: Any) -> tuple[int, int]:
    try:
        return (id(v), len(v))
    except TypeError:
        return (id(v), -1)


def cache_build_index(cls: type) -> None:
    """Wrap a reader's own `_build_index` so its result (and the attributes it sets) is cached."""
    real = cls.__dict__.get("_build_index")
    if real is None or getattr(real, "_cached", False):
        return

    def wrapped(self: Any, *a: Any, **kw: Any) -> Any:
        if not enabled() or getattr(self, "_root", None) is None:
            return real(self, *a, **kw)
        resolved_root = str(Path(self._root).resolve())
        cls_id = f"{cls.__module__}.{cls.__qualname__}"
        src_ver = source_hash(cls)
        code_ver = str(getattr(cls, "INDEX_CODE_VERSION", ""))
        args_sig = json.dumps(
            [_canonicalize(a), _canonicalize(kw)], sort_keys=True, separators=(",", ":")
        )
        key = f"{cls.__name__}.buildindex"
        extra = (
            f"{cls_id}|src={src_ver}|ver={code_ver}|args={args_sig}|state={_reader_state(self)}"
        )
        fp_fn = getattr(self, "_index_cache_fingerprint", None)
        if callable(fp_fn):
            fp = str(fp_fn(extra, *a, **kw))
        else:
            fp = fingerprint(self._root, extra=extra)

        def build() -> dict[str, Any]:
            before = {k: _attr_state(v) for k, v in vars(self).items()}
            rv = real(self, *a, **kw)
            added = {k: v for k, v in vars(self).items() if before.get(k) != _attr_state(v)}
            return {
                "_SCHEMA": _CACHE_SCHEMA_VERSION,
                "_ROOT": resolved_root,
                "_RV": rv,
                **added,
            }

        got = dict(load_or_build(key, fp, build))
        if got.get("_SCHEMA") != _CACHE_SCHEMA_VERSION or got.get("_ROOT") != resolved_root:
            _say(
                f"[index-cache] {key}: root/schema mismatch in cached entry; rebuilding"
            )
            got = dict(build())
            _write(_cache_dir() / f"{key.replace('/', '__')}.{fp}.pkl", got)
        got.pop("_SCHEMA", None)
        got.pop("_ROOT", None)
        rv = got.pop("_RV", None)
        vars(self).update(got)
        return rv

    wrapped._cached = True  # pyrefly: ignore
    cls._build_index = wrapped


def load_or_build(key: str, fp: str, build: Callable[[], T]) -> T:
    """Return the cached object for ``(key, fp)``, else ``build()`` it and cache it atomically."""
    if not enabled():
        return build()
    path = _cache_dir() / f"{key.replace('/', '__')}.{fp}.pkl"
    if path.is_file():
        t0 = time.time()
        got = _read(path)
        if got is not None:
            _say(f"[index-cache] {key}: hit in {time.time() - t0:.1f}s")
            return got
    t0 = time.time()
    built = build()
    _say(f"[index-cache] {key}: miss, built in {time.time() - t0:.1f}s")
    _write(path, built)
    return built
