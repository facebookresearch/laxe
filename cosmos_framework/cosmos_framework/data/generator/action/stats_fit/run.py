# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Fit the aligned-layout action-normalization stats files from the members' training roots."""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import logging
import math
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .check import check_member_files
from .extract import (
    build_manifest,
    extract_shard,
    load_rows_dir,
    MANIFEST_NAME,
    shard_filename,
)
from .fitter import Block
from .members import (
    blocks_for,
    check_layout,
    expected_width,
    fit_name,
    member_of,
    MEMBERS,
    SLICED,
    UNNORMALIZED_MEMBERS,
    WHOLE_ROOT,
)
from .pin import (
    compose_shared_pin,
    FAMILY_SEED,
    load_pin,
    PIN_NAME,
    pin_scalars,
    SHARED_POOL,
)
from .pooled import fit_members, MEMBER_POOL_PER_DATASET, write_json

logger: logging.Logger = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

SCHEMA = "cosmos_action_stats_fit/1"
SUMMARY_NAME = "SUMMARY.json"
# Fixed statistics shipped with this package that a member's reader loads besides its fitted
# file, keyed by member: RoboCasa365's q01/q99 of its 15-channel state and command, which the
# reader uses to scale the first action row. They are copied into ``--out`` unchanged.
BUNDLED_DIR = Path(__file__).resolve().parent / "bundled"
BUNDLED_FILES: dict[str, tuple[str, ...]] = {
    "robocasa365": (
        "robocasa365_lerobot_stats.json",
        "robocasa365_lerobot_stats_relcond.json",
    ),
}
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
SOURCE_CACHE_SIZE = 4
POOL_RESTARTS = 2
HEARTBEAT_S = 60.0


def sha256_file(path: Path) -> str:
    """The sha256 of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_atomic(src: Path, dst: Path) -> None:
    """Copy ``src`` to ``dst`` through a temporary file and a rename."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = dst.with_name(f"{dst.name}.partial-{os.getpid()}")
    shutil.copyfile(src, partial)
    os.replace(partial, dst)


def code_fingerprint() -> str:
    """A digest of this package and of the reader modules the rows are built through."""
    files = sorted(Path(__file__).resolve().parent.rglob("*.py"))
    spec = importlib.util.find_spec("cosmos_framework.data.generator.action.datasets")
    if spec is not None and spec.submodule_search_locations:
        datasets_dir = Path(next(iter(spec.submodule_search_locations)))
        files += sorted(datasets_dir.glob("*.py")) + sorted(
            datasets_dir.parent.glob("*.py")
        )
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.name).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def expand_root(path: str) -> list[str]:
    """A root, or every immediate subdirectory holding ``meta/info.json`` for a ``.../*`` root."""
    if not path.endswith("/*"):
        return [os.path.abspath(path)]
    parent = Path(path[:-2])
    repos = (
        sorted(
            d
            for d in parent.iterdir()
            if d.is_dir() and (d / "meta" / "info.json").is_file()
        )
        if parent.is_dir()
        else []
    )
    if not repos:
        raise ValueError(f"{path}: no subdirectory of {parent} holds meta/info.json")
    return [os.path.abspath(str(r)) for r in repos]


def parse_roots(values: Iterable[str]) -> dict[str, list[str]]:
    """``member -> roots`` from repeated ``--root member=PATH`` arguments."""
    roots: dict[str, list[str]] = {}
    for value in values:
        member, sep, path = value.partition("=")
        member = member.strip()
        if not sep or not path:
            raise ValueError(f"--root {value!r}: expected MEMBER=PATH")
        if member in UNNORMALIZED_MEMBERS:
            logger.info(
                "%s has no action normalization and needs no stats file; skipping",
                member,
            )
            continue
        if member not in MEMBERS:
            raise ValueError(
                f"--root {value!r}: unknown member {member!r}; known: {sorted(MEMBERS)}"
            )
        for root in expand_root(path):
            if not Path(root).is_dir():
                raise ValueError(f"--root {value!r}: {root} is not a directory")
            if root in roots.get(member, []):
                raise ValueError(
                    f"--root {value!r}: {root} is given twice for {member}"
                )
            roots.setdefault(member, []).append(root)
    return roots


def member_kwargs(member: str, args: argparse.Namespace) -> dict[str, Any]:
    """Row-source arguments beyond the root."""
    if member == "egodex":
        return {"ghost_mask_dir": os.path.abspath(args.egodex_ghost_mask_dir)}
    return {}


_SOURCES: collections.OrderedDict[str, Any] = collections.OrderedDict()


def _init_worker(level: int) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT, stream=sys.stderr)
    try:
        import torch  # noqa: PLC0415

        torch.set_num_threads(1)
    except ImportError:
        pass


def _source(member: str, root: str, kwargs: dict[str, Any]) -> Any:
    """One row source per (member, root, kwargs) per process, the last few kept."""
    from .row_sources import load_source  # noqa: PLC0415

    key = json.dumps([member, root, kwargs], sort_keys=True)
    if key in _SOURCES:
        _SOURCES.move_to_end(key)
        return _SOURCES[key]
    source = load_source(member, root, **kwargs)
    _SOURCES[key] = source
    while len(_SOURCES) > SOURCE_CACHE_SIZE:
        _SOURCES.popitem(last=False)
    return source


def shard_path(rows_dir: Path, member: str, key: str) -> Path:
    """Where one shard's npz lives in the rows directory."""
    return Path(rows_dir) / fit_name(member) / shard_filename(key)


_INPUT_SUFFIXES: tuple[str, ...] = (".parquet", ".hdf5", ".h5", ".json", ".jsonl")
_SMALL_HASH_BYTES: int = 65536
_SKIP_WALK_DIRS: frozenset[str] = frozenset({"videos", "preview_video", "__pycache__"})


def _collect_meta_files(directory: Path, out: set[Path]) -> None:
    """Metadata files under ``directory/meta`` that govern episode/task/stats indexing."""
    meta = directory / "meta"
    if not meta.is_dir():
        return
    for name in (
        "info.json",
        "tasks.parquet",
        "tasks.jsonl",
        "episodes.jsonl",
        "episodes_stats.jsonl",
    ):
        cand = meta / name
        if cand.is_file():
            out.add(cand.resolve())
    episodes_dir = meta / "episodes"
    if episodes_dir.is_dir():
        for path in sorted(episodes_dir.rglob("*.parquet")):
            if path.is_file():
                out.add(path.resolve())


def _collect_dir_inputs(directory: Path, out: set[Path]) -> None:
    """Data/metadata files inside a directory root, skipping video trees."""
    for dirpath, dirnames, filenames in os.walk(directory):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_WALK_DIRS)
        base = Path(dirpath)
        for name in sorted(filenames):
            if name.endswith(_INPUT_SUFFIXES):
                out.add((base / name).resolve())


def _collect_video_existence(base: Path, digest: Any) -> None:
    """Hash nested video file existence under ``base/videos`` without reading media bytes."""
    vdir = base / "videos"
    if not vdir.is_dir():
        digest.update(f"VDIR_MISSING\0{vdir}\0".encode())
        return
    digest.update(f"VDIR\0{vdir}\0".encode())
    visited: set[tuple[int, int]] = set()
    for dirpath, dirnames, filenames in os.walk(vdir, followlinks=True):
        cur = Path(dirpath)
        try:
            st = cur.stat()
        except OSError:
            dirnames[:] = []
            continue
        vid = (st.st_dev, st.st_ino)
        if vid in visited:
            dirnames[:] = []
            continue
        visited.add(vid)
        dirnames[:] = sorted(
            d for d in dirnames if d not in ("__pycache__", ".git", ".hg", ".sl")
        )
        rel = cur.relative_to(vdir).as_posix()
        digest.update(f"VSUB\0{rel}\0".encode())
        for name in sorted(filenames):
            digest.update(f"VF\0{name}\0".encode())


def _input_fingerprint(task: dict[str, Any], ref: Any) -> str:
    """Digest of the source parquet/HDF5/metadata/mask files feeding one shard."""
    files: set[Path] = set()
    missing: set[str] = set()
    for raw in getattr(ref, "paths", ()) or ():
        p = Path(raw)
        if p.is_file():
            files.add(p.resolve())
        elif p.is_dir():
            _collect_dir_inputs(p, files)
        else:
            missing.add(os.path.abspath(str(p)))

    root_path = Path(task["root"])
    meta_roots: list[Path] = [root_path]
    ref_meta = getattr(ref, "meta", None) or {}
    split_root = ref_meta.get("split_root")
    if split_root:
        sp = Path(str(split_root))
        split_dir = sp if sp.is_absolute() else root_path / sp
        if split_dir.is_dir():
            meta_roots.append(split_dir)
        else:
            missing.add(os.path.abspath(str(split_dir)))
    for key in ("subset_root", "suite_dir", "part_dir", "meta_dir", "part"):
        val = ref_meta.get(key)
        if val:
            meta_roots.append(Path(str(val)))
    for copy_dir in ref_meta.get("copies") or ():
        if copy_dir:
            meta_roots.append(Path(str(copy_dir)))
    seen_roots: set[Path] = set()
    for base in meta_roots:
        if base.is_dir():
            resolved = base.resolve()
            if resolved not in seen_roots:
                seen_roots.add(resolved)
                _collect_meta_files(resolved, files)

    ghost_mask_dir = (task.get("kwargs") or {}).get("ghost_mask_dir")
    if ghost_mask_dir:
        gm_dir = Path(str(ghost_mask_dir))
        if "/" in ref.key:
            split, root_name = ref.key.split("/", 1)
            mask_path = gm_dir / f"{split}__{root_name}.npz"
            if mask_path.is_file():
                files.add(mask_path.resolve())
            else:
                missing.add(os.path.abspath(str(mask_path)))
        gm_manifest = gm_dir / "MANIFEST.json"
        if gm_manifest.is_file():
            files.add(gm_manifest.resolve())

    for bundled_name in BUNDLED_FILES.get(task["member"], ()):
        bp = BUNDLED_DIR / bundled_name
        if bp.is_file():
            files.add(bp.resolve())

    digest = hashlib.sha256()
    if split_root is not None:
        digest.update(f"SPLIT_ROOT\0{split_root}\0".encode())
    for path_str in sorted(missing):
        digest.update(f"MISSING\0{path_str}\0".encode())
    for path in sorted(files, key=str):
        try:
            st = path.stat()
        except OSError:
            digest.update(f"MISSING\0{path}\0".encode())
            continue
        if st.st_size <= _SMALL_HASH_BYTES:
            digest.update(
                f"FILE\0{path}\0{st.st_size}\0{st.st_mtime_ns}\0{sha256_file(path)}\0".encode()
            )
        else:
            digest.update(
                f"FILE\0{path}\0{st.st_size}\0{st.st_mtime_ns}\0{st.st_ino}\0".encode()
            )
    if task.get("member") == "robocoin":
        video_bases: set[Path] = set()
        for copy_dir in ref_meta.get("copies") or ():
            if copy_dir:
                video_bases.add(Path(str(copy_dir)).resolve())
        for key in ("meta_dir", "part_dir"):
            val = ref_meta.get(key)
            if val:
                video_bases.add(Path(str(val)).resolve())
        for raw in getattr(ref, "paths", ()) or ():
            p = Path(raw)
            if len(p.parents) >= 3 and p.parent.parent.name == "data":
                video_bases.add(p.parent.parent.parent.resolve())
        if not video_bases and root_path.is_dir():
            video_bases.add(root_path.resolve())
        for vbase in sorted(video_bases, key=str):
            _collect_video_existence(vbase, digest)
    return digest.hexdigest()


def _shard_identity(task: dict[str, Any], ref: Any) -> dict[str, Any]:
    return {
        "member": task["member"],
        "root": task["root"],
        "kwargs": task["kwargs"],
        "key": ref.key,
        "fingerprint": task["fingerprint"],
        "inputs_sha256": _input_fingerprint(task, ref),
    }


def _cached_record(path: Path, identity: dict[str, Any]) -> dict[str, Any] | None:
    """The record of an already-extracted shard whose identity and bytes still match, else None."""
    sidecar = path.with_name(path.name + ".json")
    if not (path.is_file() and sidecar.is_file()):
        return None
    try:
        saved = json.loads(sidecar.read_text())
    except ValueError:
        return None
    if saved.get("identity") != identity or saved.get("sha256") != sha256_file(path):
        return None
    return {**saved["record"], "out": str(path), "cached": True}


def _failure(
    task: dict[str, Any], key: str | None, exc: BaseException
) -> dict[str, Any]:
    return {
        "member": task["member"],
        "key": key,
        "root": task["root"],
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc()[-4000:],
    }


def _extract_refs(task: dict[str, Any], refs: list[Any]) -> dict[str, Any]:
    """Every shard of one task; a failing shard is recorded and the rest go on."""
    records, failures = [], []
    source = _source(task["member"], task["root"], task["kwargs"])
    for ref in refs:
        path = shard_path(Path(task["rows_dir"]), task["member"], ref.key)
        identity = _shard_identity(task, ref)
        cached = _cached_record(path, identity)
        if cached is not None:
            records.append(cached)
            continue
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            record = extract_shard(source, ref, path, root=task["root"])
            sidecar = {
                "identity": identity,
                "sha256": sha256_file(path),
                "record": record,
            }
            write_json(path.with_name(path.name + ".json"), sidecar)
            records.append(record)
        except Exception as exc:  # noqa: BLE001
            failures.append(_failure(task, ref.key, exc))
    return {"records": records, "failures": failures}


def plan_root(task: dict[str, Any]) -> dict[str, Any]:
    """Enumerate the shards of one (member, root); a fused task also extracts them."""
    from .row_sources import sampler_knobs  # noqa: PLC0415

    started = time.monotonic()
    out: dict[str, Any] = {
        "kind": "plan",
        "member": task["member"],
        "root": task["root"],
    }
    try:
        source = _source(task["member"], task["root"], task["kwargs"])
        refs = list(source.iter_shards())
        out.update(
            width=int(source.declared_width()), refs=refs, sampler=sampler_knobs(source)
        )
        if task["extract"]:
            out.update(_extract_refs(task, refs))
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-4000:]
    out["seconds"] = round(time.monotonic() - started, 1)
    return out


def extract_unit(task: dict[str, Any]) -> dict[str, Any]:
    """Extract one unit of shards of a planned (member, root)."""
    started = time.monotonic()
    out: dict[str, Any] = {
        "kind": "unit",
        "member": task["member"],
        "root": task["root"],
    }
    try:
        out.update(_extract_refs(task, task["refs"]))
    except Exception as exc:  # noqa: BLE001
        out["records"] = []
        out["failures"] = [_failure(task, ref.key, exc) for ref in task["refs"]]
    out["seconds"] = round(time.monotonic() - started, 1)
    return out


class Extraction:
    """Plans and extracts every member over one spawn pool."""

    def __init__(
        self,
        roots: dict[str, list[str]],
        kwargs: dict[str, dict[str, Any]],
        *,
        rows_dir: Path,
        workers: int,
        fingerprint: str,
        max_shards: int | None,
    ) -> None:
        self.roots, self.kwargs = roots, kwargs
        self.rows_dir, self.workers = rows_dir, workers
        self.fingerprint, self.max_shards = fingerprint, max_shards
        self.planned: dict[str, dict[int, list[Any]]] = {m: {} for m in roots}
        self.plan_failed: dict[str, set[int]] = {m: set() for m in roots}
        self.selected: dict[str, list[tuple[int, Any]]] = {}
        self.records: dict[str, list[dict[str, Any]]] = {m: [] for m in roots}
        self.samplers: dict[str, dict[str, Any]] = {}
        self.failures: list[dict[str, Any]] = []
        self.open_tasks: collections.Counter[str] = collections.Counter()
        self.seconds: collections.Counter[str] = collections.Counter()

    def fused(self, member: str) -> bool:
        """Whether the member's plan task also extracts (its source reads the whole root)."""
        return MEMBERS[member].schedule == WHOLE_ROOT and self.max_shards is None

    def _task(self, member: str, index: int) -> dict[str, Any]:
        return {
            "kind": "plan",
            "member": member,
            "root_index": index,
            "root": self.roots[member][index],
            "kwargs": self.kwargs[member],
            "rows_dir": str(self.rows_dir),
            "fingerprint": self.fingerprint,
            "extract": self.fused(member),
        }

    def initial_tasks(self) -> list[dict[str, Any]]:
        tasks = [
            self._task(m, i)
            for m, roots in self.roots.items()
            for i in range(len(roots))
        ]
        return sorted(tasks, key=lambda t: (not t["extract"], t["member"]))

    def accept(
        self, task: dict[str, Any], result: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Fold one finished task in; return the follow-up extraction units."""
        member = task["member"]
        self.open_tasks[member] -= 1
        self.seconds[member] += float(result.get("seconds", 0.0))
        self.failures.extend(result.get("failures", []))
        self.records[member].extend(result.get("records", []))
        if result["kind"] != "plan":
            return []
        if "error" in result:
            self.plan_failed[member].add(task["root_index"])
            self.failures.append(
                {
                    "member": member,
                    "key": None,
                    "root": task["root"],
                    "error": result["error"],
                    "traceback": result.get("traceback", ""),
                }
            )
        else:
            self.planned[member][task["root_index"]] = result["refs"]
            self.samplers.setdefault(fit_name(member), result["sampler"])
        if len(self.planned[member]) + len(self.plan_failed[member]) < len(
            self.roots[member]
        ):
            return []
        return self._select(member)

    def _select(self, member: str) -> list[dict[str, Any]]:
        """Apply the shard cap and the repeated-key check, then cut the member into units."""
        if self.plan_failed[member]:
            return []
        pairs = [
            (i, ref)
            for i in sorted(self.planned[member])
            for ref in self.planned[member][i]
        ]
        counts = collections.Counter(ref.key for _, ref in pairs)
        repeated = sorted(key for key, n in counts.items() if n > 1)
        if repeated:
            self.failures.append(
                {
                    "member": member,
                    "key": repeated[0],
                    "root": None,
                    "error": f"{len(repeated)} shard keys repeat across roots: {repeated[:5]}",
                    "traceback": "",
                }
            )
            return []
        if self.max_shards is not None:
            pairs = pairs[: self.max_shards]
        self.selected[member] = pairs
        if self.fused(member):
            return []
        by_root: dict[int, list[Any]] = {}
        for index, ref in pairs:
            by_root.setdefault(index, []).append(ref)
        spec = MEMBERS[member]
        units = []
        for index, refs in sorted(by_root.items()):
            if spec.schedule == SLICED:
                size = max(1, math.ceil(len(refs) / spec.slices))
                chunks = [refs[i : i + size] for i in range(0, len(refs), size)]
            elif spec.schedule == WHOLE_ROOT:
                chunks = [refs]
            else:
                chunks = [[ref] for ref in refs]
            base = {**self._task(member, index), "kind": "unit"}
            units += [{**base, "refs": chunk} for chunk in chunks if chunk]
        self.open_tasks[member] += len(units)
        return units

    def member_done(self, member: str) -> bool:
        return member in self.selected and self.open_tasks[member] == 0

    def run(self) -> None:
        pending = self.initial_tasks()
        for task in pending:
            self.open_tasks[task["member"]] += 1
        restarts = 0
        while pending:
            pending = self._run_pool(pending)
            if pending:
                restarts += 1
                if restarts > POOL_RESTARTS:
                    for task in pending:
                        self.failures.append(
                            {
                                "member": task["member"],
                                "key": None,
                                "root": task["root"],
                                "error": "the worker pool broke repeatedly; task not run",
                                "traceback": "",
                            }
                        )
                    return
                logger.warning(
                    "worker pool broke; restarting it (%d pending tasks)", len(pending)
                )

    def _run_pool(self, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run ``tasks`` and their follow-ups; return what a broken pool left unfinished."""
        futures: dict[Any, dict[str, Any]] = {}
        last = time.monotonic()
        with ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(logging.getLogger().getEffectiveLevel(),),
        ) as pool:

            def submit(task: dict[str, Any]) -> None:
                fn = plan_root if task["kind"] == "plan" else extract_unit
                futures[pool.submit(fn, task)] = task

            for task in tasks:
                submit(task)
            while futures:
                done, _ = wait(
                    list(futures), timeout=HEARTBEAT_S, return_when=FIRST_COMPLETED
                )
                for future in done:
                    task = futures.pop(future)
                    try:
                        result = future.result()
                    except BrokenProcessPool:
                        return [task, *futures.values()]
                    for follow in self.accept(task, result):
                        submit(follow)
                    if self.member_done(task["member"]):
                        self._prune(task["member"])
                if time.monotonic() - last >= HEARTBEAT_S or not futures:
                    last = time.monotonic()
                    logger.info(
                        "extraction: %d shards done, %d failures, open tasks %s",
                        sum(len(v) for v in self.records.values()),
                        len(self.failures),
                        {k: v for k, v in self.open_tasks.items() if v},
                    )
        return []

    def _prune(self, member: str) -> None:
        """Delete every file of the member's rows directory that is not a selected shard."""
        keep = {
            shard_path(self.rows_dir, member, ref.key).name
            for _, ref in self.selected[member]
        }
        directory = Path(self.rows_dir) / fit_name(member)
        for path in sorted(directory.glob("*")) if directory.is_dir() else []:
            stem = (
                path.name[: -len(".json")]
                if path.name.endswith(".npz.json")
                else path.name
            )
            if stem not in keep:
                path.unlink()

    def manifest(self, seconds: float) -> dict[str, Any]:
        """The rows directory's manifest."""
        selected = {
            fit_name(m): {shard_filename(ref.key) for _, ref in pairs}
            for m, pairs in self.selected.items()
        }
        records = [
            r
            for m in self.roots
            for r in self.records[m]
            if Path(r["out"]).name in selected.get(fit_name(m), set())
        ]
        return build_manifest(
            records,
            self.failures,
            shards_requested=sum(len(v) for v in self.selected.values()),
            complete=all(self.member_done(m) for m in self.roots),
            capped=self.max_shards is not None,
            samplers=self.samplers,
            seconds=seconds,
        )


def fit_stage(
    rows_dir: Path,
    stats_dir: Path,
    *,
    specs: Mapping[str, Sequence[Block]],
    filenames: Mapping[str, str],
    known_members: Sequence[str],
    pin_from: str | None,
    expected_capped: bool,
    stamp: str,
    pin_pool: Sequence[str] = SHARED_POOL,
) -> dict[str, Any]:
    """Fit or adopt ``action_scale_pin.json``, fit every member adopting it, and check the files."""
    stats_dir.mkdir(parents=True, exist_ok=True)
    pin_path = stats_dir / PIN_NAME
    if pin_from:
        _, scalars = load_pin(pin_from)
        copy_atomic(Path(pin_from), pin_path)
        pin_info: dict[str, Any] = {"source": os.path.abspath(pin_from), **scalars}
    else:
        samples, masks, _ = load_rows_dir(rows_dir, members=pin_pool)
        composed, pin_info = compose_shared_pin(
            samples, masks, specs, seed=FAMILY_SEED, stamp=stamp, pool=pin_pool
        )
        del samples, masks
        write_json(pin_path, composed)
    pin = json.loads(pin_path.read_text())
    pin_info.update(file=PIN_NAME, sha256=sha256_file(pin_path))
    result = fit_members(
        rows_dir,
        pin_path,
        stats_dir,
        specs=specs,
        filenames=filenames,
        known_members=known_members,
        seed=FAMILY_SEED,
        pool_per_dataset=MEMBER_POOL_PER_DATASET,
        fitted_on=stamp,
    )
    written = set(result.get("written", {}))
    refused = set(result.get("refused_identity", []))
    checks = check_member_files(
        stats_dir,
        filenames,
        pin_scalars(pin),
        expected_capped=expected_capped,
        widths={name: specs[name][-1][2] for name in filenames},
    )
    for name, filename in sorted(filenames.items()):
        if name not in written:
            reason = (
                "not newly written by this fit (refused as identity affine)"
                if name in refused
                else "not newly written by this fit (no rows fitted)"
            )
            checks[name] = {"ok": False, "file": filename, "error": reason}
    return {
        "pin": pin_info,
        "written": result.get("written", {}),
        "refused_identity": result["refused_identity"],
        "checks": checks,
    }


def fitted_on() -> str:
    """The UTC time stamp recorded in the fitted files."""
    return f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} stats_fit"


def run(args: argparse.Namespace) -> int:
    """Extract the rows, fit the pin and the member files, check them and write them out."""
    started = time.monotonic()
    out_dir = Path(args.out).resolve()
    work = Path(args.work_dir).resolve()
    if work == out_dir or out_dir in work.parents:
        raise SystemExit("--work-dir must not be --out or inside it")
    rows_dir = work / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=".stats_fit_stage_", dir=out_dir))
    try:
        return _run_in_stage(args, started, out_dir, work, rows_dir, stage_dir)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _run_in_stage(
    args: argparse.Namespace,
    started: float,
    out_dir: Path,
    work: Path,
    rows_dir: Path,
    stage_dir: Path,
) -> int:
    roots = args.roots
    kwargs = {member: member_kwargs(member, args) for member in roots}
    check_layout()
    for member in roots:
        expected_width(member)
    fingerprint = code_fingerprint()
    stamp = fitted_on()
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "fitted_on": stamp,
        "code_sha256": fingerprint,
        "protocol": {
            "shared_pool": list(args.pin_pool),
            "shared_pool_weighting": "dataset_equal_per_pool_min",
            "seed": FAMILY_SEED,
            "member_pool_per_dataset": MEMBER_POOL_PER_DATASET,
            "pin": PIN_NAME,
            "pin_source": "--pin-from" if args.pin_from else "fitted",
        },
        "capped": args.max_shards is not None,
        "max_shards": args.max_shards,
        "workers": args.workers,
    }
    for name in THREAD_ENV:
        os.environ[name] = "1"
    bundled = [
        name for member in sorted(roots) for name in BUNDLED_FILES.get(member, ())
    ]
    for name in bundled:
        copy_atomic(BUNDLED_DIR / name, stage_dir / name)
    extraction = Extraction(
        roots,
        kwargs,
        rows_dir=rows_dir,
        workers=args.workers,
        fingerprint=fingerprint,
        max_shards=args.max_shards,
    )
    extraction.run()
    manifest = extraction.manifest(time.monotonic() - started)
    write_json(rows_dir / MANIFEST_NAME, manifest)
    summary["seconds"] = {"extract": round(time.monotonic() - started, 1)}
    if not manifest["complete"]:
        summary["status"] = "extraction_failed"
        summary["failure_count"] = len(extraction.failures)
        summary["failures"] = extraction.failures[:200]
        summary["members"] = {
            m: {
                "shards_planned": len(extraction.selected.get(m, [])),
                "shards_extracted": len(extraction.records[m]),
                "failures": sum(f["member"] == m for f in extraction.failures),
            }
            for m in roots
        }
        return _finish(summary, work, None)

    fit_started = time.monotonic()
    names = sorted(fit_name(m) for m in roots)
    specs = {fit_name(m): blocks_for(m) for m in roots}
    filenames = {fit_name(m): MEMBERS[m].stats_file for m in roots}
    try:
        fitted = fit_stage(
            rows_dir,
            stage_dir,
            specs=specs,
            filenames=filenames,
            known_members=[fit_name(m) for m in MEMBERS],
            pin_from=args.pin_from,
            expected_capped=args.max_shards is not None,
            stamp=stamp,
            pin_pool=args.pin_pool,
        )
    except (ValueError, KeyError, OSError, AssertionError) as exc:
        summary["status"] = "fit_failed"
        summary["failures"] = [{"error": f"{type(exc).__name__}: {exc}"}]
        summary["traceback"] = traceback.format_exc()[-4000:]
        summary["seconds"]["fit"] = round(time.monotonic() - fit_started, 1)
        return _finish(summary, work, None)
    checks = fitted["checks"]
    summary["pin"] = fitted["pin"]
    summary["refused_identity"] = fitted["refused_identity"]
    summary["seconds"]["fit"] = round(time.monotonic() - fit_started, 1)
    summary["members"] = {
        member_of(name): _member_summary(name, stage_dir, extraction, checks[name])
        for name in names
    }
    ok = all(entry["ok"] for entry in checks.values())
    summary["status"] = "ok" if ok else "check_failed"
    summary["failures"] = [
        {"member": member_of(name), "error": entry.get("error")}
        for name, entry in checks.items()
        if not entry["ok"]
    ]
    if not ok:
        return _finish(summary, work, None)
    for name in [PIN_NAME, *sorted(filenames.values()), *bundled]:
        os.replace(stage_dir / name, out_dir / name)
    summary["bundled"] = {name: sha256_file(out_dir / name) for name in bundled}
    return _finish(summary, work, out_dir)


def _member_summary(
    name: str, stats_dir: Path, extraction: Extraction, check: dict[str, Any]
) -> dict[str, Any]:
    """One member's line of SUMMARY.json."""
    member = member_of(name)
    entry: dict[str, Any] = {
        "roots": len(extraction.roots[member]),
        "shards_planned": len(extraction.selected.get(member, [])),
        "shards_cached": sum(1 for r in extraction.records[member] if r.get("cached")),
        "extract_seconds": round(extraction.seconds[member], 1),
        "file": check.get("file"),
        "load_check_ok": bool(check.get("ok")),
    }
    if check.get("error"):
        entry["load_check_error"] = check["error"]
    path = stats_dir / str(check.get("file"))
    if path.is_file():
        blob = json.loads(path.read_text())
        prov = blob.get("provenance") or {}
        entry.update(
            sha256=sha256_file(path),
            rows=prov.get("rows"),
            shards=prov.get("shards"),
            masked_channel_fraction=prov.get("masked_channel_fraction"),
            shared_median_dist_m=blob.get("shared_median_dist_m"),
        )
    return entry


def _finish(summary: dict[str, Any], work: Path, out_dir: Path | None) -> int:
    """Write SUMMARY.json (to ``--out`` on success, else to the work dir); return the exit code."""
    summary["seconds"]["total"] = round(
        sum(v for k, v in summary["seconds"].items() if k != "total"), 1
    )
    target = (out_dir or work) / SUMMARY_NAME
    write_json(target, summary)
    if summary["status"] == "ok":
        logger.info(
            "wrote %d stats files and %s to %s",
            len(summary["members"]),
            SUMMARY_NAME,
            out_dir,
        )
        return 0
    logger.error(
        "%s: %s; see %s", summary["status"], summary.get("failures", [])[:3], target
    )
    return 1


def build_parser() -> argparse.ArgumentParser:
    """The command-line parser."""
    parser = argparse.ArgumentParser(
        prog="python -m cosmos_framework.data.generator.action.stats_fit",
        description=__doc__,
    )
    parser.add_argument(
        "--root",
        action="append",
        default=[],
        metavar="MEMBER=PATH",
        help="a member's training root; repeat it for several members or several roots of one "
        "member. A PATH ending in /* stands for every subdirectory holding meta/info.json.",
    )
    parser.add_argument(
        "--out",
        help="directory the stats files, action_scale_pin.json, the bundled files and SUMMARY.json go to",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="scratch directory for the extracted rows (reused on a re-run); default: a "
        "stats_fit_work directory under the system temporary directory",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, os.cpu_count() or 1),
        help="extraction processes; default: min(16, number of CPUs)",
    )
    parser.add_argument(
        "--max-shards",
        type=int,
        default=None,
        help="read at most K shards per member, for a quick end-to-end test; the files are then "
        "marked extraction_capped and are not comparable with a full fit",
    )
    parser.add_argument(
        "--pin-from",
        default=None,
        metavar="FILE",
        help="adopt this action_scale_pin.json instead of fitting it from droid, robocasa365 and robotwin",
    )
    parser.add_argument(
        "--pin-pool",
        default=",".join(member_of(name) for name in SHARED_POOL),
        metavar="MEMBERS",
        help="comma-separated members action_scale_pin.json is fitted from (default: "
        "droid,robocasa365,robotwin); e.g. droid to train on DROID alone",
    )
    parser.add_argument(
        "--egodex-ghost-mask-dir",
        default=None,
        help="the EgoDex ghost-hand mask directory; required with --root egodex=...",
    )
    parser.add_argument(
        "--list-members", action="store_true", help="print the members and exit"
    )
    parser.add_argument(
        "--log-level", default="INFO", help="logging level; default: INFO"
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parsed and validated command-line arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_members:
        return args
    if not args.out:
        parser.error("--out is required")
    if not args.root:
        parser.error("give at least one --root MEMBER=PATH")
    try:
        args.roots = parse_roots(args.root)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.roots:
        parser.error("no normalizable members left after skipping unnormalized members")
    pool = [m.strip() for m in str(args.pin_pool).split(",") if m.strip()]
    unknown = sorted(set(pool) - set(MEMBERS))
    if not pool or unknown:
        parser.error(f"--pin-pool {args.pin_pool!r}: unknown members {unknown}")
    args.pin_pool = tuple(fit_name(m) for m in pool)
    missing = [m for m in pool if m not in args.roots]
    if missing and not args.pin_from:
        parser.error(
            f"action_scale_pin.json is fitted from {', '.join(pool)} (--pin-pool); missing --root for "
            f"{', '.join(missing)}. Give those roots, fit the pin from the members you have "
            "(e.g. --pin-pool droid), or adopt an existing pin with --pin-from FILE."
        )
    if args.pin_from and not Path(args.pin_from).is_file():
        parser.error(f"--pin-from {args.pin_from}: no such file")
    if "egodex" in args.roots:
        if not args.egodex_ghost_mask_dir:
            parser.error("--root egodex=... needs --egodex-ghost-mask-dir")
        if not Path(args.egodex_ghost_mask_dir).is_dir():
            parser.error(
                f"--egodex-ghost-mask-dir {args.egodex_ghost_mask_dir}: not a directory"
            )
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.max_shards is not None and args.max_shards < 1:
        parser.error("--max-shards must be at least 1")
    if args.work_dir is None:
        args.work_dir = str(Path(tempfile.gettempdir()) / "stats_fit_work")
    return args


def list_members() -> None:
    """Print every member with the stats file its reader loads."""
    for member, spec in MEMBERS.items():
        print(f"{member:22s} {spec.stats_file}")


def main(argv: list[str] | None = None) -> int:
    """Run the command line; the exit code is 0 only when every file passed the load check."""
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format=LOG_FORMAT,
        stream=sys.stderr,
    )
    if args.list_members:
        list_members()
        return 0
    return run(args)
