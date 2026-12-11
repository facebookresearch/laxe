# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-frame ghost-hand masks for the EgoDex LeRobot v3.0 dataset.

When the hand tracker loses a hand, EgoDex still records a pose for it. Apple's original episode
files flag those frames with ``confidences/<side>Hand`` near zero; the LeRobot copy has no
confidences. This tool writes one mask per LeRobot root, ``<split>__<root>.npz`` with
``episode_index`` [E] int64, ``offset`` [E+1] int64, ``left_ghost`` [F] bool and ``right_ghost``
[F] bool (one flag per source frame, episodes in ``episode_index`` order), the files the EgoDex
reader loads from ``EGODEX_GHOST_MASK_DIR``.

Subcommands, in order:

* ``confidences``: wrist confidences of every episode in Apple's original HDF5 files, one ``.npz``
  per ``<folder>__<task>`` (folder ``part1``..``part5``, ``extra`` or ``test``).
* ``detect``: a pose-only detector over the LeRobot copy. A hand is a ghost on a frame where its
  finger joints, expressed in the wrist frame, moved at most ``--threshold`` mm since the previous
  frame (mean over joints): a lost hand keeps a frozen finger shape while its wrist moves.
* ``build``: the final masks. A root gets the confidence label (wrist confidence <= 1e-3) when its
  episodes match Apple's files, otherwise its detector mask. An Apple task folder holds the
  episodes ``0..N-1``; the LeRobot copy stores them in lexicographic order of their names, and a
  task split into ``<task>-part1..K`` roots holds the k-th consecutive chunk of ``0..N-1`` in
  part k. A match needs exactly one confidence file of the task and split with the stems
  ``0..N-1``, and the LeRobot frame count for every episode.

Example::

    python egodex_ghost_masks.py confidences --src EgoDex --out egodex_conf --workers 16
    python egodex_ghost_masks.py detect --root EgoDex-LeRobot-v3.0 --out egodex_detector
    PYTHONPATH=<release>/cosmos_framework python egodex_ghost_masks.py build \\
        --conf egodex_conf --detector egodex_detector --out egodex_ghost_masks
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

GHOST_CONFIDENCE = 1e-3  # a wrist confidence at or below this marks a lost hand
DEFAULT_THRESHOLD_MM = 3.162e-4
POSE_PREFIX = "observation.state."
MASK_KEYS = ("offset", "left_ghost", "right_ghost")
CONF_KEYS = ("episode", "n_frames", "offset", "left_wrist", "right_wrist")
MASK_MODULE = (
    "cosmos_framework",
    "data",
    "generator",
    "action",
    "datasets",
    "egodex_ghost_mask.py",
)


def _save_npz_atomic(dst: Path, **arrays: np.ndarray) -> None:
    tmp = dst.with_name(dst.name + ".part")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, dst)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------------- confidences


def _finger_keys(keys: list[str], side: str) -> list[str]:
    return [k for k in keys if k.startswith(side) and ("Finger" in k or "Thumb" in k)]


def episode_confidences(path: Path) -> dict | None:
    """Wrist confidences of one episode file; None without a complete ``confidences`` group."""
    import h5py

    try:
        with h5py.File(path, "r") as f:
            if "confidences" not in f:
                return None
            conf = f["confidences"]
            keys = list(conf.keys())
            out: dict = {}
            n = None
            for side in ("left", "right"):
                if side + "Hand" not in conf:
                    return None
                wrist = np.asarray(conf[side + "Hand"], dtype=np.float32).ravel()
                if n is None:
                    n = wrist.shape[0]
                elif wrist.shape[0] != n:
                    return None
                # Every finger joint must have one value per frame too.
                if any(
                    int(np.prod(conf[k].shape)) != n for k in _finger_keys(keys, side)
                ):
                    return None
                out[side + "_wrist"] = wrist
            out["n"] = n
            out["task"] = str(f.attrs.get("task", path.parent.name))
            return out
    except Exception:  # noqa: BLE001 - an unreadable file counts as unlabelled
        return None


def _parallel_map(fn, items: list, workers: int):
    if workers <= 1:
        yield from map(fn, items)
        return
    with ProcessPoolExecutor(workers) as pool:
        yield from pool.map(fn, items, chunksize=32)


def cmd_confidences(args: argparse.Namespace) -> int:
    src, out = Path(args.src), Path(args.out)
    files = sorted(src.rglob("*.hdf5")) if src.is_dir() else []
    if not files:
        print(f"no .hdf5 files under {src}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(files):,} hdf5 under {src}", flush=True)

    acc: dict[str, dict[str, list]] = defaultdict(
        lambda: {"episode": [], "n": [], "left_wrist": [], "right_wrist": []}
    )
    n_ok = n_nolabel = 0
    t0 = time.time()
    results = _parallel_map(episode_confidences, files, args.workers)
    for i, (path, ep) in enumerate(zip(files, results), 1):
        if ep is None:
            n_nolabel += 1
        else:
            # Keyed by folder AND task: the same task name occurs in more than one folder.
            key = f"{path.parent.parent.name or 'part?'}__{ep['task']}"
            d = acc[key]
            d["episode"].append(path.stem)
            d["n"].append(ep["n"])
            d["left_wrist"].append(ep["left_wrist"])
            d["right_wrist"].append(ep["right_wrist"])
            n_ok += 1
        if i % 5000 == 0:
            print(
                f"[{(time.time() - t0) / 60:5.1f}m] {i:,}/{len(files):,} labelled={n_ok:,} "
                f"unlabelled={n_nolabel:,}",
                flush=True,
            )

    for key, d in acc.items():
        stems = np.array(d["episode"])
        order = np.argsort(stems, kind="stable")
        n_frames = np.array(d["n"], np.int32)[order]
        offset = np.zeros(len(n_frames) + 1, np.int64)
        np.cumsum(n_frames, out=offset[1:])
        width = max(16, max(len(s) for s in d["episode"]))
        np.savez_compressed(
            out / f"{key}.npz",
            episode=stems[order].astype(f"U{width}"),
            n_frames=n_frames,
            offset=offset,
            left_wrist=np.concatenate([d["left_wrist"][j] for j in order]),
            right_wrist=np.concatenate([d["right_wrist"][j] for j in order]),
        )

    meta = {
        "hdf5_files": len(files),
        "labelled_episodes": n_ok,
        "unlabelled_episodes": n_nolabel,
        "task_files": len(acc),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (out / "_meta.json").write_text(json.dumps(meta, indent=1))
    print("[done]", json.dumps(meta), flush=True)
    if n_nolabel:
        print(
            f"WARNING: {n_nolabel:,} files had no complete `confidences` group or could not be "
            "read. Apple's original episode files carry one; re-processed copies of EgoDex do not.",
            flush=True,
        )
    return 0


# ------------------------------------------------------------------------------------- detect


def _finger_cols(cols: list[str], side: str) -> list[str]:
    return [
        c
        for c in cols
        if c.startswith(POSE_PREFIX + side) and ("Finger" in c or "Thumb" in c)
    ]


def _pose_matrices(table, column: str) -> np.ndarray:
    """``[rows, 4, 4]`` float64 from a column of nested 4x4 lists."""
    import pyarrow.compute as pc

    arr = table.column(column).combine_chunks()
    try:
        inner = arr.flatten()
        values = inner.flatten()
        regular = (
            arr.null_count == 0
            and inner.null_count == 0
            and values.null_count == 0
            and pc.min_max(pc.list_value_length(arr)).as_py() == {"min": 4, "max": 4}
            and pc.min_max(pc.list_value_length(inner)).as_py() == {"min": 4, "max": 4}
        )
    except (AttributeError, NotImplementedError, TypeError, ValueError):
        regular = False
    if regular:
        flat = values.to_numpy(zero_copy_only=False).astype(np.float64)
        return flat.reshape(len(arr), 4, 4)
    a = np.asarray(table.column(column).to_pylist(), dtype=np.float64)
    return a.reshape(a.shape[0], 4, 4)


def _dshape_mm(table, side: str) -> np.ndarray | None:
    """Per-frame mean finger-joint movement in the wrist frame, mm (NaN at frame 0)."""
    cols = table.column_names
    wrist_col = POSE_PREFIX + side + "Hand"
    fcols = _finger_cols(cols, side)
    if wrist_col not in cols or not fcols:
        return None
    wrist = _pose_matrices(table, wrist_col)
    n = wrist.shape[0]
    rot, trans = wrist[:, :3, :3], wrist[:, :3, 3]
    joints = np.stack(
        [_pose_matrices(table, c)[:, :3, 3] for c in fcols], 1
    )  # [F, J, 3]
    local = np.einsum(
        "fij,fkj->fki", np.transpose(rot, (0, 2, 1)), joints - trans[:, None, :]
    )
    d = np.full(n, np.nan, np.float32)
    if n > 1:
        step = np.linalg.norm(np.diff(local, axis=0), axis=-1).mean(1)
        d[1:] = (step * 1000.0).astype(np.float32)
    return d


def _meta_episode_lengths(root_dir: Path) -> dict[int, int] | None:
    """Explicit ``episode_index -> length`` from ``meta/episodes/``, or None if absent."""
    import pyarrow.parquet as pq

    ep_dir = root_dir / "meta" / "episodes"
    meta_files = sorted(ep_dir.rglob("*.parquet")) if ep_dir.is_dir() else []
    if not meta_files:
        return None
    out: dict[int, int] = {}
    for mf in meta_files:
        tbl = pq.read_table(mf, columns=["episode_index", "length"]).to_pydict()
        for ep_id, length in zip(tbl["episode_index"], tbl["length"]):
            key = int(ep_id)
            if key in out:
                raise ValueError(f"{mf}: duplicate episode_index {key}")
            out[key] = int(length)
    return out


def detect_root(
    root_dir: Path, threshold: float
) -> tuple[list[int], list[int], list[np.ndarray], list[np.ndarray]] | None:
    """``(episode_indices, frames, left_ghost, right_ghost)`` keyed by explicit episode/frame ids."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    data_dir = root_dir / "data"
    files = sorted(data_dir.rglob("*.parquet")) if data_dir.is_dir() else []
    if not files:
        return None
    by_episode: dict[int, list[tuple[pa.Table, str]]] = defaultdict(list)
    for f in files:
        names = pq.read_schema(f).names
        if "episode_index" not in names:
            continue
        if "frame_index" in names:
            order_col = "frame_index"
        elif "index" in names:
            order_col = "index"
        else:
            raise ValueError(
                f"{f}: parquet must carry 'frame_index' or 'index' to order frames explicitly"
            )
        wanted = {POSE_PREFIX + "leftHand", POSE_PREFIX + "rightHand"}
        wanted |= set(_finger_cols(names, "left")) | set(_finger_cols(names, "right"))
        cols = [
            c
            for c in names
            if c in ("episode_index", order_col) or c in wanted
        ]
        tbl = pq.read_table(f, columns=cols)
        ep = np.asarray(tbl.column("episode_index").to_numpy(zero_copy_only=False), dtype=np.int64)
        for e in np.unique(ep):
            sl = tbl.filter(pa.array(ep == e))
            by_episode[int(e)].append((sl, order_col))

    ep_ids: list[int] = []
    n_frames: list[int] = []
    lg: list[np.ndarray] = []
    rg: list[np.ndarray] = []
    for e in sorted(by_episode):
        pieces = by_episode[e]
        order_cols = {col for _, col in pieces}
        if len(order_cols) != 1:
            raise ValueError(
                f"{root_dir}: episode {e} mixes frame ordering columns {sorted(order_cols)}"
            )
        order_col = order_cols.pop()
        ep_tbl = pa.concat_tables([t for t, _ in pieces]) if len(pieces) > 1 else pieces[0][0]
        keys = np.asarray(
            ep_tbl.column(order_col).to_numpy(zero_copy_only=False), dtype=np.int64
        )
        perm = np.argsort(keys, kind="stable")
        sorted_keys = keys[perm]
        m = int(sorted_keys.size)
        if order_col == "frame_index":
            expected = np.arange(m, dtype=np.int64)
        else:
            expected = np.arange(int(sorted_keys[0]), int(sorted_keys[0]) + m, dtype=np.int64)
        if not np.array_equal(sorted_keys, expected):
            raise ValueError(
                f"{root_dir}: episode {e} has non-contiguous or duplicate {order_col} keys "
                f"(got {sorted_keys[:5].tolist()}..{sorted_keys[-5:].tolist()} for {m} rows)"
            )
        if not np.array_equal(perm, np.arange(m, dtype=np.int64)):
            ep_tbl = ep_tbl.take(pa.array(perm))
        dl = _dshape_mm(ep_tbl, "left")
        dr = _dshape_mm(ep_tbl, "right")
        if dl is None or dr is None:
            dl = np.full(m, np.nan, np.float32)
            dr = np.full(m, np.nan, np.float32)
        # Frame 0 has no measurement (NaN) and is never a ghost.
        ep_ids.append(e)
        n_frames.append(m)
        lg.append(np.nan_to_num(dl, nan=np.inf) <= threshold)
        rg.append(np.nan_to_num(dr, nan=np.inf) <= threshold)

    meta_lengths = _meta_episode_lengths(root_dir)
    if meta_lengths is not None:
        observed = dict(zip(ep_ids, n_frames))
        if observed != meta_lengths:
            missing_ep = sorted(set(meta_lengths) - set(observed))
            extra_ep = sorted(set(observed) - set(meta_lengths))
            bad_len = sorted(
                e
                for e in set(meta_lengths) & set(observed)
                if observed[e] != meta_lengths[e]
            )
            raise ValueError(
                f"{root_dir}: data parquets disagree with meta/episodes "
                f"(missing={missing_ep[:5]}, extra={extra_ep[:5]}, length_mismatch={bad_len[:5]})"
            )
    return ep_ids, n_frames, lg, rg


def cmd_detect(args: argparse.Namespace) -> int:
    root, out = Path(args.root), Path(args.out)
    if not 0 <= args.shard < args.num_shards:
        print("need 0 <= --shard < --num-shards", file=sys.stderr)
        return 2
    roots: list[tuple[str, str]] = []
    for split in ("train", "test"):
        d = root / split
        if not d.is_dir():
            print(
                f"{d} is missing: --root is the parent of train/ and test/",
                file=sys.stderr,
            )
            return 1
        roots += [(split, s) for s in sorted(p.name for p in d.iterdir() if p.is_dir())]
    mine = [r for i, r in enumerate(roots) if i % args.num_shards == args.shard]
    out.mkdir(parents=True, exist_ok=True)
    print(
        f"[shard {args.shard}/{args.num_shards}] {len(mine)} of {len(roots)} roots",
        flush=True,
    )

    t0 = time.time()
    summary = []
    for split, sub in mine:
        dst = out / f"{split}__{sub}.npz"
        if dst.exists():
            continue
        res = detect_root(root / split / sub, args.threshold)
        if res is None:
            print(f"[skip] {split}/{sub}: no parquet", flush=True)
            continue
        ep_ids, n_frames, lg, rg = res
        if not n_frames:
            continue
        off = np.zeros(len(n_frames) + 1, np.int64)
        np.cumsum(np.array(n_frames, np.int64), out=off[1:])
        left, right = np.concatenate(lg), np.concatenate(rg)
        _save_npz_atomic(
            dst,
            episode_index=np.array(ep_ids, np.int64),
            offset=off,
            left_ghost=left,
            right_ghost=right,
        )
        summary.append(
            {
                "root": f"{split}/{sub}",
                "episodes": len(n_frames),
                "frames": int(off[-1]),
                "left_ghost_frames": int(left.sum()),
                "right_ghost_frames": int(right.sum()),
                "threshold_mm": args.threshold,
            }
        )
        print(
            f"[{(time.time() - t0) / 60:5.1f}m] {split}/{sub}: {len(n_frames)} eps "
            f"L={left.mean():.4f} R={right.mean():.4f}",
            flush=True,
        )

    (out / f"_summary_shard{args.shard:03d}.json").write_text(
        json.dumps(summary, indent=1)
    )
    print(
        f"[done] {len(summary)} roots in {(time.time() - t0) / 60:.1f} min", flush=True
    )
    return 0


# -------------------------------------------------------------------------------------- build


def _load_mask_module():
    """``egodex_ghost_mask`` of the release's ``cosmos_framework``, found on ``PYTHONPATH``.

    Loaded from its file, so the package ``__init__`` modules (which import torch) do not run.
    """
    for entry in sys.path:
        path = Path(entry or os.getcwd()).joinpath(*MASK_MODULE)
        if path.is_file():
            spec = importlib.util.spec_from_file_location("egodex_ghost_mask", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise SystemExit(
        f"build needs {'/'.join(MASK_MODULE)} from this release: "
        "set PYTHONPATH=<release>/cosmos_framework"
    )


def _load_mask(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        if "episode_index" not in z.files:
            raise SystemExit(
                f"{path}: missing required 'episode_index' array; refusing to infer episode IDs "
                "from physical file order. Regenerate detector outputs with "
                "`egodex_ghost_masks.py detect`."
            )
        mask = {k: z[k] for k in MASK_KEYS}
        ep_idx = np.asarray(z["episode_index"], dtype=np.int64)
    off = mask["offset"]
    if (
        off.ndim != 1
        or off.size == 0
        or off[0] != 0
        or np.any(np.diff(off) < 0)
        or off[-1] != mask["left_ghost"].shape[0]
        or off[-1] != mask["right_ghost"].shape[0]
    ):
        raise SystemExit(f"{path}: offset does not partition the ghost flags")
    if (
        ep_idx.ndim != 1
        or ep_idx.shape[0] != off.shape[0] - 1
        or (ep_idx.size > 1 and np.any(np.diff(ep_idx) <= 0))
    ):
        raise SystemExit(f"{path}: invalid or unsorted episode_index")
    mask["episode_index"] = ep_idx
    return mask


def _load_confidences(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        conf = {k: z[k] for k in CONF_KEYS}
    conf["episode"] = [str(s) for s in conf["episode"]]
    off = conf["offset"]
    if (
        off.shape[0] != len(conf["episode"]) + 1
        or off[0] != 0
        or not np.array_equal(np.diff(off), conf["n_frames"])
        or off[-1] != conf["left_wrist"].shape[0]
        or off[-1] != conf["right_wrist"].shape[0]
    ):
        raise SystemExit(f"{path}: inconsistent confidence file")
    return conf


def _plan_group(gm, split, task, members, det, conf_keys, load_conf) -> dict:
    """``{file: (source, reason, mask, confidence key)}`` for the roots of one task and split."""

    def detector(reason: str, names: list[str] | None = None) -> dict:
        names = names or [name for _, _, name in members]
        return {name: ("detector", reason, det[name], None) for name in names}

    parts = [p for p, _, _ in members]
    if parts == [None]:
        ordered = members
    elif None not in parts and sorted(parts) == list(range(1, len(parts) + 1)):
        ordered = sorted(members)
    else:
        return detector(
            f"roots {sorted(r for _, r, _ in members)} are not parts 1..K of one task"
        )
    sizes = [int(det[name]["offset"].shape[0]) - 1 for _, _, name in ordered]
    for (_, _, name), sz in zip(ordered, sizes):
        if not np.array_equal(det[name]["episode_index"], np.arange(sz, dtype=np.int64)):
            return detector(
                f"{name}: non-dense episode_index cannot be matched positionally to Apple stems"
            )
    n = sum(sizes)
    keys = conf_keys.get((task, split), [])
    if not keys:
        return detector(f"no confidence file for task {task!r} in the {split} split")
    want = sorted(str(i) for i in range(n))
    hits = [k for k in keys if load_conf(k)["episode"] == want]
    if not hits:
        found = ", ".join(
            f"{k} ({len(load_conf(k)['episode'])} episodes)" for k in keys
        )
        return detector(
            f"no confidence file holds exactly the stems 0..{n - 1}: {found}"
        )
    if len(hits) > 1:
        return detector(f"ambiguous: {', '.join(hits)} all hold the stems 0..{n - 1}")

    key = hits[0]
    conf = load_conf(key)
    row = {s: i for i, s in enumerate(conf["episode"])}
    off = conf["offset"]
    plan = {}
    for (part, _root, name), stems in zip(
        ordered, gm.lerobot_split_part_stems(n, sizes)
    ):
        rows = [row[s] for s in stems]
        lengths = conf["n_frames"][rows].astype(np.int64)
        bad = int(np.sum(lengths != gm.mask_episode_lengths(det[name])))
        if bad:
            plan.update(
                detector(
                    f"{key}: frame counts differ from the LeRobot episodes in {bad} of "
                    f"{len(stems)} episodes",
                    [name],
                )
            )
            continue
        offset = np.zeros(len(rows) + 1, np.int64)
        np.cumsum(lengths, out=offset[1:])
        mask = {
            "episode_index": det[name]["episode_index"],
            "offset": offset,
            "left_ghost": np.concatenate(
                [conf["left_wrist"][off[r] : off[r + 1]] for r in rows]
            )
            <= GHOST_CONFIDENCE,
            "right_ghost": np.concatenate(
                [conf["right_wrist"][off[r] : off[r + 1]] for r in rows]
            )
            <= GHOST_CONFIDENCE,
        }
        where = f", part {part} of {len(ordered)}" if part else ""
        plan[name] = ("gt", f"{key}: stems 0..{n - 1}{where}", mask, key)
    return plan


def _describe(source, reason, key, mask, det, path: Path) -> dict:
    frames = int(mask["offset"][-1])
    n = max(frames, 1)
    agreement = (
        (mask["left_ghost"] == det["left_ghost"]).mean()
        + (mask["right_ghost"] == det["right_ghost"]).mean()
    ) / 2
    return {
        "source": source,
        "reason": reason,
        "confidence_file": f"{key}.npz" if key else None,
        "episodes": int(mask["offset"].shape[0]) - 1,
        "frames": frames,
        "left_ghost_frac": round(float(mask["left_ghost"].sum()) / n, 6),
        "right_ghost_frac": round(float(mask["right_ghost"].sum()) / n, 6),
        "frame_agreement_with_detector": round(float(agreement), 6),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def cmd_build(args: argparse.Namespace) -> int:
    conf_dir, det_dir, out = Path(args.conf), Path(args.detector), Path(args.out)
    if out.exists():
        print(f"--out {out} exists; give a new directory", file=sys.stderr)
        return 2
    for flag, d in (("--conf", conf_dir), ("--detector", det_dir)):
        if not d.is_dir():
            print(f"{flag} {d} is not a directory", file=sys.stderr)
            return 2
    gm = _load_mask_module()
    det_names = sorted(p.name for p in det_dir.glob("*__*.npz"))
    if not det_names:
        print(f"no <split>__<root>.npz in {det_dir}", file=sys.stderr)
        return 2
    conf_files = sorted(conf_dir.glob("*__*.npz"))
    if not conf_files:
        print(
            f"WARNING: no confidence files in {conf_dir}; every root gets its detector mask"
        )
    conf_keys: dict[tuple[str, str], list[str]] = defaultdict(list)
    for p in conf_files:
        folder, task = p.stem.split("__", 1)
        conf_keys[(task, "test" if folder == "test" else "train")].append(p.stem)

    groups: dict[tuple[str, str], list] = defaultdict(list)
    for name in det_names:
        split, root = name[: -len(".npz")].split("__", 1)
        part = gm.split_part_root(root)
        task = root if part is None else part[0]
        groups[(split, task)].append((None if part is None else part[1], root, name))

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        rows: dict[str, dict] = {}
        used: set[str] = set()
        for (split, task), members in sorted(groups.items()):
            det = {name: _load_mask(det_dir / name) for _, _, name in members}
            cache: dict[str, dict] = {}

            def load_conf(key: str, cache=cache) -> dict:
                if key not in cache:
                    cache[key] = _load_confidences(conf_dir / f"{key}.npz")
                return cache[key]

            plan = _plan_group(gm, split, task, members, det, conf_keys, load_conf)
            for name, (source, reason, mask, key) in sorted(plan.items()):
                dst = tmp / name
                if source == "gt":
                    gm.build_root_mask(
                        dst,
                        gm.mask_episode_lengths(mask),
                        mask["left_ghost"],
                        mask["right_ghost"],
                        episode_index=det[name]["episode_index"],
                    )
                    used.add(key)
                else:
                    shutil.copyfile(det_dir / name, dst)
                loaded_dst = _load_mask(dst)
                written = gm.mask_episode_lengths(loaded_dst)
                if not np.array_equal(
                    written, gm.mask_episode_lengths(det[name])
                ) or not np.array_equal(
                    loaded_dst["episode_index"], det[name]["episode_index"]
                ):
                    raise SystemExit(
                        f"{name}: written mask does not match the LeRobot episodes"
                    )
                rows[name] = _describe(source, reason, key, mask, det[name], dst)
        if sorted(rows) != det_names:
            raise SystemExit("not every detector root was written; nothing written")

        thresholds = set()
        for p in sorted(det_dir.glob("_summary_shard*.json")):
            for entry in json.loads(p.read_text()):
                if "threshold_mm" in entry:
                    thresholds.add(entry["threshold_mm"])
        counts: dict[str, int] = defaultdict(int)
        for r in rows.values():
            counts[r["source"]] += 1
        meta_path = conf_dir / "_meta.json"
        manifest = {
            "format": (
                "<split>__<root>.npz: episode_index [E] int64, offset [E+1] int64, left_ghost [F] "
                "bool, right_ghost [F] bool; one flag per source frame, episodes in episode_index "
                "order"
            ),
            "ghost_rule": {
                "gt": f"confidences/<side>Hand <= {GHOST_CONFIDENCE} in Apple's original file",
                "detector": (
                    "mean finger-joint movement in the wrist frame since the previous frame "
                    "<= detector_threshold_mm"
                ),
            },
            "detector_threshold_mm": sorted(thresholds) or None,
            "sources": dict(sorted(counts.items())),
            "inputs": {
                "confidences_meta": (
                    json.loads(meta_path.read_text()) if meta_path.is_file() else None
                ),
                "confidences_sha256": {p.name: _sha256(p) for p in conf_files},
                "detector_sha256": {n: _sha256(det_dir / n) for n in det_names},
            },
            "unused_confidence_files": sorted(
                f"{p.stem}.npz" for p in conf_files if p.stem not in used
            ),
            "roots": rows,
        }
        (tmp / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
        if out.exists():
            raise SystemExit(f"--out {out} appeared while building; nothing written")
        os.rename(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    print(f"wrote {len(rows)} roots to {out}: {dict(sorted(counts.items()))}")
    for name, r in rows.items():
        if r["source"] == "detector":
            print(f"  detector  {name}: {r['reason']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Per-frame ghost-hand masks for the EgoDex LeRobot v3.0 dataset. "
        "Run `confidences` and `detect`, then `build`."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser(
        "confidences",
        help="wrist confidences from Apple's original EgoDex HDF5 files",
        description="Extract confidences/leftHand and confidences/rightHand of every episode "
        "file under --src into one <folder>__<task>.npz per Apple folder and task.",
    )
    c.add_argument(
        "--src",
        required=True,
        help="directory holding Apple's unzipped EgoDex folders (part1..part5, extra, test)",
    )
    c.add_argument("--out", required=True, help="output directory (CONF_DIR)")
    c.add_argument(
        "--workers", type=int, default=8, help="parallel reader processes (default: 8)"
    )

    d = sub.add_parser(
        "detect",
        help="pose-only ghost-hand detector over the LeRobot copy",
        description="Write <split>__<root>.npz detector masks for the LeRobot roots of this "
        "shard. Existing outputs are kept, so an interrupted run can be restarted.",
    )
    d.add_argument(
        "--root",
        required=True,
        help="EgoDex LeRobot v3.0 copy: the directory holding train/ and test/",
    )
    d.add_argument("--out", required=True, help="output directory (DET_DIR)")
    d.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD_MM,
        help="a hand is a ghost on a frame whose mean finger-joint movement in the wrist frame "
        "is at most this many mm (default: %(default)s)",
    )
    d.add_argument(
        "--shard",
        type=int,
        default=0,
        help="process the roots i with i %% num_shards == shard (default: 0)",
    )
    d.add_argument(
        "--num-shards", type=int, default=1, help="number of shards (default: 1)"
    )

    b = sub.add_parser(
        "build",
        help="final masks: confidence labels where they match, detector masks elsewhere",
        description="Write one mask per detector root plus MANIFEST.json into a new directory. "
        "Needs the release's cosmos_framework on PYTHONPATH.",
    )
    b.add_argument("--conf", required=True, help="CONF_DIR written by `confidences`")
    b.add_argument(
        "--detector", required=True, help="DET_DIR written by `detect` (all shards)"
    )
    b.add_argument(
        "--out", required=True, help="output directory (MASK_DIR); must not exist"
    )

    args = ap.parse_args()
    commands = {
        "confidences": cmd_confidences,
        "detect": cmd_detect,
        "build": cmd_build,
    }
    return commands[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
