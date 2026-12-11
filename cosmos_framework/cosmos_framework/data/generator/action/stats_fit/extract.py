# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shard extraction: one compressed npz of raw rows and ``action_valid`` per row-source shard."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

logger: logging.Logger = logging.getLogger(__name__)

MANIFEST_NAME = "MANIFEST.json"


def shard_filename(key: str) -> str:
    """A unique, sort-stable npz file name for a shard key."""
    slug = re.sub(r"[^0-9A-Za-z_.-]+", "_", key).strip("_") or "shard"
    return f"{slug[:96]}-{hashlib.sha256(key.encode()).hexdigest()[:8]}.npz"


def extract_shard(
    source: Any, ref: Any, out: str | Path, *, root: str
) -> dict[str, Any]:
    """Write one shard of a built row source to ``out`` and return its manifest record."""
    started = time.time()
    member, key = source.member, ref.key
    rows, valid = source.rows_for_shard(ref)
    rows = np.asarray(rows, dtype=np.float32)
    width = source.declared_width()
    if rows.size and (rows.ndim != 2 or rows.shape[1] != width):
        raise ValueError(
            f"{member}/{key}: rows are {rows.shape}, expected [N, {width}]"
        )
    if not np.isfinite(rows).all():
        bad = int((~np.isfinite(rows)).sum())
        raise ValueError(
            f"{member}/{key}: {bad} non-finite values in the extracted rows"
        )
    arrays: dict[str, np.ndarray] = {"rows": rows, "shard_key": np.array(key)}
    if valid is None:
        valid_frac = 1.0
    else:
        valid = np.asarray(valid, dtype=np.float32)
        if valid.shape != rows.shape:
            raise ValueError(
                f"{member}/{key}: action_valid is {valid.shape} but its rows are {rows.shape}"
            )
        arrays["action_valid"] = valid
        valid_frac = float(valid.mean()) if valid.size else 1.0
    partial = f"{out}.partial-{os.getpid()}.npz"
    np.savez_compressed(partial, **arrays)
    os.replace(partial, out)
    return {
        "member": member,
        "shard": key,
        "out": str(out),
        "rows": int(rows.shape[0]),
        "dim": int(rows.shape[1]) if rows.size else width,
        "valid_frac": valid_frac,
        "root": root,
        "seconds": round(time.time() - started, 1),
    }


def build_manifest(
    records: Iterable[Mapping[str, Any]],
    failures: Iterable[Mapping[str, Any]],
    *,
    shards_requested: int,
    complete: bool,
    capped: bool,
    samplers: Mapping[str, Any],
    seconds: float,
) -> dict[str, Any]:
    """The rows directory's manifest: per-member shard, row, mask and root counts."""
    results = list(records)
    failed = [[f"{f['member']}/{f['key']}", f["error"]] for f in failures]
    manifest: dict[str, Any] = {
        "shards_requested": int(shards_requested),
        "shards_ok": len(results),
        "failures": failed,
        "complete": bool(complete and not failed and len(results) == shards_requested),
        "capped": bool(capped),
        "per_dataset": {},
        "seconds": round(seconds, 1),
    }
    for member in sorted({r["member"] for r in results}):
        rs = [r for r in results if r["member"] == member]
        rows = sum(int(r["rows"]) for r in rs)
        manifest["per_dataset"][member] = {
            "shards": len(rs),
            "rows": rows,
            "dim": rs[0]["dim"],
            "shards_empty": sum(1 for r in rs if r["rows"] == 0),
            "masked_channel_fraction": (
                round(1.0 - sum(r["valid_frac"] * r["rows"] for r in rs) / rows, 6)
                if rows
                else None
            ),
            "roots": sorted({r["root"] for r in rs if r.get("root")}),
            "sampler": samplers.get(member, {}),
        }
    return manifest


def load_rows_dir(
    rows_dir: str | Path,
    members: Iterable[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray | None], dict[str, Any]]:
    """``(samples, masks, manifest)`` of a complete rows directory, zero-row members dropped."""
    rows_dir = Path(rows_dir)
    manifest_path = rows_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} is missing; extract the rows first")
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get("complete"):
        raise ValueError(
            f"{manifest_path} reports an incomplete extraction "
            f"({manifest.get('shards_ok')}/{manifest.get('shards_requested')} shards, "
            f"{len(manifest.get('failures', []))} failure(s))"
        )
    wanted = None if members is None else set(members)
    samples: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray | None] = {}
    for member in sorted(manifest.get("per_dataset", {})):
        if wanted is not None and member not in wanted:
            continue
        chunks: list[np.ndarray] = []
        valids: list[np.ndarray] = []
        any_mask = False
        for path in sorted((rows_dir / member).glob("*.npz")):
            with np.load(path, allow_pickle=False) as blob:
                rows = blob["rows"]
                valid = blob["action_valid"] if "action_valid" in blob.files else None
            chunks.append(rows)
            valids.append(np.ones_like(rows) if valid is None else valid)
            any_mask = any_mask or valid is not None
        if not chunks:
            continue
        samples[member] = np.concatenate(chunks).astype(np.float64)
        masks[member] = np.concatenate(valids).astype(np.float64) if any_mask else None
        masked = 0.0 if masks[member] is None else 1.0 - float(masks[member].mean())
        logger.info(
            "loaded %s: %d rows x %d, masked %.2f%%",
            member,
            samples[member].shape[0],
            samples[member].shape[1],
            100.0 * masked,
        )
    for name in sorted(k for k, v in samples.items() if len(v) == 0):
        logger.warning("dropping %s: 0 rows extracted", name)
        samples.pop(name)
        masks.pop(name, None)
    return samples, masks, manifest
