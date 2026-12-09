# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Member stats files: every member fitted together, adopting the shared scales of a pin file."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .extract import load_rows_dir
from .fitter import adopted_rel_scales, Block, fit, is_identity_affine

logger: logging.Logger = logging.getLogger(__name__)

MEMBER_POOL_PER_DATASET = 1_000_000_000
FITTER = "cosmos_framework.data.generator.action.stats_fit"
ROW_SOURCES = "cosmos_framework.data.generator.action.stats_fit.row_sources"


def write_json(path: Path, blob: Any) -> None:
    """Write ``blob`` as indented JSON through a temporary file and a rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial-{os.getpid()}")
    partial.write_text(json.dumps(blob, indent=1) + "\n")
    os.replace(partial, path)


def member_provenance(
    name: str,
    manifest: Mapping[str, Any],
    blob: Mapping[str, Any],
    pin_path: Path,
    pin: Mapping[str, Any],
    shared: Mapping[str, Any],
) -> dict[str, Any]:
    """How one member's file was made: sampler, shards, rows, mask and the pooled context."""
    entry = manifest.get("per_dataset", {}).get(name, {})
    return {
        "fitter": FITTER,
        "row_source": f"{ROW_SOURCES}.{name}",
        "sampler": {"roots": entry.get("roots", []), **entry.get("sampler", {})},
        "shards": {
            "contributing": entry.get("shards", 0) - entry.get("shards_empty", 0),
            "read": entry.get("shards", 0),
            "empty": entry.get("shards_empty", 0),
        },
        "rows": entry.get("rows", 0),
        "masked_channel_fraction": entry.get("masked_channel_fraction"),
        "mask_carried": shared["mask_carried"].get(name),
        "extraction_complete": manifest.get("complete"),
        "extraction_capped": bool(manifest.get("capped", False)),
        "shared_pos_scale": float(pin["scale"][0]),
        "shared_pos_scale_adopted_from": pin_path.name,
        "shared_pin_note": pin.get("_composed_note"),
        "shared_median_dist_m": blob.get("frame_dist_from_reference_m"),
        "rel_pool_members": shared["rel_fitted_from"],
        "rel_scales_pooled": shared["rel_scales"],
        "rel_adopted_from_pin": shared["rel_adopted"],
        "pool_members_present": shared["present"],
        "pool_members_absent": shared["absent"],
        "seed": shared["seed"],
        "pool_per_dataset": shared["pool_per_dataset"],
        "fitted_on": shared["fitted_on"],
    }


def fit_members(
    rows_dir: str | Path,
    pin_path: str | Path,
    out_dir: str | Path,
    *,
    specs: Mapping[str, Sequence[Block]],
    filenames: Mapping[str, str],
    known_members: Sequence[str],
    seed: int = 42,
    pool_per_dataset: int = MEMBER_POOL_PER_DATASET,
    fitted_on: str = "",
) -> dict[str, Any]:
    """Fit every member of ``rows_dir`` adopting ``pin_path`` and write one file per member."""
    rows_dir, pin_path, out_dir = Path(rows_dir), Path(pin_path), Path(out_dir)
    samples, masks, manifest = load_rows_dir(rows_dir, members=list(specs))
    if not samples:
        raise ValueError(f"{rows_dir}: nothing to fit")
    pinned = json.loads(pin_path.read_text())
    adopted = adopted_rel_scales(pinned)
    logger.info(
        "adopting the shared position scale %.10f and relative scalars %s from %s",
        float(pinned["scale"][0]),
        sorted(adopted),
        pin_path.name,
    )
    stats = fit(
        samples,
        {name: specs[name] for name in samples},
        pool_per_dataset,
        seed,
        pinned=pinned,
        masks=masks,
    )
    refused = sorted(name for name, blob in stats.items() if is_identity_affine(blob))
    for name in refused:
        logger.error(
            "not writing %s: the fit is the identity affine on every channel (offset 0, scale 1)",
            name,
        )
    any_aligned = next((b for b in stats.values() if "rel_scales" in b), {})
    shared = {
        "rel_scales": any_aligned.get("rel_scales", {}),
        "rel_fitted_from": {
            k: list(v) for k, v in (any_aligned.get("rel_fitted_from") or {}).items()
        },
        "rel_adopted": sorted(adopted),
        "present": sorted(samples),
        "absent": sorted(set(known_members) - set(samples)),
        "seed": seed,
        "pool_per_dataset": pool_per_dataset,
        "mask_carried": {k: masks.get(k) is not None for k in samples},
        "fitted_on": fitted_on,
    }
    written: dict[str, Path] = {}
    for name, blob in sorted(stats.items()):
        if name in refused:
            continue
        blob["provenance"] = member_provenance(
            name, manifest, blob, pin_path, pinned, shared
        )
        blob["shared_median_dist_m"] = blob.get("frame_dist_from_reference_m")
        path = out_dir / filenames[name]
        if path.name in {p.name for p in written.values()}:
            raise ValueError(f"{name} and another member both resolve to {path.name}")
        write_json(path, blob)
        written[name] = path
        logger.info(
            "%s: %d rows, shared_median_dist_m=%s -> %s",
            name,
            blob["rows_used"],
            blob["shared_median_dist_m"],
            path.name,
        )
    missing = sorted(set(filenames) - set(written))
    return {
        "written": {name: path.name for name, path in written.items()},
        "missing": missing,
        "refused_identity": refused,
        "rel_scales": shared["rel_scales"],
        "rel_fitted_from": shared["rel_fitted_from"],
    }
