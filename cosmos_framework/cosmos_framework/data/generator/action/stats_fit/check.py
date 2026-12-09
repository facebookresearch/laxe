# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Load check of fitted member stats files against the pin they adopted."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .fitter import (
    BLANK_SCOPE,
    PER_CHANNEL_SCOPE,
    REL_GLOBAL_SCOPE,
    SHARED_POS_SCOPE,
    ALIGNED_SCOPES,
    SHARED_ACTION_BLOCKS,
)
from .pin import PIN_NAME

TOLERANCE = 1e-12


def check_scales(
    blocks: list[tuple[str, int, int]],
    scales: Mapping[str, Any],
    pin: Mapping[str, float],
) -> list[str]:
    """Problems with the shared prefix or with a block scale its scope pins."""
    problems: list[str] = []
    if tuple(blocks[: len(SHARED_ACTION_BLOCKS)]) != SHARED_ACTION_BLOCKS:
        problems.append(
            f"the first {len(SHARED_ACTION_BLOCKS)} blocks are {blocks[: len(SHARED_ACTION_BLOCKS)]}, "
            "not the aligned-layout shared prefix"
        )
    for label, lo, hi in blocks:
        meta = scales.get(label)
        if meta is None:
            problems.append(f"block {label!r} has no entry in block_scales")
            continue
        scope = str(meta.get("scope", ""))
        if scope not in ALIGNED_SCOPES:
            problems.append(f"block {label!r} has unknown scope {scope!r}")
            continue
        if scope == PER_CHANNEL_SCOPE:
            channel_scales = [float(v) for v in meta["scale"]]
            if len(channel_scales) != hi - lo or min(channel_scales) <= 0.0:
                problems.append(
                    f"per-channel block {label!r} carries {len(channel_scales)} scales for "
                    f"channels [{lo}:{hi}] or a non-positive one"
                )
            continue
        scale = float(meta["scale"])
        want = None
        if scope == SHARED_POS_SCOPE:
            want = pin["abs_pos"]
        elif scope == REL_GLOBAL_SCOPE:
            want = pin["rel_pos"] if label.endswith("pos") else pin["rel_joint"]
        elif scope == BLANK_SCOPE:
            want = 1.0
            offsets = meta.get("offset") or []
            if any(float(o) != 0.0 for o in offsets):
                problems.append(f"blank block {label!r} has nonzero offset {offsets}")
        if want is not None and abs(scale - want) > TOLERANCE:
            problems.append(
                f"block {label!r} has scope {scope!r} and scale {scale!r}, "
                f"but that scope pins {want!r}"
            )
    return problems


def check_stats_blob(
    blob: Mapping[str, Any],
    pin: Mapping[str, float],
    *,
    expected_capped: bool,
    expected_dim: int | None = None,
) -> list[str]:
    """Every problem that keeps a member file from loading as a pinned aligned-layout file."""
    problems: list[str] = []
    if blob.get("method") != "block_affine":
        problems.append(f"method is {blob.get('method')!r}, not 'block_affine'")
    if "rel_scales" not in blob:
        problems.append("no rel_scales key, so it is not an aligned-layout stats file")
    blocks = [
        (b["label"], int(b["start"]), int(b["stop"])) for b in blob.get("blocks", [])
    ]
    if not blocks:
        return problems + ["no blocks"]
    problems += check_scales(blocks, blob.get("block_scales", {}), pin)
    offset = np.asarray(blob.get("offset", []), dtype=np.float64)
    scale = np.asarray(blob.get("scale", []), dtype=np.float64)
    dim = int(blob.get("action_dim", -1))
    widths = {offset.size, scale.size, dim, blocks[-1][2]}
    if expected_dim is not None:
        widths.add(int(expected_dim))
    if len(widths) != 1:
        problems.append(
            f"widths disagree: offset {offset.size}, scale {scale.size}, action_dim {dim}, "
            f"blocks {blocks[-1][2]}"
            + ("" if expected_dim is None else f", reader {expected_dim}")
        )
    prov = blob.get("provenance") or {}
    checks = (
        (not np.isfinite(offset).all(), "non-finite offset"),
        (not (np.isfinite(scale).all() and (scale > 0).all()), "non-positive scale"),
        (
            sorted(blob.get("rel_adopted", [])) != ["rel_joint", "rel_pos"],
            "rel scalars not adopted from the pin",
        ),
        (
            prov.get("shared_pos_scale_adopted_from") != PIN_NAME,
            f"shared scale not adopted from {PIN_NAME}",
        ),
        (prov.get("extraction_complete") is not True, "extraction incomplete"),
        (
            prov.get("extraction_capped") is not expected_capped,
            f"extraction_capped is {prov.get('extraction_capped')!r}, expected {expected_capped}",
        ),
        (
            any(
                abs(float((blob.get("rel_scales") or {}).get(k, float("nan"))) - pin[k])
                > TOLERANCE
                or not np.isfinite(
                    float((blob.get("rel_scales") or {}).get(k, float("nan")))
                )
                for k in ("rel_pos", "rel_joint")
            ),
            "rel_scales differ from the pin",
        ),
    )
    problems += [message for bad, message in checks if bad]
    return problems


def check_member_files(
    stats_dir: str | Path,
    filenames: Mapping[str, str],
    pin: Mapping[str, float],
    *,
    expected_capped: bool,
    widths: Mapping[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """``member -> {ok, file[, error]}`` for every expected member file in ``stats_dir``."""
    report: dict[str, dict[str, Any]] = {}
    for name, filename in sorted(filenames.items()):
        entry: dict[str, Any] = {"ok": False, "file": filename}
        path = Path(stats_dir) / filename
        try:
            blob = json.loads(path.read_text())
            problems = check_stats_blob(
                blob,
                pin,
                expected_capped=expected_capped,
                expected_dim=None if widths is None else widths.get(name),
            )
            if problems:
                entry["error"] = "; ".join(problems)
            else:
                entry["ok"] = True
        except (OSError, ValueError, KeyError, TypeError) as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
        report[name] = entry
    return report
