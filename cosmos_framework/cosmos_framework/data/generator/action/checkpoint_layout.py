# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The action layout a checkpoint was trained on: recorded in its config.yaml, checked before serving."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from cosmos_framework.data.generator.action.action_normalization import (
    normalizer_stats_dir,
)
from cosmos_framework.data.generator.action.domain_utils import (
    EMBODIMENT_TO_DOMAIN_ID,
    EMBODIMENT_TO_RAW_ACTION_DIM,
)

ACTION_LAYOUT_KEY = "action_layout"
NORMALIZER_KEY = "normalizer"

LAYOUT_FORMAT = 1
SERVED_MAX_ACTION_DIM = 96
ALIGNED_SUFFIX = "_aligned"
UNNORMALIZED_MEMBERS: frozenset[str] = frozenset({"humangen_human"})
_ALIGNED_FACTORY_RE = re.compile(r"(^|\.)get_action_(aligned|bucket)_dataset$")


class CheckpointLayoutError(RuntimeError):
    """The checkpoint was not trained on the action layout this code serves."""


def member_domain(member: str) -> str:
    """The aligned-layout domain a dataset's actions carry."""
    return f"{member}{ALIGNED_SUFFIX}"


def repo_stats_file(
    member: str, dataset_kwargs: Mapping[str, Any] | None = None
) -> Path | None:
    """The stats file ``member`` is normalised with, or None when none has been fitted."""
    if member in UNNORMALIZED_MEMBERS:
        return None
    kwargs = dict(dataset_kwargs or {})
    if kwargs.get("action_stats_path"):
        return Path(str(kwargs["action_stats_path"]))
    path = normalizer_stats_dir() / f"{member}_aligned_stats.json"
    return path if path.is_file() else None


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalizer_identity(
    member: str,
    *,
    action_normalization: str | None,
    dataset_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """What ``member`` is normalised with: ``none`` or a stats file (name and sha256)."""
    if action_normalization is None:
        return {"kind": "none"}
    path = repo_stats_file(member, dataset_kwargs)
    return {
        "kind": "repo_stats",
        "method": str(action_normalization),
        "file": None if path is None else path.name,
        "sha256": None if path is None else file_sha256(path),
    }


def served_normalizer(
    member: str, dataset_kwargs: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """What the servers normalise ``member`` with: its stats file, or ``none`` for action-free members."""
    return normalizer_identity(
        member,
        action_normalization=(
            None if member in UNNORMALIZED_MEMBERS else "block_affine"
        ),
        dataset_kwargs=dataset_kwargs,
    )


def member_layout(
    member: str, normalizer: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The record for ``member`` trained with ``normalizer`` (:func:`normalizer_identity`)."""
    domain = member_domain(member)
    if domain not in EMBODIMENT_TO_RAW_ACTION_DIM:
        raise KeyError(
            f"{member!r}: {domain!r} is not a registered aligned-layout domain"
        )
    return {
        "layout": LAYOUT_FORMAT,
        "domain": domain,
        "domain_id": int(EMBODIMENT_TO_DOMAIN_ID[domain]),
        "width": int(EMBODIMENT_TO_RAW_ACTION_DIM[domain]),
        NORMALIZER_KEY: dict(
            served_normalizer(member) if normalizer is None else normalizer
        ),
    }


def layout_record(
    members: Iterable[str], normalizers: Mapping[str, Mapping[str, Any]] | None = None
) -> dict[str, dict[str, Any]]:
    """``{member: member_layout(member, normalizers[member])}``, the value of a dataset node's ``action_layout``."""
    if normalizers is None:
        return {m: member_layout(m) for m in sorted(set(members))}
    return {m: member_layout(m, normalizers[m]) for m in sorted(set(members))}


def is_aligned_domain(domain_name: str | None) -> bool:
    return (
        bool(domain_name)
        and str(domain_name).endswith(ALIGNED_SUFFIX)
        and str(domain_name) in EMBODIMENT_TO_RAW_ACTION_DIM
    )


def checkpoint_config_path(checkpoint: str, explicit: str | None = None) -> Path | None:
    """The config.yaml the checkpoint's training run wrote, or None when none can be found."""
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise CheckpointLayoutError(f"checkpoint config {path} does not exist")
        return path
    if not checkpoint or "://" in checkpoint:
        return None
    ckpt = Path(checkpoint).expanduser()
    candidates = [ckpt / "config.yaml"]
    if ckpt.name == "model":
        ckpt = ckpt.parent
        candidates.append(ckpt / "config.yaml")
    if ckpt.parent.name == "checkpoints":
        candidates.append(ckpt.parent.parent / "config.yaml")
    return next((p for p in candidates if p.is_file()), None)


def load_checkpoint_config(path: Path) -> dict[str, Any]:
    import yaml

    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise CheckpointLayoutError(
            f"{path} is not a resolved training config (top level is {type(cfg).__name__})"
        )
    return cfg


def _datasets(cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    try:
        out = cfg["dataloader_train"]["dataloader"]["datasets"]
    except (KeyError, TypeError):
        return {}
    return out if isinstance(out, Mapping) else {}


def aligned_nodes(cfg: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """``{entry: dataset node}`` for every aligned-layout dataset entry of a resolved config."""
    out = {}
    for key, entry in _datasets(cfg).items():
        node = (entry or {}).get("dataset") if isinstance(entry, Mapping) else None
        if isinstance(node, Mapping) and _ALIGNED_FACTORY_RE.search(
            str(node.get("_target_", ""))
        ):
            out[str(key)] = node
    return out


def _target_name(target: Any) -> str:
    if isinstance(target, str):
        return target
    module = getattr(target, "__module__", "") or ""
    name = getattr(target, "__qualname__", getattr(target, "__name__", "")) or ""
    return f"{module}.{name}"


def plain(value: Any, *, resolve: bool = False) -> Any:
    """Nested mappings as plain dicts (an OmegaConf node or a dict alike)."""
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=resolve)
    except ImportError:
        pass
    if isinstance(value, Mapping) or hasattr(value, "items"):
        return {str(k): plain(v, resolve=resolve) for k, v in value.items()}
    return value


def recorded_layouts(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``({member: record}, [aligned entries that record no layout])`` from a resolved config."""
    recorded: dict[str, Any] = {}
    unrecorded: list[str] = []
    for key, node in aligned_nodes(cfg).items():
        rec = node.get(ACTION_LAYOUT_KEY)
        if not isinstance(rec, Mapping) or not rec:
            unrecorded.append(key)
            continue
        recorded.update(
            {str(m): dict(r) if isinstance(r, Mapping) else r for m, r in rec.items()}
        )
    return recorded, sorted(unrecorded)


def _node_kwargs(cfg: Mapping[str, Any], member: str) -> Mapping[str, Any]:
    for node in aligned_nodes(cfg).values():
        if node.get("member") == member and isinstance(
            node.get("dataset_kwargs"), Mapping
        ):
            return node["dataset_kwargs"]
    return {}


def _diff(have: Mapping[str, Any], want: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``[(key, why)]`` per differing field; the normaliser is compared field by field."""
    out = []
    for k in sorted(set(want) | set(have)):
        a, b = have.get(k, "<absent>"), want.get(k, "<absent>")
        if k == NORMALIZER_KEY and isinstance(a, Mapping) and isinstance(b, Mapping):
            for sub in sorted(set(a) | set(b)):
                x, y = a.get(sub, "<absent>"), b.get(sub, "<absent>")
                if x != y:
                    out.append(
                        (f"{k}.{sub}", f"{k}.{sub}: trained {x!r}, served {y!r}")
                    )
        elif a != b:
            out.append((k, f"{k}: trained {a!r}, served {b!r}"))
    return out


def trained_max_action_dim(cfg: Mapping[str, Any]) -> int | None:
    """``model.config.max_action_dim`` of a resolved training config, or None when it records none."""
    try:
        return int(cfg["model"]["config"]["max_action_dim"])
    except (KeyError, TypeError, ValueError):
        return None


def layout_problems(
    cfg: Mapping[str, Any],
    members: Iterable[str],
    normalizers: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[str]:
    """The reasons a checkpoint with resolved config ``cfg`` cannot be served for ``members``."""
    recorded, unrecorded = recorded_layouts(cfg)
    problems: list[str] = []
    width = trained_max_action_dim(cfg)
    if width is not None and width != SERVED_MAX_ACTION_DIM:
        problems.append(
            f"max_action_dim: trained {width}, served {SERVED_MAX_ACTION_DIM}"
        )
    for member in sorted(set(members)):
        have = recorded.get(member)
        if have is None:
            problems.append(
                f"{member}: no `{ACTION_LAYOUT_KEY}` record"
                + (
                    f" (aligned-layout entries without one: {unrecorded})"
                    if unrecorded
                    else " (not in its mixture)"
                )
            )
            continue
        want_norm = dict(
            (normalizers or {}).get(member)
            or served_normalizer(member, _node_kwargs(cfg, member))
        )
        diff = _diff(have, member_layout(member, want_norm))
        if any(k == f"{NORMALIZER_KEY}.sha256" for k, _ in diff):
            diff.append(
                ("hint", "serve with the stats file the checkpoint was trained with")
            )
        if diff:
            problems.append(f"{member}: " + "; ".join(why for _, why in diff))
    return problems


def check_served_checkpoint(
    checkpoint: str,
    *,
    domain_name: str | None,
    served_members: Iterable[str] | None = None,
    checkpoint_config: str | None = None,
    normalizers: Mapping[str, Mapping[str, Any]] | None = None,
    where: str = "serving",
) -> dict[str, Any] | None:
    """Refuse a checkpoint whose recorded action layout differs from what is served; else return the record."""
    members = sorted(set(served_members or ()))
    if not members and is_aligned_domain(domain_name):
        members = [str(domain_name)[: -len(ALIGNED_SUFFIX)]]
    served_aligned = bool(members)
    path = checkpoint_config_path(checkpoint, checkpoint_config)
    head = f"{where}: checkpoint {checkpoint!r}"
    if path is None:
        if not served_aligned:
            return None
        raise CheckpointLayoutError(
            f"{head} is served through the aligned-layout head for {members} but its training config.yaml was not "
            "found (looked beside the checkpoint; pass the run's config.yaml explicitly or copy it into the "
            "checkpoint directory)."
        )
    cfg = load_checkpoint_config(path)
    is_aligned_ckpt = bool(aligned_nodes(cfg))
    if not served_aligned:
        if is_aligned_ckpt:
            raise CheckpointLayoutError(
                f"{head} (config {path}) is an aligned-layout checkpoint served through the non-aligned head "
                f"{domain_name!r}: its actions would be built and decoded in another layout."
            )
        return None
    if not is_aligned_ckpt:
        raise CheckpointLayoutError(
            f"{head} (config {path}) has no aligned-layout dataset node, but it is served through the aligned-layout head "
            f"for {members}."
        )
    problems = layout_problems(cfg, members, normalizers)
    if problems:
        raise CheckpointLayoutError(
            f"{head} (config {path}) was not trained on the action layout served here: "
            + "; ".join(problems)
        )
    recorded, _ = recorded_layouts(cfg)
    return {
        "config": str(path),
        "members": {m: recorded[m] for m in members},
    }
