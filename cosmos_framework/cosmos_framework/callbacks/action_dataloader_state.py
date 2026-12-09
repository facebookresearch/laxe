# Copyright (c) Meta Platforms, Inc. and affiliates.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Checkpoint / resume for the ACTION dataloader path."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from cosmos_framework.utils import log
from cosmos_framework.utils.callback import Callback

_NON_STREAM_KEYS: frozenset[str] = frozenset(
    {
        "tokenizer_config",
        "latent_action",
        "action_layout",
        "cfg_dropout_rate",
        "format_prompt_as_json",
        "json_include_description",
        "append_viewpoint_info",
        "append_duration_fps_timestamps",
        "append_resolution_info",
        "append_idle_frames",
        "max_action_dim",
        "resolution",
    }
)


@dataclass
class _WorkerPos:
    epoch: int = 0
    index: int = 0


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a mapping, OmegaConf node, or attribute container."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    if hasattr(obj, "get"):
        try:
            return obj.get(key, default)
        except TypeError:
            pass
    return getattr(obj, key, default)


def _ordered_mapping_items(obj: Any) -> list[tuple[str, Any]] | None:
    """Return ordered ``(key, value)`` pairs from a Mapping or OmegaConf DictConfig."""
    if obj is None:
        return None
    try:
        from omegaconf import DictConfig, OmegaConf  # noqa: PLC0415

        if isinstance(obj, DictConfig):
            raw_container = OmegaConf.to_container(obj, resolve=False)
            out: list[tuple[str, Any]] = []
            for k in obj.keys():
                try:
                    val = obj[k]
                except Exception:  # noqa: BLE001 -- keep unresolved ${oc.env:...} templates
                    val = (
                        raw_container.get(k)
                        if isinstance(raw_container, Mapping)
                        else None
                    )
                out.append((str(k), val))
            return out
    except ImportError:
        pass
    if isinstance(obj, Mapping):
        return [(str(k), v) for k, v in obj.items()]
    return None


def _expand_root_signature(raw_root: str) -> Any:
    """Include expanded repo names for an existing ``.../*`` multi-repo root glob."""
    if not raw_root.endswith("/*"):
        return raw_root
    parent = Path(raw_root[:-2])
    if not parent.is_dir():
        return raw_root
    try:
        repos = sorted(
            d.name
            for d in parent.iterdir()
            if d.is_dir() and (d / "meta" / "info.json").is_file()
        )
    except OSError:
        return raw_root
    return ["glob", raw_root, repos]


def _canonicalize_stream(obj: Any, *, preserve_order: bool = False) -> Any:
    """Deterministic JSON-serializable summary of a dataset's ordered stream definition."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if callable(obj) and hasattr(obj, "__module__") and hasattr(obj, "__qualname__"):
        return f"callable:{obj.__module__}.{obj.__qualname__}"
    items = _ordered_mapping_items(obj)
    if items is not None:
        filtered: list[tuple[str, Any]] = []
        for k, v in items:
            if k in _NON_STREAM_KEYS:
                continue
            if k == "root" and isinstance(v, str):
                canon_v: Any = _expand_root_signature(v)
            else:
                canon_v = _canonicalize_stream(
                    v, preserve_order=(preserve_order or k == "children")
                )
            filtered.append((k, canon_v))
        if preserve_order:
            return ["ordered_map", [[k, v] for k, v in filtered]]
        return ["map", [[k, v] for k, v in sorted(filtered, key=lambda kv: kv[0])]]
    try:
        from omegaconf import ListConfig  # noqa: PLC0415

        is_list_cfg = isinstance(obj, ListConfig)
    except ImportError:
        is_list_cfg = False
    if is_list_cfg or isinstance(obj, (list, tuple)):
        return [
            "seq",
            [_canonicalize_stream(v, preserve_order=preserve_order) for v in obj],
        ]
    if isinstance(obj, (set, frozenset)):
        vals = [_canonicalize_stream(v, preserve_order=preserve_order) for v in obj]
        return ["set", sorted(vals, key=lambda x: json.dumps(x, sort_keys=True))]
    if hasattr(obj, "_names") and hasattr(obj, "_children"):
        return [
            "bucket",
            [
                [str(n), _canonicalize_stream(c, preserve_order=True)]
                for n, c in zip(obj._names, obj._children)
            ],
        ]
    if hasattr(obj, "_dataset"):
        return [
            f"wrap:{type(obj).__module__}.{type(obj).__qualname__}",
            getattr(obj, "_seed", None),
            getattr(obj, "_name", None),
            _canonicalize_stream(obj._dataset, preserve_order=preserve_order),
        ]
    return f"object:{type(obj).__module__}.{type(obj).__qualname__}"


def _dataset_stream_fingerprint(
    dataset_name: str | None, ds_cfg: Any
) -> str | None:
    """Ordered SHA-256 fingerprint of a rank's assigned dataset and any bucket children."""
    if ds_cfg is None:
        return None
    payload = {
        "dataset_name": dataset_name,
        "stream": _canonicalize_stream(ds_cfg),
    }
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


def _partition_allocations(ratios: list[int], world_size: int) -> list[int]:
    """Mirror ``RankPartitionedDataLoader``'s rank allocation over positive-ratio datasets."""
    total_ratio = sum(ratios)
    ideal = [r / total_ratio * world_size for r in ratios]
    allocations = [max(1, int(q)) for q in ideal]
    remaining = world_size - sum(allocations)
    if remaining > 0:
        remainders = sorted(
            range(len(ratios)),
            key=lambda i: ideal[i] - allocations[i],
            reverse=True,
        )
        for j in range(remaining):
            allocations[remainders[j]] += 1
    elif remaining < 0:
        deficit = -remaining
        while deficit > 0:
            best = max(
                (i for i in range(len(allocations)) if allocations[i] > 1),
                key=lambda i: (allocations[i] - ideal[i], allocations[i]),
            )
            allocations[best] -= 1
            deficit -= 1
    return allocations


def resolve_rank_loader_geometry(
    config: Any,
    *,
    rank: int | None = None,
    world_size: int | None = None,
) -> dict[str, Any]:
    """Resolve global, dataset-local, and stream geometry for this rank from ``config``."""
    import torch.distributed as dist

    ws = (
        int(world_size)
        if world_size is not None
        else (dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1)
    )
    r = (
        int(rank)
        if rank is not None
        else (dist.get_rank() if dist.is_available() and dist.is_initialized() else 0)
    )
    dl_train = _get_field(config, "dataloader_train")
    if dl_train is None:
        env_ds = os.environ.get("COSMOS_RANK_DATASET", "").strip() or None
        return {
            "world_size": ws,
            "num_workers": None,
            "dataset_name": env_ds,
            "local_rank": _env_int("COSMOS_RANK_DATASET_LOCAL_RANK"),
            "local_world_size": _env_int("COSMOS_RANK_DATASET_LOCAL_WORLD_SIZE"),
            "stream_fingerprint": None,
        }

    inner = _get_field(dl_train, "dataloader")
    node = inner if inner is not None else dl_train
    raw_nw = _get_field(node, "num_workers")
    default_nw = int(raw_nw) if raw_nw is not None else 0

    datasets = _get_field(node, "datasets")
    if datasets is not None and hasattr(datasets, "items"):
        names: list[str] = []
        ratios: list[int] = []
        per_ds_kwargs: list[Any] = []
        ds_cfgs: list[Any] = []
        for ds_name, cfg in datasets.items():
            ratio = _get_field(cfg, "ratio", 0)
            if ratio is None or ratio <= 0:
                continue
            names.append(str(ds_name))
            ratios.append(int(ratio))
            per_ds_kwargs.append(_get_field(cfg, "dataloader_kwargs") or {})
            ds_cfgs.append(_get_field(cfg, "dataset"))
        if names and ws >= len(names) and 0 <= r < ws:
            allocations = _partition_allocations(ratios, ws)
            cumulative = 0
            for idx, alloc in enumerate(allocations):
                if r < cumulative + alloc:
                    ds_nw = _get_field(per_ds_kwargs[idx], "num_workers")
                    nw = int(ds_nw) if ds_nw is not None else default_nw
                    return {
                        "world_size": ws,
                        "num_workers": nw,
                        "dataset_name": names[idx],
                        "local_rank": r - cumulative,
                        "local_world_size": int(alloc),
                        "stream_fingerprint": _dataset_stream_fingerprint(
                            names[idx], ds_cfgs[idx]
                        ),
                    }
                cumulative += alloc

    ds_name = (
        os.environ.get("COSMOS_RANK_DATASET", "").strip()
        or str(_get_field(dl_train, "dataset_name", "") or "")
        or None
    )
    env_lr = _env_int("COSMOS_RANK_DATASET_LOCAL_RANK")
    env_lws = _env_int("COSMOS_RANK_DATASET_LOCAL_WORLD_SIZE")
    return {
        "world_size": ws,
        "num_workers": default_nw,
        "dataset_name": ds_name,
        "local_rank": env_lr if env_lr is not None else r,
        "local_world_size": env_lws if env_lws is not None else ws,
        "stream_fingerprint": _dataset_stream_fingerprint(
            ds_name, _get_field(node, "dataset")
        ),
    }


def _parse_state_dict(
    raw: Any,
) -> tuple[dict[str, Any] | None, dict[int, dict[str, int]]]:
    """Accept both structured ``{meta, workers}`` and legacy flat ``{worker_id: {epoch, index}}``."""
    if not isinstance(raw, dict) or not raw:
        return None, {}
    if "workers" in raw and isinstance(raw["workers"], dict):
        meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else None
        raw_workers = raw["workers"]
    else:
        meta = None
        raw_workers = raw
    workers: dict[int, dict[str, int]] = {}
    for worker_id, per_worker in raw_workers.items():
        if not isinstance(per_worker, dict):
            continue
        try:
            wid = int(worker_id)
            workers[wid] = {
                "epoch": int(per_worker["epoch"]),
                "index": int(per_worker["index"]),
            }
        except (TypeError, ValueError, KeyError):
            continue
    return meta, workers


def _clear_resume_env(prefix: str) -> None:
    """Remove any ``COSMOS_DL_STATE_*`` keys for ``prefix`` so stale state cannot leak."""
    for key in [k for k in os.environ if k.startswith(prefix)]:
        os.environ.pop(key, None)


def _validate_geometry(
    meta: dict[str, Any] | None,
    workers: dict[int, dict[str, int]],
    *,
    expected_world_size: int | None,
    expected_num_workers: int | None,
    expected_dataset_name: str | None,
    expected_local_rank: int | None = None,
    expected_local_world_size: int | None = None,
    expected_stream_fingerprint: str | None = None,
    where: str,
) -> None:
    """Refuse to restore worker offsets when global, dataset-local, or stream geometry changed."""
    diffs: list[str] = []
    if meta is not None:
        saved_ws = meta.get("world_size")
        saved_nw = meta.get("num_workers")
        saved_ds = meta.get("dataset_name")
        saved_lr = meta.get("local_rank")
        saved_lws = meta.get("local_world_size")
        saved_sfp = meta.get("stream_fingerprint")
        if (
            expected_world_size is not None
            and saved_ws is not None
            and int(saved_ws) != int(expected_world_size)
        ):
            diffs.append(
                f"world_size saved={int(saved_ws)} vs current={int(expected_world_size)}"
            )
        if (
            expected_num_workers is not None
            and saved_nw is not None
            and int(saved_nw) != int(expected_num_workers)
        ):
            diffs.append(
                f"num_workers saved={int(saved_nw)} vs current={int(expected_num_workers)}"
            )
        if (
            expected_dataset_name is not None
            and saved_ds is not None
            and str(saved_ds) != str(expected_dataset_name)
        ):
            diffs.append(
                f"dataset_name saved={saved_ds!r} vs current={expected_dataset_name!r}"
            )
        if (
            expected_local_rank is not None
            and saved_lr is not None
            and int(saved_lr) != int(expected_local_rank)
        ):
            diffs.append(
                f"local_rank saved={int(saved_lr)} vs current={int(expected_local_rank)}"
            )
        if (
            expected_local_world_size is not None
            and saved_lws is not None
            and int(saved_lws) != int(expected_local_world_size)
        ):
            diffs.append(
                f"local_world_size saved={int(saved_lws)} vs current={int(expected_local_world_size)}"
            )
        if (
            expected_stream_fingerprint is not None
            and saved_sfp is not None
            and str(saved_sfp) != str(expected_stream_fingerprint)
        ):
            diffs.append(
                f"stream_fingerprint saved={saved_sfp!r} vs current={expected_stream_fingerprint!r}"
            )
    elif expected_num_workers is not None and workers:
        max_allowed = max(1, int(expected_num_workers))
        out_of_range = sorted(w for w in workers if w < 0 or w >= max_allowed)
        if out_of_range or (int(expected_num_workers) > 0 and len(workers) > int(expected_num_workers)):
            diffs.append(
                f"saved worker ids {sorted(workers)} do not fit current num_workers={int(expected_num_workers)}"
            )

    if diffs:
        msg = (
            f"DATALOADER RESUME MISMATCH ({where}): " + "; ".join(diffs) + ". "
            "Rank-to-dataset assignment, dataset-local sharding, and bucket stream order depend on "
            "the mixture ratios, world_size, num_workers, and bucket children, so restoring these "
            "offsets would skip the wrong data stream. Resume with matching geometry and mixture, "
            "or pass checkpoint.keys_not_to_resume=['dataloader'] (or remove the dataloader/ "
            "directory from the checkpoint) to start the data stream at 0."
        )
        log.error(msg, rank0_only=False)
        raise ValueError(msg)


def _as_int_list(value: Any) -> list[int]:
    """Normalise a batch field that may arrive in either of two shapes."""
    if isinstance(value, torch.Tensor):
        return [int(x) for x in value.flatten().tolist()]
    if isinstance(value, (list, tuple)):
        out: list[int] = []
        for v in value:
            if isinstance(v, torch.Tensor):
                out.extend(int(x) for x in v.flatten().tolist())
            else:
                out.append(int(v))
        return out
    return [int(value)]


class ActionDataLoaderStateCallback(Callback):
    """Per-worker ``(epoch, index)`` for ``ActionIterableShuffleDataset``."""

    checkpoint_component: str = "dataloader"

    def __init__(self, name: str = "", log_every_n: int = 0) -> None:
        super().__init__()
        self.name = str(name)
        self.log_every_n = int(log_every_n)
        self.config: Any = None
        self.state: dict[int, _WorkerPos] = {}
        self._dataset_name: str | None = None

    @property
    def _env_prefix(self) -> str:
        return f"COSMOS_DL_STATE_{self.name}_" if self.name else "COSMOS_DL_STATE_"

    def _current_geometry(self) -> dict[str, Any]:
        geom = resolve_rank_loader_geometry(self.config)
        if geom["dataset_name"] is None:
            env_ds = os.environ.get("COSMOS_RANK_DATASET", "").strip()
            geom["dataset_name"] = env_ds or self._dataset_name
        if geom["local_rank"] is None:
            geom["local_rank"] = _env_int("COSMOS_RANK_DATASET_LOCAL_RANK")
        if geom["local_world_size"] is None:
            geom["local_world_size"] = _env_int("COSMOS_RANK_DATASET_LOCAL_WORLD_SIZE")
        return geom

    def _update_state_from_batch(self, data_batch: dict) -> None:
        if not isinstance(data_batch, dict) or "sample_worker_id" not in data_batch:
            return
        ds_val = data_batch.get("dataset_name")
        if isinstance(ds_val, (list, tuple)) and ds_val:
            self._dataset_name = str(ds_val[0])
        elif isinstance(ds_val, str) and ds_val:
            self._dataset_name = ds_val
        worker_ids = _as_int_list(data_batch["sample_worker_id"])
        epochs = _as_int_list(data_batch["sample_epoch"])
        indices = _as_int_list(data_batch["sample_index"])
        if not (len(worker_ids) == len(epochs) == len(indices)):
            log.warning(
                "ActionDataLoaderStateCallback: ragged position fields "
                f"({len(worker_ids)}/{len(epochs)}/{len(indices)}); skipping this batch"
            )
            return
        for worker_id, epoch, index in zip(worker_ids, epochs, indices):
            cur = self.state.get(worker_id)
            if cur is None or (epoch, index) > (cur.epoch, cur.index):
                self.state[worker_id] = _WorkerPos(epoch=epoch, index=index)

    def on_training_step_batch_end(
        self,
        model: Any,
        data_batch: dict,
        output_batch: dict,
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        self._update_state_from_batch(data_batch)

    def on_training_step_end(
        self,
        model: Any,
        data_batch: dict,
        output_batch: dict,
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if self.log_every_n > 0 and iteration % self.log_every_n == 0 and self.state:
            covered = sum(s.index + 1 for s in self.state.values())
            log.info(
                f"dataloader position: {len(self.state)} workers, "
                f"epoch {min(s.epoch for s in self.state.values())}"
                f"..{max(s.epoch for s in self.state.values())}, "
                f"{covered} samples consumed on this rank"
            )

    def has_checkpoint_state(self) -> bool:
        return True

    def state_dict(self) -> dict[str, Any]:
        workers = {
            wid: {"epoch": s.epoch, "index": s.index} for wid, s in self.state.items()
        }
        if not workers:
            log.warning(
                "ActionDataLoaderStateCallback: no dataloader position recorded -- the loader "
                "is not stamping sample_worker_id/sample_epoch/sample_index, so this "
                "checkpoint will NOT resume the data stream."
            )
        geom = self._current_geometry()
        return {
            "meta": {
                "world_size": geom["world_size"],
                "num_workers": geom["num_workers"],
                "dataset_name": geom["dataset_name"],
                "local_rank": geom["local_rank"],
                "local_world_size": geom["local_world_size"],
                "stream_fingerprint": geom["stream_fingerprint"],
            },
            "workers": workers,
        }

    def load_state_dict(self, state_dict: dict[Any, Any]) -> None:
        meta, workers = _parse_state_dict(state_dict)
        if not workers:
            log.info(
                "No action dataloader state in checkpoint; starting the stream at 0"
            )
            return
        geom = self._current_geometry()
        _validate_geometry(
            meta,
            workers,
            expected_world_size=geom["world_size"],
            expected_num_workers=geom["num_workers"],
            expected_dataset_name=geom["dataset_name"],
            expected_local_rank=geom["local_rank"],
            expected_local_world_size=geom["local_world_size"],
            expected_stream_fingerprint=geom["stream_fingerprint"],
            where="ActionDataLoaderStateCallback.load_state_dict",
        )
        pfx = self._env_prefix
        _clear_resume_env(pfx)
        self.state = {}
        if meta is not None and meta.get("dataset_name"):
            self._dataset_name = str(meta["dataset_name"])
        for wid, per_worker in workers.items():
            epoch = int(per_worker["epoch"])
            index = int(per_worker["index"])
            self.state[wid] = _WorkerPos(epoch=epoch, index=index)
            os.environ[f"{pfx}WORKER_{wid}_EPOCH"] = str(epoch)
            os.environ[f"{pfx}WORKER_{wid}_INDEX"] = str(index)
        log.info(
            f"Resuming action dataloader: {len(self.state)} workers, "
            f"positions {sorted((w, s.epoch, s.index) for w, s in self.state.items())[:4]}..."
        )


def prime_resume_env_from_checkpoint(
    load_dirname: str,
    name: str = "",
    backend_key: str | None = None,
    *,
    checkpoint_path: str | None = None,
    expected_world_size: int | None = None,
    expected_num_workers: int | None = None,
    expected_dataset_name: str | None = None,
    expected_local_rank: int | None = None,
    expected_local_world_size: int | None = None,
    expected_stream_fingerprint: str | None = None,
) -> int:
    """Set ``COSMOS_DL_STATE_*`` BEFORE the dataloader is built, so the fast skip can run."""
    from cosmos_framework.utils.easy_io import easy_io

    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    ws = (
        int(expected_world_size)
        if expected_world_size is not None
        else (dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1)
    )
    pfx = f"COSMOS_DL_STATE_{name}_" if name else "COSMOS_DL_STATE_"

    try:
        if checkpoint_path:
            ckpt_dir = checkpoint_path
            label = checkpoint_path
        else:
            latest = os.path.join(load_dirname, "latest_checkpoint.txt")
            if not easy_io.exists(latest, backend_key=backend_key):
                return 0
            it = str(easy_io.load(latest, backend_key=backend_key)).strip()
            ckpt_dir = os.path.join(load_dirname, it)
            label = it

        dl_dir = os.path.join(ckpt_dir, "dataloader")
        pkl = os.path.join(dl_dir, f"rank_{rank}.pkl")
        if not easy_io.exists(pkl, backend_key=backend_key):
            if easy_io.exists(os.path.join(dl_dir, "rank_0.pkl"), backend_key=backend_key):
                msg = (
                    f"DATALOADER RESUME SHAPE MISMATCH ({dl_dir}): this run has world_size={ws} "
                    f"(rank {rank} has no rank_{rank}.pkl), but the checkpoint at {label} was "
                    "saved with FEWER ranks. Rank-to-dataset assignment is a function of the "
                    "mixture ratios and world_size, so restoring these offsets would resume the "
                    "wrong stream. Resume at the original world_size and mixture ratios, or pass "
                    "checkpoint.keys_not_to_resume=['dataloader'] to start the stream at 0."
                )
                log.error(msg, rank0_only=False)
                raise ValueError(msg)
            return 0

        has_last = easy_io.exists(
            os.path.join(dl_dir, f"rank_{ws - 1}.pkl"), backend_key=backend_key
        )
        has_extra = easy_io.exists(
            os.path.join(dl_dir, f"rank_{ws}.pkl"), backend_key=backend_key
        )
        if not has_last or has_extra:
            msg = (
                f"DATALOADER RESUME SHAPE MISMATCH ({dl_dir}): this run has world_size={ws}, "
                f"but the checkpoint at {label} was saved by a run with "
                f"{'MORE' if has_extra else 'FEWER'} ranks. Rank-to-dataset assignment is a "
                "function of the mixture ratios and world_size, so this rank would fast-forward "
                "a different dataset's stream position. Resume at the original world_size and "
                "mixture ratios, or pass checkpoint.keys_not_to_resume=['dataloader'] (or remove "
                "the dataloader/ directory from the checkpoint) to start the stream at 0."
            )
            log.error(msg, rank0_only=False)
            raise ValueError(msg)

        state = easy_io.load(pkl, file_format="pkl", backend_key=backend_key)
    except ValueError:
        _clear_resume_env(pfx)
        raise
    except Exception as exc:  # noqa: BLE001 -- transient I/O error must not block startup
        log.warning(
            f"Could not prime the data-stream resume ({type(exc).__name__}: {exc}); falling back "
            "to the parent-side per-sample fast-forward, which is correct but O(iterations)."
        )
        return 0

    meta, workers = _parse_state_dict(state)
    if not workers:
        return 0
    try:
        _validate_geometry(
            meta,
            workers,
            expected_world_size=ws,
            expected_num_workers=expected_num_workers,
            expected_dataset_name=expected_dataset_name,
            expected_local_rank=expected_local_rank,
            expected_local_world_size=expected_local_world_size,
            expected_stream_fingerprint=expected_stream_fingerprint,
            where=pkl,
        )
    except ValueError:
        _clear_resume_env(pfx)
        raise

    _clear_resume_env(pfx)
    n = 0
    for wid, per_worker in workers.items():
        os.environ[f"{pfx}WORKER_{wid}_EPOCH"] = str(int(per_worker["epoch"]))
        os.environ[f"{pfx}WORKER_{wid}_INDEX"] = str(int(per_worker["index"]))
        n += 1
    if n:
        log.info(
            f"Primed the data-stream resume for {n} workers from {label} BEFORE the dataloader is "
            "built, so the worker-side whole-block skip can run instead of the parent-side "
            "per-sample drop."
        )
    return n
