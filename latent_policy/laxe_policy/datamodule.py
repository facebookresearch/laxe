# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The training data module over DROID extracted latents, registered in XR-1's `DATASETS` registry."""

from __future__ import annotations

import functools
import os
from typing import Any

import numpy as np
import torch
from hydra.utils import instantiate
from laxe_policy import (
    codec_recipe as CR,
    droid_observations as DO,
    latent_index as LI,
    policy_constants as PC,
)
from laxe_policy.collate import assert_geometry_sane
from laxe_policy.heldout_split import HeldoutConfig, HeldoutSplit, latents_dataset_name
from laxe_policy.latent_dataset import LatentDataset
from laxe_policy.latent_tokens import (
    assert_latent_k,
    ENV_VAR as LATENT_K_ENV_VAR,
    NUM_LATENT_TOKENS,
)
from laxe_policy.tokenize_batch import build_processor, pack, tokenize_sample
from laxe_policy.window_index import unwrap_leaf
from torch.utils.data import DataLoader, DistributedSampler


def build_leaf(
    experiment: str, overrides: list[str] | None, dataset_key: str
) -> tuple[Any, int]:
    """The DROID leaf dataset, built from the codec recipe, and the recipe's chunk length."""
    _cfg, ds_cfg, _latent_cfg = CR.compose(
        experiment, list(overrides or []), dataset_key=str(dataset_key)
    )
    chunk = int(ds_cfg.get("chunk_length", 0))
    return unwrap_leaf(instantiate(ds_cfg)), chunk


def _worker_clear_decoder_cache(worker_id: int) -> None:
    """`worker_init_fn`: drop any video decoder handles this worker inherited across the fork."""
    try:
        import lerobot.datasets.video_utils as vu  # noqa: PLC0415

        n = vu._default_decoder_cache.size()
        if n:
            vu._default_decoder_cache.clear()
            print(
                f"[data] worker {worker_id} inherited {n} decoder handle(s) across the fork and "
                "dropped them; decoders sharing file descriptors fail with 'Could not push "
                "packet to decoder'.",
                flush=True,
            )
    except Exception:  # noqa: BLE001, S110
        pass


class LatentTorchDataset(torch.utils.data.Dataset):
    """`LatentDataset` as a torch dataset that tokenizes in the worker."""

    def __init__(self, inner: Any, proc: Any, n_latent: int) -> None:
        self.inner, self.proc, self.n_latent = inner, proc, n_latent

    def __len__(self) -> int:
        return len(self.inner)

    @property
    def latents_rows(self) -> Any:
        """Dataset index -> extracted-latent row."""
        return self.inner.latents_rows

    def __getitem__(self, i: int) -> Any:
        try:
            sample = self.inner[i]
        except OSError as exc:
            print(
                f"[data] dropped window {i} on {type(exc).__name__}: {exc} (counted in "
                "collate/decode_failed)",
                flush=True,
            )
            return None
        state = np.ascontiguousarray(sample.state[:, : PC.MODEL_STATE_DIM])
        return tokenize_sample(
            self.proc,
            sample,
            state,
            n_state=self.n_latent,
            n_latent=self.n_latent,
            views=tuple(sample.views),
        )


def _stack_prev_z(kept: list[Any]) -> dict[str, Any]:
    """`prev_z` `[B, K, D]` (zeros where a window has no predecessor) and `prev_z_valid` `[B]`."""
    return {
        "prev_z": torch.stack(
            [
                (
                    torch.as_tensor(t.prev_z, dtype=torch.float32)
                    if t.prev_z is not None
                    else torch.zeros(
                        (NUM_LATENT_TOKENS, int(torch.as_tensor(t.z).shape[-1])),
                        dtype=torch.float32,
                    )
                )
                for t in kept
            ]
        ),
        "prev_z_valid": torch.tensor(
            [t.prev_z is not None for t in kept], dtype=torch.bool
        ),
    }


def collate_latents(
    batch: list[Any], max_length: int, keep_floor: float
) -> dict[str, Any]:
    """Pack the tokenized samples into one sequence and carry the targets alongside it."""
    kept, geo, stats = pack(batch, max_length=max_length, keep_floor=keep_floor)
    n_latent = len(geo.latent_rows[0]) if geo.latent_rows else 0
    assert_geometry_sane(geo, n_latent=n_latent)
    ids = torch.tensor(
        [i for t in kept for i in t.input_ids], dtype=torch.long
    ).unsqueeze(0)
    z = torch.from_numpy(
        np.concatenate([np.asarray(t.z, dtype=np.float32) for t in kept], axis=0)
    )
    max_seq = int(max(b - a for a, b in zip(geo.offsets, geo.offsets[1:])))
    return {
        "input_ids": ids,
        "cu_seq_lens_q": torch.tensor(geo.offsets, dtype=torch.int32),
        "cu_seq_lens_k": torch.tensor(geo.offsets, dtype=torch.int32),
        "max_length_q": max_seq,
        "max_length_k": max_seq,
        "latent_rows": geo.latent_rows,
        "latent_target": z,
        "lengths": [len(r) for r in geo.latent_rows],
        "pixel_values_videos": torch.cat(
            [t.pixel_values for t in kept if t.pixel_values is not None]
        ),
        "video_grid_thw": torch.cat(
            [t.image_grid_thw for t in kept if t.image_grid_thw is not None]
        ),
        "state": torch.stack(
            [torch.as_tensor(t.state, dtype=torch.float32) for t in kept]
        ),
        **_stack_prev_z(kept),
        "keys": [(t.episode, t.start) for t in kept],
        "collate_stats": dict(stats),
    }


class ResumableDistributedSampler(DistributedSampler):
    """Standard `DistributedSampler` with a resume skip offset and geometry check."""

    def __init__(self, dataset: Any, **kw: Any) -> None:
        kw.setdefault("shuffle", True)
        super().__init__(dataset, **kw)
        self._consumed = 0

    def geometry(self) -> dict[str, int]:
        """Everything the emitted order depends on, for the resume check to compare."""
        return {
            "world_size": int(self.num_replicas),
            "seed": int(self.seed),
            "dataset_len": len(self.dataset),
        }

    def __iter__(self) -> Any:
        skip = self._consumed
        self._consumed = 0
        indices = list(super().__iter__())
        return iter(indices[skip:])

    def __len__(self) -> int:
        return max(0, super().__len__() - self._consumed)


class _CountingIter:
    """Delegates to the DataLoader iterator and counts the batches it yields."""

    def __init__(self, inner: Any, owner: Any) -> None:
        self._inner, self._owner = inner, owner

    def __iter__(self) -> Any:
        return self

    def __next__(self) -> Any:
        batch = next(self._inner)
        self._owner._consumed_batches += 1
        return batch

    def __len__(self) -> int:
        return len(self._inner)


class ResumableDataLoader(DataLoader):
    """A `DataLoader` that reports its position, so a resumed run continues the same sample order."""

    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self._start_offset = 0
        self._consumed_batches = 0

    def __iter__(self) -> Any:
        self._consumed_batches = 0
        self._start_offset = int(getattr(self.sampler, "_consumed", 0))
        return _CountingIter(super().__iter__(), self)

    def state_dict(self) -> dict:
        bs = int(self.batch_size or 1)
        out = {
            "consumed_samples": int(self._start_offset + self._consumed_batches * bs),
            "epoch": int(getattr(self.sampler, "epoch", 0)),
        }
        geom = getattr(self.sampler, "geometry", None)
        if callable(geom):
            out["geometry"] = geom()
        return out

    def load_state_dict(self, state_dict: dict) -> None:
        if not isinstance(state_dict, dict):
            return
        self._assert_same_geometry(state_dict.get("geometry"))
        n = int(state_dict.get("consumed_samples", 0))
        self._start_offset = n
        self._consumed_batches = 0
        if hasattr(self.sampler, "_consumed"):
            self.sampler._consumed = n
        ep = state_dict.get("epoch")
        if ep is not None and hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(int(ep))
        print(
            f"[data] dataloader resume: skipping {n} already-consumed samples "
            f"at epoch {ep}",
            flush=True,
        )

    def _assert_same_geometry(self, saved: Any) -> None:
        """Refuse a resume whose sample order would differ from the one being skipped into."""
        geom = getattr(self.sampler, "geometry", None)
        if not callable(geom) or not isinstance(saved, dict):
            return
        now = geom()
        diff = {k: (v, now.get(k)) for k, v in saved.items() if now.get(k) != v}
        if not diff:
            return
        msg = ", ".join(f"{k}: saved {a} -> now {b}" for k, (a, b) in diff.items())
        raise RuntimeError(
            f"cannot resume: the sample order depends on the world geometry and the data, and "
            f"they changed ({msg}). Skipping into a different permutation would train some "
            "windows twice and never reach others. Resume with the same world size, sampler seed "
            "and dataset."
        )


try:
    from lightning import LightningDataModule
    from mmengine import DATASETS

    @DATASETS.register_module()
    class LatentDataModule(LightningDataModule):
        """Built by name (`data.type`) by XR-1's `tools/train.py`."""

        def __init__(self, params: dict) -> None:
            super().__init__()
            self.p = params
            self.train_set = None

        def setup(self, stage: str | None = None) -> None:
            if stage not in (None, "fit") or self.train_set is not None:
                return
            n_latent = int(self.p.get("n_latent", NUM_LATENT_TOKENS))
            if n_latent != NUM_LATENT_TOKENS:
                raise ValueError(
                    f"K disagrees between the data config and the environment: "
                    f"data.params.n_latent={n_latent} but {LATENT_K_ENV_VAR}="
                    f"{os.environ.get(LATENT_K_ENV_VAR) or '<unset>'} resolves to "
                    f"{NUM_LATENT_TOKENS}. Set both, or neither for the default."
                )
            heldout = HeldoutConfig.from_params(self.p.get("heldout", None))
            split = HeldoutSplit(heldout) if heldout is not None else None
            inner = self._build_dataset(split)
            if split is not None:
                keys_at = split.write()
                print(
                    f"[heldout] {len(split.keys):,} held-out windows, mode={heldout.mode}"
                    + (
                        f", keys written to {keys_at}"
                        if keys_at
                        else " (write_keys_to unset)"
                    ),
                    flush=True,
                )
            proc = build_processor(self.p["processor_dir"], n_latent=n_latent)
            self.train_set = LatentTorchDataset(inner, proc, n_latent)
            print(
                f"[setup] data module ready: {len(self.train_set):,} windows",
                flush=True,
            )

        def _build_dataset(self, split: HeldoutSplit | None) -> LatentDataset:
            """The leaf dataset and its extracted latents, checked against each other."""
            latents_dir = self.p["latents_dir"]
            experiment = str(self.p.get("experiment", ""))
            man = LI.load_manifest(latents_dir)
            if man.dataset not in DO.SUPPORTED_DATASETS:
                raise ValueError(
                    f"{latents_dir}: the manifest records dataset {man.dataset!r}; the "
                    f"policy reads {list(DO.SUPPORTED_DATASETS)} latents only."
                )
            if not man.key_convention:
                raise ValueError(
                    f"{latents_dir}: the manifest records no `key_convention`, so its keys "
                    "cannot be matched to the dataset's windows. Extract latents with "
                    "`laxe_policy.extract_latents`, which records it."
                )
            if not man.dataset_key:
                raise ValueError(
                    f"{latents_dir}: the manifest records no `dataset_key`, so the recipe's "
                    "dataset node cannot be chosen. Extract latents with "
                    "`laxe_policy.extract_latents`, which records it."
                )

            leaf, chunk = build_leaf(
                experiment,
                list(self.p.get("experiment_overrides", []) or []),
                dataset_key=man.dataset_key,
            )
            assert_latent_k(man.k, str(latents_dir))
            if experiment and experiment != man.experiment:
                print(
                    f"[data] warning: the dataset is read through recipe {experiment!r} but the "
                    f"latents were extracted under {man.experiment!r}. The chunk length is "
                    "checked below; the camera description and resolution are not. Set "
                    f"data.params.experiment={man.experiment} unless this is intended.",
                    flush=True,
                )

            latents = LI.load_latents(latents_dir)
            print(
                f"[data] extracted latents {latents_dir}: {len(latents):,} windows",
                flush=True,
            )
            LI.assert_contiguous(latents, man.stride)
            LI.assert_manifest_agrees(latents, man)
            if self.p.get("num_shards"):
                LI.assert_expected_shards(man, int(self.p["num_shards"]))
            if chunk != man.chunk_length:
                raise ValueError(
                    f"the recipe tiles at chunk_length {chunk} but the latents were extracted at "
                    f"{man.chunk_length}; every window would key to a different span."
                )
            print(f"[data] extracted latents: {LI.latent_scale(latents)}", flush=True)

            inner = LatentDataset(
                leaf,
                latents,
                dataset_name=str(man.dataset),
                key_convention=str(man.key_convention),
                chunk=man.chunk_length,
                stride=man.stride,
                max_missing=float(self.p.get("max_missing", 0.0)),
                obs_history=int(self.p.get("obs_history", 4)),
                obs_interval=int(self.p.get("obs_interval", 2)),
            )
            if split is not None:
                name = latents_dataset_name(man, str(latents_dir))
                receipt = split.apply(inner, name, name)
                print(f"[heldout] {receipt}", flush=True)
            print(f"[data] {inner.summary()}", flush=True)
            return inner

        def train_dataloader(self) -> ResumableDataLoader:
            max_length = int(self.p.get("max_length", 13000))
            keep_floor = float(self.p.get("keep_floor", 0.5))
            sampler = ResumableDistributedSampler(
                self.train_set,
                seed=int(self.p.get("sampler_seed", 0)),
            )
            print(
                f"[data] distributed shuffle: {len(sampler):,} samples/rank/epoch "
                f"(world_size={sampler.num_replicas}, seed={sampler.seed})",
                flush=True,
            )
            num_workers = int(self.p.get("num_workers", 4))
            return ResumableDataLoader(
                self.train_set,
                batch_size=int(self.p["batch_size"]),
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=True,
                persistent_workers=bool(num_workers),
                collate_fn=functools.partial(
                    collate_latents, max_length=max_length, keep_floor=keep_floor
                ),
                worker_init_fn=_worker_clear_decoder_cache,
            )

except ImportError:
    LatentDataModule = None  # type: ignore[assignment,misc]
