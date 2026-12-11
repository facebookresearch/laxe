# Copyright (c) Meta Platforms, Inc. and affiliates.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Map-style action SFT dataset: ``DROIDLeRobotDataset`` → ``ActionTransformPipeline``.

The base ``DROIDLeRobotDataset.__getitem__`` returns the raw sample
(``video``/``action``/``ai_caption``/``viewpoint``/``mode``/``domain_id``/
``idle_frames``). The model expects each sample to be passed through
``ActionTransformPipeline`` (spatial resize/pad, text tokenization, action
padding to ``max_action_dim``, and ``sequence_plan`` construction). This thin
wrapper composes the two so the experiment can hand a single map-style dataset
to ``RankPartitionedDataLoader`` (mirroring how the vision recipe uses
``get_sft_dataset``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from cosmos_framework.data.generator.action.transforms import ActionTransformPipeline
from torch.utils.data import Dataset, get_worker_info, IterableDataset


class ActionSFTDataset(Dataset):
    """Wraps a map-style action dataset and applies ``ActionTransformPipeline`` per sample."""

    def __init__(
        self,
        dataset: Dataset,
        transform: ActionTransformPipeline,
        resolution: str | int | None,
    ):
        super().__init__()
        self._dataset = dataset
        self._transform = transform
        self._resolution = resolution

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._transform(self._dataset[idx], self._resolution)

    def get_shuffle_blocks(self):
        """Delegate to the inner DROIDLeRobotDataset (per-episode/segment flat-index blocks)."""
        return self._dataset.get_shuffle_blocks()


class ActionIterableShuffleDataset(IterableDataset):
    """Streaming view of a map-style ``ActionSFTDataset``.

    Each ``(rank, worker)`` is assigned a DISJOINT subset of episodes (sharded over
    ``shard_world_size * num_workers``), shuffles its episode ORDER, and streams the
    windows WITHIN each episode sequentially -> within-rank batch diversity (the N
    workers of a rank stream N different episodes) AND cross-rank diversity, while
    keeping reads sequential (I/O locality + COW; no RandomSampler random-access OOM).
    Re-shuffles each epoch and streams indefinitely (the trainer stops at ``max_iter``).

    ``shard_world_size`` / ``shard_rank`` are set by ``RankPartitionedDataLoader``.
    """

    def __init__(self, dataset: "ActionSFTDataset", seed: int = 42, name: str = ""):
        super().__init__()
        self._dataset = dataset
        self._seed = int(seed)
        self._name = str(name)
        self.shard_world_size = 1
        self.shard_rank = 0

    def __len__(self) -> int:  # informational only; iteration is infinite
        return len(self._dataset)

    @property
    def _env_prefix(self) -> str:
        return f"COSMOS_DL_STATE_{self._name}_" if self._name else "COSMOS_DL_STATE_"

    def __iter__(self):
        import os

        import torch

        blocks = self._dataset.get_shuffle_blocks()
        if not blocks:
            raise RuntimeError(f"{self._name or type(self._dataset).__name__}: dataset has no shuffle blocks")
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        global_shard = int(self.shard_rank) * nw + wid
        total_shards = max(1, int(self.shard_world_size) * nw)
        # Fewer blocks than (rank, worker) shards (a small dataset): the strided split below would leave
        # some workers -- with 2+ ranks, whole ranks -- without a block, and such a worker loops forever
        # without yielding, so in-order loading hangs. Then every shard streams one block per epoch
        # (blocks repeat across shards). Unchanged when there are at least as many blocks as shards.
        if len(blocks) >= total_shards:
            first, stride = global_shard, total_shards
        else:
            first, stride = global_shard % len(blocks), len(blocks)
        pfx = self._env_prefix
        resume_epoch = int(os.environ.pop(f"{pfx}WORKER_{wid}_EPOCH", 0))
        resume_pos = int(os.environ.pop(f"{pfx}WORKER_{wid}_INDEX", -1))
        epoch = resume_epoch
        while True:
            g = torch.Generator()
            g.manual_seed(
                self._seed + epoch
            )  # same permutation across all (rank,worker) -> disjoint shard
            order = torch.randperm(len(blocks), generator=g).tolist()
            _leaf = self._dataset
            for _ in range(4):
                _leaf._dp_epoch_hint = epoch
                _nxt = getattr(_leaf, "_dataset", None)
                if _nxt is None or _nxt is _leaf:
                    break
                _leaf = _nxt
            skip_to = (resume_pos + 1) if epoch == resume_epoch else 0
            pos = 0
            assigned = order[first::stride]
            for b in assigned:
                start, length = blocks[b]
                if pos + length <= skip_to:
                    pos += length
                    continue
                for idx in range(start, start + length):
                    if pos >= skip_to:
                        sample = self._dataset[idx]
                        yield {
                            **sample,
                            "_dp_epoch": epoch,
                            "_dp_stream_pos": pos,
                            "_dp_worker_id": wid,
                        }
                    pos += 1
            epoch += 1


def robocasa_camera_modes_from_p_single(
    composite: str, singles: Sequence[str], p_single: float
) -> list[str]:
    """The ``camera_modes`` multiset that shows a single camera with probability ``p_single``."""
    from fractions import Fraction

    if not singles:
        raise ValueError("need at least one single-view mode")
    if not 0.0 <= p_single <= 1.0:
        raise ValueError(f"p_single must be in [0, 1], got {p_single}")
    frac = Fraction(p_single).limit_denominator(1000)
    if abs(float(frac) - p_single) > 1e-9:
        raise ValueError(f"p_single={p_single} is not exactly representable")
    per_single = frac / len(singles)
    rest = 1 - frac
    denom = _lcm(per_single.denominator, rest.denominator)
    n_single = int(per_single * denom)
    n_comp = int(rest * denom)
    if n_single < 1 and frac > 0:
        raise ValueError(
            f"p_single={p_single} over {len(singles)} singles needs a denominator above "
            f"{denom}; pick a value that divides evenly."
        )
    modes = [composite] * n_comp + [m for s in singles for m in [s] * n_single]
    if not modes:
        raise ValueError("resolved to an empty camera_modes list")
    return modes


def _lcm(a: int, b: int) -> int:
    import math

    return a * b // math.gcd(a, b)


def _egodex_attach_ghost_mask(
    dataset: object, ghost_mask_dir: str | None, split: str | None = None
) -> None:
    """Attach the per-frame ghost-hand mask to an EgoDex dataset (no-op without a directory)."""
    if not ghost_mask_dir:
        return
    from .egodex_ghost_mask import assert_mask_dir_usable, EgoDexGhostMask

    subsets = getattr(dataset, "_subsets", None)
    required_roots = [sub.name for sub in subsets] if subsets else None
    n_masks = assert_mask_dir_usable(
        ghost_mask_dir, split=split, required_roots=required_roots
    )
    dataset._ghost_mask = EgoDexGhostMask(ghost_mask_dir)
    dataset._emit_action_valid = True
    where = f" at split={split!r}" if split else ""
    print(
        f"[egodex] ghost mask on: {n_masks} root masks{where} from {ghost_mask_dir}",
        flush=True,
    )
