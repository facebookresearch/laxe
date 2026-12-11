# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Training windows over the DROID leaf and its extracted latents.

A sample is one window: the camera history ending at the window's first frame, the instruction,
the extracted latent of the window (the target) and the extracted latent of the previous
non-overlapping window of the same episode (the input; absent on the first window).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from laxe_policy import droid_observations as DO, window_index as WI, window_table as WT
from laxe_policy.latent_tokens import NUM_LATENT_TOKENS
from laxe_policy.policy_constants import MODEL_STATE_DIM


@dataclass
class LatentSample:
    """One training example."""

    episode: int
    start: int
    instruction: str
    views: dict[str, Any]
    state: np.ndarray
    z: np.ndarray
    prev_z: np.ndarray | None


def normalise_views(
    specs: tuple[DO.ViewSpec, ...], frames_by_view: dict[str, Any]
) -> dict[str, np.ndarray]:
    """LeRobot-keyed `[T,C,H,W]` float[0,1] -> short-keyed `[T,H,W,C]` uint8."""
    out: dict[str, np.ndarray] = {}
    for spec in specs:
        frames = frames_by_view.get(spec.feature)
        if frames is None:
            raise KeyError(
                f"the leaf produced no {spec.feature!r} for view {spec.short!r}. Present: "
                f"{sorted(frames_by_view)}. Either the dataset's decode keys have changed or the "
                "view map in `droid_observations.DROID_VIEWS` names a camera this leaf does not "
                "have."
            )
        arr = (
            frames.detach().cpu().numpy()
            if hasattr(frames, "detach")
            else np.asarray(frames)
        )
        if arr.ndim != 4 or arr.shape[1] != 3:
            raise ValueError(
                f"{spec.feature}: expected [T,C,H,W] with C=3, got {arr.shape}."
            )
        lo, hi = float(arr.min()), float(arr.max())
        if lo < -1e-3 or hi > 1.0 + 1e-3:
            raise ValueError(
                f"{spec.feature}: frames are outside [0,1] (min {lo:.4g}, max {hi:.4g}), so they "
                "are not the float frames the leaf's resize produces."
            )
        out[spec.short] = (
            np.clip(arr.transpose(0, 2, 3, 1) * 255.0, 0, 255).round().astype(np.uint8)
        )
    return out


class LatentDataset:
    """The windows that both the DROID leaf and its extracted latents have."""

    def __init__(
        self,
        dataset: Any,
        latents: Any,
        *,
        dataset_name: str,
        key_convention: str,
        chunk: int,
        stride: int = 1,
        obs_history: int = 4,
        obs_interval: int = 2,
        max_missing: float = 0.0,
    ) -> None:
        if dataset_name not in DO.SUPPORTED_DATASETS:
            raise ValueError(
                f"dataset_name={dataset_name!r} is not one of {list(DO.SUPPORTED_DATASETS)}. It "
                "comes from the extracted latents manifest's `dataset` field."
            )
        if key_convention not in WI.KEY_CONVENTIONS:
            raise ValueError(
                f"key_convention={key_convention!r} must be one of {WI.KEY_CONVENTIONS}. It comes "
                "from the extracted latents manifest."
            )
        self.dataset_name = dataset_name
        self.key_convention = key_convention
        self.chunk = int(chunk)
        self.stride = int(stride)
        self.obs_history = int(obs_history)
        self.obs_interval = int(obs_interval)
        self.latents = latents

        self.leaf = WI.unwrap_leaf(dataset)

        aligned, used = WI.plan_window_columns(
            self.leaf, stride=self.stride, convention=key_convention
        )
        if used != key_convention:
            raise ValueError(
                f"asked for convention {key_convention!r} and got {used!r}; the leaf cannot "
                "express the convention the latents were extracted under."
            )

        self.sample_stride: int = int(getattr(self.leaf, "_sample_stride", 1) or 1)
        if self.sample_stride <= 0:
            raise ValueError(
                f"leaf _sample_stride must be positive, got {self.sample_stride}"
            )
        self.prev_step: int | None = (
            DO.prev_key_step(self.chunk, sample_stride=self.sample_stride)
            if self.chunk > 0 and self.chunk % self.sample_stride == 0
            else None
        )
        WI.check_stride_alignment(
            self.stride,
            self.chunk,
            obs_history=self.obs_history,
            obs_interval=self.obs_interval,
            sample_stride=self.sample_stride,
        )

        self.row_of = WT.KeyIndex.from_keys(latents.keys)
        n_enumerated = int(aligned["flat"].shape[0])
        _rows = self.row_of.rows_for(aligned["episode"], aligned["start"])
        _have = _rows >= 0
        self.windows: Any = WT.WindowTable(
            WI.WindowSpec, {k: v[_have] for k, v in aligned.items()}
        )
        self.latents_rows: np.ndarray = np.ascontiguousarray(
            _rows[_have], dtype=np.int64
        )
        del aligned, _rows, _have

        self.n_enumerated = n_enumerated
        self.n_missing = self.n_enumerated - len(self.windows)
        if self.n_enumerated == 0:
            raise ValueError(
                f"{dataset_name}: the leaf enumerates no windows at all. Check `chunk` against "
                "the manifest's `chunk_length`, and `stride` against its `stride`."
            )
        frac = self.n_missing / self.n_enumerated
        if frac > max_missing:
            _likely = (
                "A handful of individual windows, not a missing shard: most likely read "
                "failures during extraction. Each shard records its own in "
                "`stats_shard*.json` as `skipped` / `skipped_windows`."
                if self.n_missing <= 1000
                else "At this scale suspect a missing extraction shard, or a leaf built with a "
                "different episode filter than extraction used. Count the delivered "
                "`stats_shard*.json` against the manifest's `num_shards` first."
            )
            raise ValueError(
                f"{dataset_name}: {self.n_missing}/{self.n_enumerated} windows have no extracted "
                f"latent (fraction {frac:.3e}, above the {max_missing:.3e} allowed).\n"
                f"  {_likely}"
            )
        self.n_unused = len(latents) - len(self.windows)

    def __len__(self) -> int:
        return len(self.windows)

    def keep_window_mask(self, mask: Any) -> int:
        """Keep the windows (and latent rows) where `mask` is True; returns how many went."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(self.windows),):
            raise ValueError(
                f"mask has shape {mask.shape} for {len(self.windows)} windows"
            )
        idx = np.flatnonzero(mask).astype(np.int64)
        dropped = len(self.windows) - int(idx.size)
        self.windows = self.windows.take(idx)
        self.latents_rows = self.latents_rows[idx]
        return dropped

    def summary(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset_name,
            "convention": self.key_convention,
            "samples": len(self.windows),
            "enumerated": self.n_enumerated,
            "missing_latent": self.n_missing,
            "unused_latents": self.n_unused,
            "chunk": self.chunk,
            "stride": self.stride,
            "episodes": int(np.unique(WT.window_episodes(self.windows)).size),
        }

    def _locate(self, w: WI.WindowSpec) -> DO.Located:
        return DO.locate(
            self.leaf,
            int(w.start),
            int(w.episode),
            self.obs_history,
            self.obs_interval,
        )

    def read_frames(self, w: WI.WindowSpec) -> dict[str, np.ndarray]:
        """`obs_history` past frames per camera, ending at the window's start row."""
        loc = self._locate(w)
        ts = DO.row_timestamps(self.leaf, loc)
        frames_by_view = DO.read_frames(
            self.leaf, loc, ts, decode=getattr(self, "_decode", None)
        )
        return normalise_views(DO.DROID_VIEWS, frames_by_view)

    def read_prev_z(self, w: WI.WindowSpec) -> np.ndarray | None:
        """`[K, 4096]` extracted latent of the previous non-overlapping window, or None."""
        if self.prev_step is None:
            return None
        prev_start = int(w.start) - self.prev_step
        if prev_start < 0:
            return None
        row = self.row_of.get((int(w.episode), prev_start))
        if row is None:
            return None
        return self.latents.z[row]

    def __getitem__(self, i: int) -> LatentSample:
        w = self.windows[i]
        key = (int(w.episode), int(w.start))
        row = self.row_of[key]
        z = self.latents.z[row]
        if z.shape[0] != NUM_LATENT_TOKENS:
            raise ValueError(
                f"extracted latent for {key} is {z.shape}, expected [{NUM_LATENT_TOKENS}, ...]: "
                "the part files disagree with the manifest's K."
            )
        loc = self._locate(w)
        views = self.read_frames(w)
        return LatentSample(
            episode=int(w.episode),
            start=int(w.start),
            instruction=DO.instruction(self.leaf, loc),
            views=views,
            # The <state> rows carry the previous latent; this zero carrier only sizes them.
            state=np.zeros((NUM_LATENT_TOKENS, MODEL_STATE_DIM), dtype=np.float32),
            z=z,
            prev_z=self.read_prev_z(w),
        )
