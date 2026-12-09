# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Past-only observation reads (camera frames, instruction) on the DROID leaf dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from laxe_policy import policy_constants as PC
from laxe_policy.tokenize_batch import PATCH_ALIGNMENT

DATASET = "droid"
DOMAIN = "droid_aligned"
SUPPORTED_DATASETS: tuple[str, ...] = (DATASET,)


@dataclass(frozen=True)
class ViewSpec:
    """One camera: the short name the prompt uses, and the LeRobot feature key on the leaf."""

    short: str
    feature: str


DROID_VIEWS: tuple[ViewSpec, ...] = (
    ViewSpec("left", "observation.image.exterior_image_1_left"),
    ViewSpec("right", "observation.image.exterior_image_2_left"),
    ViewSpec("wrist", "observation.image.wrist_image_left"),
)


@dataclass(frozen=True)
class Located:
    """Everything a frame read needs, derived from one window key."""

    block: int
    episode_start: int
    start_row: int
    rows: tuple[int, ...]


def _history(start_row: int, episode_start: int, obs_history: int, obs_interval: int):
    """The leaf rows of the observation history ending at `start_row`."""
    return tuple(
        PC.history_indices(start_row, episode_start, obs_history, obs_interval)
    )


def locate(
    leaf: Any,
    start: int,
    block: int,
    obs_history: int = PC.OBS_HISTORY,
    obs_interval: int = PC.OBS_INTERVAL,
) -> Located:
    """Turn a window key (`shuffle_blocks`: block, offset) into the leaf rows to read."""
    rec = leaf._episode_records[block]
    ep_first_row = int(rec[1])
    stride = int(getattr(leaf, "_sample_stride", 1) or 1)
    row = ep_first_row + int(start) * stride
    return Located(
        block=block,
        episode_start=ep_first_row,
        start_row=row,
        rows=_history(row, ep_first_row, obs_history, obs_interval),
    )


def prev_key_step(chunk: int, sample_stride: int = 1) -> int:
    """How far back in KEY space the previous NON-OVERLAPPING window sits."""
    stride = int(sample_stride)
    if stride <= 0:
        raise ValueError(f"sample_stride must be positive, got {sample_stride}")
    if int(chunk) % stride != 0:
        raise ValueError(f"chunk={chunk} is not divisible by sample_stride={stride}")
    return int(chunk) // stride


def row_timestamps(leaf: Any, located: Located) -> list[float]:
    """Episode-local seconds for `located.rows`, read from the shard's `timestamp` column."""
    ds = leaf._get_dataset(0)
    rel = located.rows
    remap = getattr(ds, "_absolute_to_relative_idx", None)
    if remap is not None:
        rel = [remap[j] for j in located.rows]
    col = ds.hf_dataset[list(rel)]["timestamp"]
    return [float(t) for t in col]


def _droid_task_text(leaf: Any, located: Located) -> str:
    """DROID's raw `meta/tasks` string for this window (all annotations, `" | "`-joined)."""
    ds = leaf._get_dataset(0)
    rel = located.start_row
    remap = getattr(ds, "_absolute_to_relative_idx", None)
    if remap is not None:
        rel = remap[located.start_row]
    task_index = int(ds.hf_dataset[int(rel)]["task_index"])
    return str(ds.meta.tasks.iloc[task_index].name)


def instruction(leaf: Any, located: Located) -> str:
    """The task sentence for this window's episode: its first annotation."""
    text = _droid_task_text(leaf, located)
    return text.split(" | ")[0] if " | " in text else text


def _leaf_view_hw(leaf: Any) -> tuple[str, tuple[int, int]] | None:
    """`(attr read, (H, W))` the leaf is configured to emit, or None if it is not."""
    got = getattr(leaf, "_view_size", None)
    if got is None:
        return None
    return "_view_size", (int(got[0]), int(got[1]))


def _fit_to_view_size(frames: Any, view_size: Any) -> Any:
    """Resize `[T,C,H,W]` to the leaf's configured view size, exactly as the leaf's own decoder does."""
    if view_size is None:
        return frames
    import torch.nn.functional as F  # noqa: PLC0415

    target = (int(view_size[0]), int(view_size[1]))
    if (int(frames.shape[-2]), int(frames.shape[-1])) == target:
        return frames
    return F.interpolate(frames, size=target, mode="bilinear", align_corners=False)


def assert_frames_match_leaf_view_size(
    leaf: Any, frames_by_feature: dict[str, Any]
) -> None:
    """Post-condition: what `read_frames` returns must be the size the leaf is configured to emit."""
    resolved = _leaf_view_hw(leaf)
    if resolved is None:
        return
    attr, want = resolved

    bad = {}
    for key, frames in frames_by_feature.items():
        shape = getattr(frames, "shape", None)
        if shape is None or len(shape) < 2:
            continue
        h, w = int(shape[-2]), int(shape[-1])
        if h != want[0] or w != want[1]:
            bad[key] = (h, w)
    if bad:
        raise ValueError(
            f"{DATASET}: read_frames returned {bad}, but the leaf's `{attr}` says every view is "
            f"{want}. The extracted latents were computed from views at the leaf's size, so a "
            "mismatch trains the policy on a differently-scaled world. Resize on the read path; "
            "do not relax this check."
        )


def _read_frames_droid(
    leaf: Any,
    located: Located,
    ts: list[float],
    wanted: tuple[str, ...],
    decode: Callable[..., Any],
) -> dict[str, Any]:
    """droid's frame read."""
    rec = leaf._episode_records[int(located.block)]
    ds_idx, ep_id = int(rec[0]), int(rec[3])
    meta = leaf._get_dataset(ds_idx).meta

    eps = getattr(meta, "episodes", None)
    if eps is None:
        from lerobot.datasets.utils import load_episodes  # noqa: PLC0415

        eps = meta.episodes = load_episodes(meta.root)
    if ep_id >= len(eps):
        raise ValueError(
            f"droid: block {located.block} names episode_id {ep_id}, but shard {ds_idx} has "
            f"{len(eps)} episodes. `_episode_records` and the lerobot episode table disagree."
        )
    row = eps[ep_id]

    stated = row.get("episode_index")
    if stated is not None and int(stated) != ep_id:
        raise ValueError(
            f"droid: positional lookup {ep_id} in shard {ds_idx} returned episode_index "
            f"{int(stated)}. `meta.episodes` is NOT keyed by `_episode_records`' episode_id, so "
            "every frame read here would be a valid row for the WRONG episode. Fix the mapping; "
            "do not relax this check."
        )

    out: dict[str, Any] = {}
    for feature in wanted:
        from_ts = float(row.get(f"videos/{feature}/from_timestamp", 0.0) or 0.0)
        path = meta.get_video_file_path(ep_id, feature)
        if not path.is_absolute():
            path = meta.root / path
        out[feature] = _fit_to_view_size(
            decode(
                path,
                [from_ts + t for t in ts],
                _tolerance_s(leaf),
                getattr(leaf, "_video_backend", None),
            ),
            getattr(leaf, "_view_size", None),
        )
    return out


def read_frames(
    leaf: Any,
    located: Located,
    timestamps: Sequence[float],
    decode: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """`{feature_key: [T, C, H, W]}` for exactly `located.rows`, past-only."""
    ts = [float(t) for t in timestamps]
    if len(ts) != len(located.rows):
        raise ValueError(
            f"{DATASET}: {len(ts)} timestamps for {len(located.rows)} rows. These are produced "
            "together by `row_timestamps`; a mismatch means one of them was rebuilt by hand."
        )
    wanted = tuple(v.feature for v in DROID_VIEWS)
    if decode is None:
        from lerobot.datasets.video_utils import (  # noqa: PLC0415
            decode_video_frames as decode,
        )
    out = _read_frames_droid(leaf, located, ts, wanted, decode)
    assert_frames_match_leaf_view_size(leaf, out)
    return _pad_to_patch_grid(leaf, out)


def _pad_to_patch_grid(leaf: Any, out: dict[str, Any]) -> dict[str, Any]:
    """Zero-pad each view BOTTOM/RIGHT to the 32-px grid, matching the latent action encoder."""
    resolved = _leaf_view_hw(leaf)
    if resolved is None:
        return out
    h, w = int(resolved[1][0]), int(resolved[1][1])
    gh = -(-h // PATCH_ALIGNMENT) * PATCH_ALIGNMENT
    gw = -(-w // PATCH_ALIGNMENT) * PATCH_ALIGNMENT
    if (gh, gw) == (h, w):
        return out
    import torch.nn.functional as F  # noqa: PLC0415

    padded: dict[str, Any] = {}
    for key, frames in out.items():
        shape = getattr(frames, "shape", None)
        if shape is None or (int(shape[-2]), int(shape[-1])) != (h, w):
            padded[key] = frames
            continue
        padded[key] = F.pad(frames, (0, gw - w, 0, gh - h), value=0.0)
    return padded


def _tolerance_s(leaf: Any) -> float:
    """Seconds of slack the decoder allows between a requested and a delivered frame."""
    dt = getattr(leaf, "_source_dt", None)
    if dt:
        return float(dt) / 2.0
    fps = float(getattr(leaf, "fps", 0.0) or 0.0)
    return (1.0 / fps / 2.0) if fps > 0 else 1e-4
