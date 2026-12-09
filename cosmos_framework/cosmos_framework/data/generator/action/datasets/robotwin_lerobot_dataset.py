# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""RoboTwin 2.0 (``lerobot/robotwin_unified``) in the aligned action layout, for latent-action training."""

from __future__ import annotations

import logging
import random
from abc import abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from cosmos_framework.data.generator.action.action_normalization import (
    normalizer_stats_dir,
)
from cosmos_framework.data.generator.action.datasets.base_dataset import (
    ActionBaseDataset,
)

logger: logging.Logger = logging.getLogger(__name__)

CAM_HIGH = "observation.images.cam_high"
CAM_LEFT_WRIST = "observation.images.cam_left_wrist"
CAM_RIGHT_WRIST = "observation.images.cam_right_wrist"

CORE_KEY: str = CAM_HIGH
AUX_KEYS: tuple[str, ...] = (CAM_LEFT_WRIST, CAM_RIGHT_WRIST)
ALL_VIDEO_KEYS: tuple[str, ...] = (CORE_KEY, *AUX_KEYS)

VIEW_PHRASE: dict[str, str] = {
    CAM_HIGH: "a fixed camera above and in front of the table, showing both arms and the whole workspace",
    CAM_LEFT_WRIST: "a camera mounted on the left arm's wrist, looking out along its gripper",
    CAM_RIGHT_WRIST: "a camera mounted on the right arm's wrist, looking out along its gripper",
}

_SINGLE_VIEWPOINT: dict[str, str] = {
    CAM_HIGH: "third_person_view",
    CAM_LEFT_WRIST: "wrist_view",
    CAM_RIGHT_WRIST: "wrist_view",
}

DOMAIN_NAME = "robotwin_aligned"
SHARED_DIM_PER_ARM = 10
NATIVE_JOINT_DIM = 14

_STATE_FEATURE = "observation.state"
_ACTION_FEATURE = "action"

DEFAULT_MAX_ABS_JOINT_RAD = 3.2

CLEAN_EPISODES_PER_TASK = 50
EPISODES_PER_TASK = 550
ARCHIVE_SPLITS = ("clean", "randomized")

# The 50 tasks of ``lerobot/robotwin_unified`` in alphabetical block order (550 episodes each).
ROBOTWIN_TASKS: tuple[str, ...] = (
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "click_alarmclock",
    "click_bell",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "hanging_mug",
    "lift_pot",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "move_stapler_pad",
    "open_laptop",
    "open_microwave",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "put_bottles_dustbin",
    "put_object_cabinet",
    "rotate_qrcode",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
    "stamp_seal",
    "turn_switch",
)
# The 7 tasks held out of codec training (43 train / 7 held-out split).
HELDOUT_TASKS: tuple[str, ...] = (
    "move_stapler_pad",
    "open_microwave",
    "place_bread_basket",
    "place_empty_cup",
    "place_object_scale",
    "stack_blocks_three",
    "stamp_seal",
)

DEFAULT_VIEW_HW: tuple[int, int] = (288, 384)


AUX_ASPECT: float = 4 / 3


def layout_sentence_for(kept_keys: Sequence[str]) -> str:
    """The decoder's description of the composite it is actually being shown."""
    if len(kept_keys) == 1:
        return f"A single view from {VIEW_PHRASE[kept_keys[0]]}."
    top, rest = kept_keys[0], list(kept_keys[1:])
    if len(rest) == 1:
        return f"The top row is {VIEW_PHRASE[top]}. The bottom row is {VIEW_PHRASE[rest[0]]}."
    joined = " The bottom row contains two horizontally concatenated views: on the left, {a}; on the right, {b}."
    return f"The top row is {VIEW_PHRASE[top]}." + joined.format(
        a=VIEW_PHRASE[rest[0]], b=VIEW_PHRASE[rest[1]]
    )


class RoboTwinLeRobotDataset(ActionBaseDataset):
    """Base reader for ``lerobot/robotwin_unified`` windows (subclassed by ``RoboTwinAlignedDataset``)."""

    def __init__(
        self,
        root: str,
        *,
        fps: float = 30.0,
        chunk_length: int = 16,
        mode: str = "wam",
        pose_convention: str = "backward_framewise",
        tolerance_s: float = 1e-3,
        action_normalization: str | None = None,
        sample_stride: int = 1,
        view_hw: tuple[int, int] = DEFAULT_VIEW_HW,
        view_policy: str = "single_or_all",
        p_single_view: float = 0.5,
        match_encoder_views: bool = True,
        max_abs_joint_rad: float | None = DEFAULT_MAX_ABS_JOINT_RAD,
        min_episode_length: int = 0,
        archive_split: str | None = None,
        exclude_tasks: Sequence[str] | None = None,
        latent_action: dict | None = None,
        action_stats_path: str | None = None,
    ) -> None:
        from cosmos_framework.data.generator.action.view_composite import VIEW_POLICIES

        if view_policy not in VIEW_POLICIES:
            raise ValueError(
                f"view_policy must be one of {VIEW_POLICIES}, got {view_policy!r}"
            )
        if view_policy == "single_core_or_all" and ALL_VIDEO_KEYS[0] != CORE_KEY:
            raise AssertionError(
                f"view_policy='single_core_or_all' pins camera index 0, but ALL_VIDEO_KEYS[0] is "
                f"{ALL_VIDEO_KEYS[0]!r}, not CORE_KEY {CORE_KEY!r}."
            )
        super().__init__(
            root=root,
            domain_name=DOMAIN_NAME,
            fps=fps,
            chunk_length=chunk_length,
            mode=mode,
            pose_convention=pose_convention,
            tolerance_s=tolerance_s,
            viewpoint="concat_view",
            action_normalization=action_normalization,
            sample_stride=sample_stride,
        )
        self._view_hw = (int(view_hw[0]), int(view_hw[1]))
        self._view_policy = view_policy
        self._p_single_view = float(p_single_view)
        self._match_encoder_views = bool(match_encoder_views)
        self._latent_action = latent_action
        if archive_split is not None and archive_split not in ARCHIVE_SPLITS:
            raise ValueError(
                f"archive_split must be None or one of {ARCHIVE_SPLITS}, got {archive_split!r}"
            )
        self._archive_split = archive_split
        excluded = tuple(exclude_tasks or ())
        unknown = [t for t in excluded if t not in ROBOTWIN_TASKS]
        if unknown:
            raise ValueError(
                f"exclude_tasks contains unknown RoboTwin task(s): {unknown}"
            )
        self._exclude_tasks: tuple[str, ...] = excluded
        self._exclude_task_blocks: frozenset[int] = frozenset(
            ROBOTWIN_TASKS.index(t) for t in excluded
        )
        if action_stats_path is not None:
            self._action_stats_path = Path(action_stats_path)
        self._resolve_frame_stride()
        self._check_video_keys()
        self._check_latent_action_cfg()
        self._build_index(max_abs_joint_rad, min_episode_length)
        self._patch_decoder_cache()

    def _resolve_frame_stride(self) -> None:
        """The declared fps must divide the source's, and the ratio becomes the FRAME stride."""
        source_fps = float(self._info.get("fps", 0.0))
        if not source_fps:
            self._frame_stride = 1
            self._source_dt = self._dt
            return
        ratio = source_fps / self._fps
        stride = int(round(ratio))
        if stride < 1 or abs(ratio - stride) > 1e-6:
            raise ValueError(
                f"fps={self._fps} but {self._root}/meta/info.json records {source_fps}, and "
                f"{source_fps}/{self._fps} = {ratio:.6f} is not a positive integer. No fixed "
                "frame stride reproduces the target rate, so the decoder would be asked for "
                "frames off the source grid."
            )
        self._frame_stride = stride
        self._source_dt = 1.0 / source_fps

    def _check_video_keys(self) -> None:
        """Every camera must carry its OWN ``file_index``, or two of three resolve to one mp4."""
        probe = next(iter(self._episodes.values()))
        missing = [k for k in ALL_VIDEO_KEYS if f"videos/{k}/file_index" not in probe]
        if missing:
            raise ValueError(
                f"{self._root}: meta/episodes carries no per-camera file_index for {missing}. "
                "Without it every camera falls back to data/file_index and the wrist views "
                "decode frames from a different episode."
            )
        for key in ALL_VIDEO_KEYS:
            if key not in self._info.get("features", {}):
                raise ValueError(
                    f"{self._root}: meta/info.json has no feature {key!r}."
                )

    def _check_latent_action_cfg(self) -> None:
        if self._latent_action is None:
            return
        n_aux = int(self._latent_action.get("num_aux_views", 0))
        if n_aux not in (0, 2 * len(AUX_KEYS)):
            raise ValueError(
                f"latent_action.num_aux_views={n_aux}; RoboTwin has {len(AUX_KEYS)} auxiliary "
                f"cameras, so the only coherent values are 0 and {2 * len(AUX_KEYS)}."
            )
        if (
            self._match_encoder_views
            and n_aux
            and not self._latent_action.get("per_view_drop")
        ):
            raise ValueError(
                "match_encoder_views=True needs latent_action.per_view_drop=True: the prompt "
                "schema groups every auxiliary camera into one channel otherwise, so it renders "
                "all the aux views or none while the pixels follow the per-camera draw. That "
                "mismatch only surfaces inside the encoder's first forward, after allocation."
            )
        hw = self._latent_action.get("frame_hw")
        if hw is not None and (int(hw[0]), int(hw[1])) != self._view_hw:
            raise ValueError(
                f"latent_action.frame_hw={tuple(hw)} but this dataset holds views at "
                f"{self._view_hw}. The tokenizer sizes the encoder's view from frame_hw, so a "
                "stale value shows the encoder a different crop than the decoder renders."
            )
        cfg_frames = self._latent_action.get("num_frames")
        if cfg_frames is not None and int(cfg_frames) != self._chunk_length + 1:
            raise ValueError(
                f"latent_action.num_frames={int(cfg_frames)} but chunk_length={self._chunk_length} "
                f"yields {self._chunk_length + 1} observation frames. Nothing else cross-checks "
                "these two, and they disagree only inside the first forward."
            )

    def _patch_decoder_cache(self) -> None:
        """Bound lerobot's per-worker video-decoder cache."""
        try:
            from cosmos_framework.data.generator.action.datasets.cosmos3_action_lerobot import (
                _patch_decoder_cache,
            )
        except ImportError:  # pragma: no cover - the helper is present in this tree
            return
        _patch_decoder_cache()

    def _episode_joint_extremes(self) -> dict[int, tuple[float, int]]:
        """``{episode: (max |joint|, length)}`` read from the per-episode stats already in meta."""
        out: dict[int, tuple[float, int]] = {}
        for idx, row in self._episodes.items():
            lo = np.asarray(row["stats/action/min"], dtype=np.float64).ravel()
            hi = np.asarray(row["stats/action/max"], dtype=np.float64).ravel()
            arm = [c for c in range(NATIVE_JOINT_DIM) if c not in (6, 13)]
            peak = float(max(np.abs(lo[arm]).max(), np.abs(hi[arm]).max()))
            out[idx] = (peak, int(row["length"]))
        return out

    def _build_index(
        self, max_abs_joint_rad: float | None, min_episode_length: int
    ) -> None:
        """Load the joint columns once and build the compact per-episode window index."""
        state_parts, action_parts, index_parts, episode_parts, task_parts = (
            [],
            [],
            [],
            [],
            [],
        )
        for path in sorted((self._root / "data").glob("chunk-*/file-*.parquet")):
            table = pq.read_table(
                path,
                columns=[
                    "index",
                    "episode_index",
                    "task_index",
                    _STATE_FEATURE,
                    _ACTION_FEATURE,
                ],
            )
            index_parts.append(table["index"].to_numpy())
            episode_parts.append(table["episode_index"].to_numpy())
            task_parts.append(table["task_index"].to_numpy())
            state_parts.append(
                np.asarray(table[_STATE_FEATURE].to_pylist(), dtype=np.float32)
            )
            action_parts.append(
                np.asarray(table[_ACTION_FEATURE].to_pylist(), dtype=np.float32)
            )
        if not index_parts:
            raise FileNotFoundError(
                f"No data parquet found under {self._root / 'data'}."
            )

        order = np.argsort(np.concatenate(index_parts).astype(np.int64), kind="stable")
        self._row_episode = np.concatenate(episode_parts).astype(np.int64)[order]
        self._row_task = np.concatenate(task_parts).astype(np.int64)[order]
        self._row_state = np.concatenate(state_parts, axis=0)[order]
        self._row_action = np.concatenate(action_parts, axis=0)[order]
        self._check_action_is_next_state()

        if not np.all(np.diff(self._row_episode) >= 0):
            raise ValueError(
                "episode_index is not non-decreasing after sorting by frame index."
            )
        ep_vals, ep_starts, ep_counts = np.unique(
            self._row_episode, return_index=True, return_counts=True
        )
        keep = self._episode_keep_mask(ep_vals, max_abs_joint_rad, min_episode_length)
        self._ep_vals = ep_vals.astype(np.int64)[keep]
        self._ep_starts = ep_starts.astype(np.int64)[keep]
        counts = ep_counts.astype(np.int64)[keep]
        span = self._chunk_length * self._frame_stride
        self._valid_cum = np.cumsum(np.maximum(0, counts - span)).astype(np.int64)
        logger.info(
            "Loaded RoboTwin root=%s view_hw=%s fps=%s frame_stride=%d episodes=%d (of %d) windows=%d",
            self._root,
            self._view_hw,
            self._fps,
            self._frame_stride,
            len(self._ep_vals),
            len(ep_vals),
            self.__len__(),
        )

    def _episode_keep_mask(
        self,
        ep_vals: np.ndarray,
        max_abs_joint_rad: float | None,
        min_episode_length: int,
    ) -> np.ndarray:
        extremes = self._episode_joint_extremes()
        keep = np.ones(len(ep_vals), dtype=bool)
        n_bad_joint = n_short = 0
        for i, ep in enumerate(ep_vals.tolist()):
            peak, length = extremes.get(int(ep), (0.0, 0))
            if max_abs_joint_rad is not None and peak > float(max_abs_joint_rad):
                keep[i] = False
                n_bad_joint += 1
            elif length < max(min_episode_length, self._chunk_length + 1):
                keep[i] = False
                n_short += 1
        if n_bad_joint or n_short:
            logger.info(
                "RoboTwin filter: dropped %d episode(s) with |joint| > %s rad and %d shorter than "
                "%d frames, of %d.",
                n_bad_joint,
                max_abs_joint_rad,
                n_short,
                self._chunk_length + 1,
                len(ep_vals),
            )
        if self._archive_split is not None:
            offset = ep_vals % EPISODES_PER_TASK
            is_clean = offset < CLEAN_EPISODES_PER_TASK
            in_split = is_clean if self._archive_split == "clean" else ~is_clean
            n_split = int((keep & ~in_split).sum())
            keep &= in_split
            logger.info(
                "RoboTwin archive_split=%s: dropped %d episode(s), kept %d of %d.",
                self._archive_split,
                n_split,
                int(keep.sum()),
                len(ep_vals),
            )

        if self._exclude_task_blocks:
            task_blocks = ep_vals // EPISODES_PER_TASK
            in_heldout = np.isin(task_blocks, list(self._exclude_task_blocks))
            n_heldout = int((keep & in_heldout).sum())
            keep &= ~in_heldout
            logger.info(
                "RoboTwin exclude_tasks (%d tasks): dropped %d episode(s), kept %d of %d.",
                len(self._exclude_task_blocks),
                n_heldout,
                int(keep.sum()),
                len(ep_vals),
            )

        if not keep.any():
            raise ValueError(f"{self._root}: every episode was filtered out.")
        return keep

    def _load_norm_stats(self) -> dict[str, torch.Tensor]:
        path = getattr(self, "_action_stats_path", None)
        if self._norm_stats is None and path is not None:
            from cosmos_framework.data.generator.action.action_normalization import (
                load_action_stats,
            )

            self._norm_stats = {
                key: torch.from_numpy(value).float()
                for key, value in load_action_stats(str(path)).items()
            }
        return super()._load_norm_stats()

    def _check_action_is_next_state(self) -> None:
        """Pin ``action[t] == state[t+1]``, the identity the Case-B rows rely on."""
        n = len(self._row_episode)
        if n < 3:
            return
        rng = np.random.default_rng(0)
        probe = rng.choice(n - 1, size=min(20_000, n - 1), replace=False)
        probe = probe[self._row_episode[probe] == self._row_episode[probe + 1]]
        if (
            probe.size == 0
        ):  # pragma: no cover - only for a one-frame-per-episode corpus
            return
        gap = float(np.abs(self._row_action[probe] - self._row_state[probe + 1]).max())
        if gap > 1e-5:
            logger.warning(
                "RoboTwin: action[t] != state[t+1] (max |diff| %.3e over %d sampled frames). The "
                "documented identity does not hold; the Case-B conditioning row and the command "
                "rows may describe different signals.",
                gap,
                probe.size,
            )

    def __len__(self) -> int:
        return int(self._valid_cum[-1]) if self._valid_cum.size else 0

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """Per-episode ``(start, length)`` blocks over the flat index."""
        blocks: list[tuple[int, int]] = []
        prev = 0
        for cum in np.asarray(self._valid_cum).tolist():
            cum = int(cum)
            if cum > prev:
                blocks.append((prev, cum - prev))
            prev = cum
        return blocks

    @classmethod
    def _stats_path(cls) -> Path:
        return normalizer_stats_dir() / "robotwin_aligned_stats.json"

    def _resolve_index(self, idx: int) -> tuple[int, int, int]:
        """Flat index -> ``(episode_value, absolute_row_of_window_start, frame_offset)``."""
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(f"index {idx} out of range for {len(self)} windows")
        slot = int(np.searchsorted(self._valid_cum, idx, side="right"))
        prev = int(self._valid_cum[slot - 1]) if slot else 0
        offset = idx - prev
        return int(self._ep_vals[slot]), int(self._ep_starts[slot]) + offset, offset

    @abstractmethod
    def _build_action(self, row0: int) -> torch.Tensor: ...

    def _decode_views(
        self, episode: dict[str, Any], offset: int
    ) -> dict[str, torch.Tensor]:
        """One ``[T, C, H, W]`` float tensor in [0,1] per camera, resized to ``view_hw``."""
        from lerobot.datasets.video_utils import decode_video_frames

        step = self._frame_stride
        timestamps = [
            (offset + i * step) * self._source_dt for i in range(self._chunk_length + 1)
        ]
        views: dict[str, torch.Tensor] = {}
        for key in ALL_VIDEO_KEYS:
            from_ts = float(episode.get(f"videos/{key}/from_timestamp", 0.0))
            frames = decode_video_frames(
                self._video_path(episode, key),
                [from_ts + ts for ts in timestamps],
                self._tolerance_s,
            )
            views[key] = self._resize(frames)
        return views

    def _resize(self, frames: torch.Tensor) -> torch.Tensor:
        target_h, target_w = self._view_hw
        if int(frames.shape[-2]) == target_h and int(frames.shape[-1]) == target_w:
            return frames
        return F.interpolate(
            frames, size=(target_h, target_w), mode="bilinear", align_corners=False
        )

    def _draw_views(self, episode_idx: int, offset: int) -> tuple[bool, ...]:
        from cosmos_framework.data.generator.action.view_composite import (
            choose_view_subset,
        )

        return choose_view_subset(
            self._view_policy,
            len(ALL_VIDEO_KEYS),
            episode_idx=int(episode_idx),
            start=int(offset),
            epoch=int(getattr(self, "_dp_epoch_hint", 0)),
            p_single=self._p_single_view,
        )

    @staticmethod
    def _kept_keys(keep: Sequence[bool]) -> list[str]:
        """The camera keys a :meth:`_draw_views` draw keeps, in slot order."""
        return [k for k, on in zip(ALL_VIDEO_KEYS, keep) if on]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from cosmos_framework.data.generator.action.view_composite import (
            composite_views,
        )

        episode_idx, row0, offset = self._resolve_index(int(idx))
        episode = self._episodes[episode_idx]
        action = self._build_action(row0)
        views = self._decode_views(episode, offset)

        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            truncate_to_clip,
        )

        _t_clip, views, action = truncate_to_clip(
            self._latent_action,
            views,
            action,
            episode_idx,
            offset,
            int(getattr(self, "_dp_epoch_hint", 0)),
        )

        keep = self._draw_views(episode_idx, offset)
        kept_keys = self._kept_keys(keep)
        self._last_kept_keys: tuple[str, ...] = tuple(kept_keys)
        video = composite_views(
            views[kept_keys[0]],
            [views[k] for k in kept_keys[1:]],
            aux_aspect=AUX_ASPECT,
        )

        extras: dict[str, Any] = {
            "additional_view_description": layout_sentence_for(kept_keys)
        }
        extras.update(self._encoder_extras(views, keep, episode_idx, offset))
        result = self._build_result(
            mode=self._choose_mode(),
            video=video,
            action=action,
            ai_caption=self._caption(episode, row0),
            **extras,
        )
        result["viewpoint"] = (
            "concat_view" if len(kept_keys) > 1 else _SINGLE_VIEWPOINT[kept_keys[0]]
        )
        return result

    def _caption(self, episode: dict[str, Any], row0: int) -> str:
        """The episode's own instruction."""
        tasks = episode.get("tasks")
        if tasks is not None and len(tasks):
            return str(random.choice(list(tasks)))
        return self._tasks.get(int(self._row_task[row0]), "")

    def _encoder_extras(
        self,
        views: dict[str, torch.Tensor],
        keep: Sequence[bool],
        episode_idx: int,
        offset: int,
    ) -> dict[str, Any]:
        """The ``encoder_*`` keys, or none at all."""
        if self._latent_action is None:
            return {}
        from cosmos_framework.data.generator.action.latent_action_slots import (
            build_encoder_slots,
            choose_present_slots,
        )

        epoch = int(getattr(self, "_dp_epoch_hint", 0))
        out: dict[str, Any] = {
            "latent_action_present": torch.tensor(
                choose_present_slots(self._latent_action, episode_idx, offset, epoch),
                dtype=torch.bool,
            ),
        }
        out.update(
            build_encoder_slots(
                self._latent_action,
                views,
                core_key=CORE_KEY,
                aux_keys=AUX_KEYS,
                camera_labels=[VIEW_PHRASE[k] for k in ALL_VIDEO_KEYS],
                episode_idx=episode_idx,
                start=offset,
                epoch=epoch,
                dataset_name="robotwin",
                keep_view_override=list(keep) if self._match_encoder_views else None,
            )
        )
        return out
