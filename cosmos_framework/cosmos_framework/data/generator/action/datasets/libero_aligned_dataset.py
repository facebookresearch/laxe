# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""LIBERO in the aligned action layout: 48 shared channels + 8 native = **56**."""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from cosmos_framework.data.generator.action.action_normalization import (
    load_action_stats as _load_action_stats_file,
    normalizer_stats_dir,
)
from cosmos_framework.data.generator.action.action_spec import (
    ActionSpec,
    build_action_spec,
    Joint,
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    ABS_RIGHT_SLICE,
    ALIGNED_WIDTH,
    GripSignal,
    REL_SLICE,
    relative_block,
    RelativeAnchor,
    shared_spec_blocks,
    SHARED_ACTION_DIM,
    action_valid,
)
from cosmos_framework.data.generator.action.datasets.libero_lerobot_dataset import (
    _SINGLE_VIEWPOINT,
    ALL_VIDEO_KEYS,
    CORE_VIDEO_KEY,
    layout_sentence_for,
    LIBEROLeRobotDataset,
    VIEW_PHRASE,
)
from cosmos_framework.data.generator.action.domain_utils import (
    EMBODIMENT_TO_RAW_ACTION_DIM,
    get_domain_id,
)
from cosmos_framework.data.generator.action.tool_frames import (
    ROT_ROBOSUITE_HAND_BODY,
    to_house_rotation,
)
from scipy.spatial.transform import Rotation

logger: logging.Logger = logging.getLogger(__name__)

_STATE_FEATURE = "observation.state"
_INDEX_FEATURE = "index"

LIBERO_NATIVE_DIM: int = 7
LIBERO_NATIVE_JAW_DIM: int = 1
LIBERO_ALIGNED_DOMAIN: str = "libero_aligned"
LIBERO_ACTION_DIM: int = (
    SHARED_ACTION_DIM + LIBERO_NATIVE_DIM + LIBERO_NATIVE_JAW_DIM
)
NATIVE_OSC_SLICE: slice = slice(SHARED_ACTION_DIM, SHARED_ACTION_DIM + LIBERO_NATIVE_DIM)
NATIVE_JAW_MEAS: int = NATIVE_OSC_SLICE.stop
_NATIVE_GRIP_COL: int = 6
GRIP_CHANNEL: int = ABS_RIGHT_SLICE.stop - 1

SCENE_BASE_POS_WORLD: tuple[tuple[float, float, float], ...] = (
    (-0.660, 0.0, 0.912),
    (-0.510, 0.0, 0.420),
    (-0.750, 0.0, 0.912),
    (-0.600, 0.0, 0.000),
)

HOME_GRIP_SITE_IN_BASE_M: tuple[float, float, float] = (
    0.45689670,
    -0.00031902,
    0.26108425,
)

_SCENE_MARGIN_FLOOR_M = 0.02

JAW_WIDTH_OPEN_M: float = 0.08

def _aligned_stats_path() -> Path:
    """Stats for the aligned layout."""
    return normalizer_stats_dir() / "libero_aligned_stats.json"


def check_libero_aligned_registration() -> int:
    """Return the domain id, refusing to construct against a half-applied registration."""
    domain_id = get_domain_id(LIBERO_ALIGNED_DOMAIN)
    for table_name, table in (
        ("domain_utils.EMBODIMENT_TO_RAW_ACTION_DIM", EMBODIMENT_TO_RAW_ACTION_DIM),
        ("aligned_action.ALIGNED_WIDTH", ALIGNED_WIDTH),
    ):
        if LIBERO_ALIGNED_DOMAIN not in table:
            raise RuntimeError(
                f"{LIBERO_ALIGNED_DOMAIN!r} is missing from {table_name}. Add "
                f'"{LIBERO_ALIGNED_DOMAIN}": {LIBERO_ACTION_DIM},'
            )
        if table[LIBERO_ALIGNED_DOMAIN] != LIBERO_ACTION_DIM:
            raise RuntimeError(
                f"{table_name}[{LIBERO_ALIGNED_DOMAIN!r}] is "
                f"{table[LIBERO_ALIGNED_DOMAIN]} but this member emits "
                f"{LIBERO_ACTION_DIM} channels. At inference the served action is unpadded to "
                "the table's width, so the disagreement drops a trailing block silently."
            )
    return domain_id


def libero_aligned_components() -> list[Any]:
    """The 56 aligned-layout channels as ``ActionSpec`` components."""
    return [
        *shared_spec_blocks(),
        Joint(n=LIBERO_NATIVE_DIM, label="osc", prefix="native"),
        GripSignal("native_jaw_meas"),
    ]


def scene_home_positions_world() -> np.ndarray:
    """``[4, 3]`` grip-site home position in the world frame, one row per scene."""
    return np.asarray(SCENE_BASE_POS_WORLD, dtype=np.float64) + np.asarray(
        HOME_GRIP_SITE_IN_BASE_M, dtype=np.float64
    )


def libero_scene_of_home(home_pos_world: np.ndarray) -> tuple[int, float]:
    """``(scene, margin)`` for one home grip-site position in the world frame."""
    p = np.asarray(home_pos_world, dtype=np.float64).reshape(-1)
    if p.shape != (3,):
        raise ValueError(f"home_pos_world must have shape (3,); got {p.shape}")
    dist = np.linalg.norm(scene_home_positions_world() - p[None, :], axis=1)
    order = np.argsort(dist)
    return int(order[0]), float(dist[order[1]] - dist[order[0]])


def libero_jaw_closure(state: np.ndarray) -> np.ndarray:
    """``[n]`` closure in ``[0, 1]``, 0 = open, from the two finger columns of ``state``."""
    st = np.asarray(state, dtype=np.float64)
    width = st[:, 6] - st[:, 7]
    return np.clip(1.0 - width / JAW_WIDTH_OPEN_M, 0.0, 1.0)


def libero_aligned_pose(
    state: np.ndarray, scene: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(pos[n,3], rot6d[n,6], quat_xyzw[n,4])`` -- the aligned grip-site pose in the base frame."""
    st = np.asarray(state, dtype=np.float64)
    if st.ndim != 2 or st.shape[1] != 8:
        raise ValueError(f"state must have shape (n, 8); got {st.shape}")
    if not 0 <= int(scene) < len(SCENE_BASE_POS_WORLD):
        raise ValueError(
            f"scene must be one of 0..{len(SCENE_BASE_POS_WORLD) - 1}; got {scene!r}"
        )
    pos = st[:, 0:3] - np.asarray(SCENE_BASE_POS_WORLD[int(scene)], dtype=np.float64)
    matrices = to_house_rotation(
        Rotation.from_rotvec(st[:, 3:6]).as_matrix(), ROT_ROBOSUITE_HAND_BODY
    )
    rot6d = np.concatenate([matrices[:, :, 0], matrices[:, :, 1]], axis=-1)
    return pos, rot6d, Rotation.from_matrix(matrices).as_quat()


def libero_episode_start_command(start_state: np.ndarray) -> np.ndarray:
    """The ``[7]`` command native row 0 carries at an EPISODE START, where no command preceded it."""
    out = np.zeros(LIBERO_NATIVE_DIM, dtype=np.float64)
    closure = float(libero_jaw_closure(np.asarray(start_state).reshape(1, -1))[0])
    out[_NATIVE_GRIP_COL] = 1.0 if closure < 0.5 else 0.0
    return out


def libero_shift_native(
    row_action: np.ndarray,
    start: int,
    ep_start: int,
    n_rows: int,
    *,
    start_state: np.ndarray | None = None,
) -> np.ndarray:
    """``[n_rows, 7]`` raw actions, shifted so row t is the command that PRODUCED pose t."""
    if n_rows < 1:
        raise ValueError(f"n_rows must be >= 1; got {n_rows}")
    if start < ep_start:
        raise ValueError(f"start {start} precedes its episode's first frame {ep_start}")
    first = start - 1
    if first >= ep_start:
        return np.asarray(row_action[first : first + n_rows], dtype=np.float64)
    if start_state is None:
        raise ValueError(
            "a window at its episode's first frame needs start_state= (the episode's first "
            "observation.state) for its zero-step row 0"
        )
    rows = np.asarray(row_action[ep_start : ep_start + n_rows - 1], dtype=np.float64)
    return np.concatenate(
        [libero_episode_start_command(start_state)[None], rows], axis=0
    )


def libero_aligned_action_and_valid(
    state: np.ndarray,
    native_action: np.ndarray,
    *,
    scene: int,
    anchor_state: np.ndarray,
    episode_start: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """``(action[n, 56], action_valid[n, 56])`` from one window's raw columns."""
    st = np.asarray(state, dtype=np.float64)
    nat = np.asarray(native_action, dtype=np.float64)
    if st.ndim != 2 or st.shape[1] != 8:
        raise ValueError(f"state must have shape (n, 8); got {st.shape}")
    if nat.shape != (st.shape[0], LIBERO_NATIVE_DIM):
        raise ValueError(
            f"native_action must have shape ({st.shape[0]}, {LIBERO_NATIVE_DIM}); "
            f"got {nat.shape}"
        )
    anchor = np.asarray(anchor_state, dtype=np.float64).reshape(1, -1)
    if anchor.shape != (1, 8):
        raise ValueError(f"anchor_state must have shape (8,); got {anchor.shape[1:]}")
    n_rows = st.shape[0]

    pos, rot6d, quat = libero_aligned_pose(st, scene)
    anchor_pos, _, anchor_quat = libero_aligned_pose(anchor, scene)

    rel = relative_block(
        n_rows,
        quat_order="xyzw",
        anchor=RelativeAnchor(right_pos=anchor_pos[0], right_quat=anchor_quat[0]),
        right_pos=pos,
        right_quat=quat,
        right_joint=None,
    )

    intent = (nat[:, _NATIVE_GRIP_COL] < 0.5).astype(np.float64)
    if episode_start:
        intent[0] = 0.0
    action = np.zeros((n_rows, LIBERO_ACTION_DIM), dtype=np.float32)
    action[:, ABS_RIGHT_SLICE] = np.concatenate([pos, rot6d, intent[:, None]], axis=-1)
    action[:, REL_SLICE] = rel.values
    action[:, NATIVE_OSC_SLICE] = nat
    action[:, NATIVE_JAW_MEAS] = libero_jaw_closure(st)

    valid = action_valid(
        rel_valid=rel.valid,
        abs_left=False,
        abs_right=True,
        native_valid=np.ones(
            (n_rows, LIBERO_ACTION_DIM - SHARED_ACTION_DIM), dtype=np.float32
        ),
    )
    if valid.shape != action.shape:
        raise RuntimeError(
            f"action_valid {valid.shape} does not match action {action.shape}"
        )
    return action, valid


class LIBEROAlignedDataset(LIBEROLeRobotDataset):
    """LIBERO emitting the 56-wide aligned action, one row per observation frame (``[chunk_length + 1, 56]``)."""

    def __init__(
        self,
        *args: Any,
        view_policy: str = "all",
        p_single_view: float = 0.5,
        match_encoder_views: bool = True,
        latent_action: dict | None = None,
        **kwargs: Any,
    ) -> None:
        """Every argument except the four named ones is forwarded to the parent reader."""
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            VIEW_POLICIES,
        )

        if view_policy not in VIEW_POLICIES:
            raise ValueError(
                f"view_policy must be one of {VIEW_POLICIES}, got {view_policy!r}"
            )
        if view_policy == "single_core_or_all" and ALL_VIDEO_KEYS[0] != CORE_VIDEO_KEY:
            raise AssertionError(
                f"view_policy='single_core_or_all' pins camera index 0, but ALL_VIDEO_KEYS[0] is "
                f"{ALL_VIDEO_KEYS[0]!r}, not CORE_VIDEO_KEY {CORE_VIDEO_KEY!r}."
            )
        kwargs.setdefault("action_normalization", None)
        super().__init__(*args, **kwargs)
        self._view_policy = view_policy
        self._p_single_view = float(p_single_view)
        self._match_encoder_views = bool(match_encoder_views)
        self._latent_action = latent_action
        self._check_latent_action_cfg()
        self._action_normalization = self._requested_normalization
        check_libero_aligned_registration()
        self._restamp_aligned_identity()
        self._row_state = self._read_state_column()
        self._ep_scene = self._assign_scenes()
        self._emit_action_valid = True
        self._pending_valid: np.ndarray | None = None

    def _check_latent_action_cfg(self) -> None:
        """What the recipe's ``latent_action`` dict must say, checked at CONSTRUCTION."""
        if self._latent_action is None:
            return
        n_aux = int(self._latent_action.get("num_aux_views", 0) or 0)
        if bool(n_aux) != (len(self._video_keys) > 1):
            raise ValueError(
                f"latent_action.num_aux_views={n_aux} declares "
                f"{'auxiliary cameras' if n_aux else 'CORE ONLY'} but "
                f"camera_mode={self._camera_mode!r} decodes {self._video_keys!r}. The exact count "
                "is resolved per sample, so any nonzero value works for a two-camera instance -- "
                "0 does not."
            )
        if (
            n_aux
            and self._match_encoder_views
            and not self._latent_action.get("per_view_drop")
        ):
            raise ValueError(
                "match_encoder_views=True needs latent_action.per_view_drop=True: the prompt "
                "schema groups every auxiliary camera into one channel otherwise, so it renders "
                "all the aux views or none while the pixels follow the per-camera draw. That "
                "mismatch only surfaces inside the encoder's first forward, after allocation."
            )
        hw = self._latent_action.get("frame_hw")
        square = (self._image_size, self._image_size)
        if hw is not None and (int(hw[0]), int(hw[1])) != square:
            raise ValueError(
                f"latent_action.frame_hw={tuple(hw)} but this dataset renders every camera at "
                f"{square} -- `_resize` targets (image_size, image_size) for every video key "
                "alike. The tokenizer sizes the encoder's view from frame_hw and reads it off the "
                "pipeline's dict, not off anything this dataset emits, so a stale or borrowed "
                "value shows the encoder a different crop than the decoder draws, with nothing "
                "raising. If this is a bucket child, give the bucket a per-child frame_hw or turn "
                "on slots_are_decoder_tiles."
            )
        cfg_frames = self._latent_action.get("num_frames")
        if cfg_frames is not None and int(cfg_frames) != self._chunk_length + 1:
            raise ValueError(
                f"latent_action.num_frames={int(cfg_frames)} but chunk_length="
                f"{self._chunk_length} yields {self._chunk_length + 1} observation frames. "
                "Nothing else cross-checks these two, and they disagree only inside the first "
                "forward."
            )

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
        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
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
        aux_keys = tuple(self._video_keys[1:])
        encoder_cfg = self._latent_action
        if int(encoder_cfg.get("num_aux_views", 0) or 0):
            encoder_cfg = {**encoder_cfg, "num_aux_views": 2 * len(aux_keys)}
        out.update(
            build_encoder_slots(
                encoder_cfg,
                views,
                core_key=self._video_keys[0],
                aux_keys=aux_keys,
                camera_labels=[VIEW_PHRASE[k] for k in self._video_keys],
                episode_idx=episode_idx,
                start=offset,
                epoch=epoch,
                dataset_name="libero",
                keep_view_override=list(keep) if self._match_encoder_views else None,
            )
        )
        return out

    def _restamp_aligned_identity(self) -> None:
        self._domain_name = LIBERO_ALIGNED_DOMAIN
        self._domain_id = get_domain_id(LIBERO_ALIGNED_DOMAIN)
        self._aligned_stats_file = self._stats_file
        if hasattr(self, "_embodiment_type"):
            self._embodiment_type = LIBERO_ALIGNED_DOMAIN

    def _normalizer_path(self) -> Path:
        return getattr(self, "_aligned_stats_file", None) or _aligned_stats_path()

    def _resolve_stats_file(self, action_stats_path: str | None) -> Path:  # type: ignore[override]
        """Resolve ``action_stats_path`` when supplied, else the aligned-layout stats file."""
        if action_stats_path:
            p = Path(action_stats_path)
            if not p.is_absolute() and not p.is_file():
                p = normalizer_stats_dir() / p.name
            if not p.is_file():
                raise FileNotFoundError(
                    f"action_stats_path not found: {action_stats_path!r}"
                )
            return p
        return _aligned_stats_path()

    def load_action_stats(self) -> dict[str, torch.Tensor]:  # type: ignore[override]
        """The fitted aligned-layout stats, resolved per instance."""
        return {
            key: torch.from_numpy(value).float()
            for key, value in _load_action_stats_file(
                str(self._aligned_stats_file)
            ).items()
        }

    def _load_norm_stats(self) -> dict[str, torch.Tensor]:
        """The fitted aligned-layout stats."""
        if self._norm_stats is None:
            self._norm_stats = self.load_action_stats()
        return self._norm_stats

    @property
    def action_dim(self) -> int:
        return LIBERO_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*libero_aligned_components())

    def _read_state_column(self) -> np.ndarray:
        """``[N, 8]`` ``observation.state``, in the parent's global frame order."""
        index_parts: list[np.ndarray] = []
        state_parts: list[np.ndarray] = []
        for path in sorted((self._root / "data").glob("chunk-*/file-*.parquet")):
            table = pq.read_table(path, columns=[_INDEX_FEATURE, _STATE_FEATURE])
            index_parts.append(table[_INDEX_FEATURE].to_numpy())
            state_parts.append(
                np.asarray(table[_STATE_FEATURE].to_pylist(), dtype=np.float64)
            )
        if not index_parts:
            raise FileNotFoundError(
                f"No data parquet found under {self._root / 'data'}."
            )
        order = np.argsort(np.concatenate(index_parts).astype(np.int64), kind="stable")
        state = np.concatenate(state_parts, axis=0)[order]
        if state.shape != (len(self._row_action), 8):
            raise RuntimeError(
                f"observation.state is {state.shape} but the parent indexed "
                f"{len(self._row_action)} action rows. The two passes disagree about the row set."
            )
        return state

    def _assign_scenes(self) -> np.ndarray:
        """``[n_kept_episodes]`` scene id, aligned with ``self._ep_vals``."""
        _, all_starts = np.unique(self._row_episode, return_index=True)
        first_pos = self._row_state[all_starts, 0:3]
        first_task = self._row_task[all_starts]

        scene_of_task: dict[int, int] = {}
        worst = (np.inf, -1)
        for task in np.unique(first_task):
            rows = first_pos[first_task == task]
            scene, margin = libero_scene_of_home(np.median(rows, axis=0))
            if margin < _SCENE_MARGIN_FLOOR_M:
                raise ValueError(
                    f"task_index {int(task)} of {self._root} could not be assigned a LIBERO "
                    f"scene: its median episode-start grip site is {np.median(rows, axis=0)} "
                    f"(world), whose two nearest scene homes differ by only {margin:.4f} m "
                    f"(floor {_SCENE_MARGIN_FLOOR_M} m). A wrong scene is a 9-15 cm frame error "
                    "on every frame of the task, so this refuses rather than guesses."
                )
            scene_of_task[int(task)] = scene
            worst = min(worst, (margin, int(task)))

        ep_scene = np.array(
            [scene_of_task[int(t)] for t in self._row_task[self._ep_starts]],
            dtype=np.int64,
        )
        logger.info(
            "LIBERO aligned: %d task(s) -> scenes %s; worst classification margin %.4f m on "
            "task_index %d",
            len(scene_of_task),
            np.bincount(
                list(scene_of_task.values()), minlength=len(SCENE_BASE_POS_WORLD)
            ).tolist(),
            worst[0],
            worst[1],
        )
        return ep_scene

    def _native_rows(self, start: int, ep_start: int, n_rows: int) -> np.ndarray:
        """``[n, 7]`` native rows, through :func:`libero_shift_native`, the rule the stats fit uses too."""
        return libero_shift_native(
            self._row_action,
            start,
            ep_start,
            n_rows,
            start_state=self._row_state[ep_start],
        )

    def _draw_views(self, episode_idx: int, offset: int) -> tuple[bool, ...]:
        """Which of this sample's cameras survive, keyed on ``(episode, window start, epoch)``."""
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            choose_view_subset,
        )

        return choose_view_subset(
            self._view_policy,
            len(self._video_keys),
            episode_idx=int(episode_idx),
            start=int(offset),
            epoch=int(getattr(self, "_dp_epoch_hint", 0)),
            p_single=self._p_single_view,
        )

    def _index_window(self, idx: int) -> tuple[int, int, int]:
        """flat index -> ``(kept-episode position, episode first row, window first row)``."""
        idx = int(idx)
        n = len(self)
        if idx < 0:
            idx += n
        if not 0 <= idx < n:
            raise IndexError(f"index {idx} out of range for {n} windows")
        ep = int(np.searchsorted(self._valid_cum, idx, side="right"))
        prev = int(self._valid_cum[ep - 1]) if ep > 0 else 0
        ep_start = int(self._ep_starts[ep])
        return ep, ep_start, ep_start + (idx - prev) * self._sample_stride

    def _window_action(
        self, ep: int, ep_start: int, start: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(action [T, 56], action_valid [T, 56])`` for one window, before any clip truncation."""
        stop = start + self._chunk_length + 1
        return libero_aligned_action_and_valid(
            self._row_state[start:stop],
            self._native_rows(start, ep_start, self._chunk_length + 1),
            scene=int(self._ep_scene[ep]),
            anchor_state=self._row_state[ep_start],
            episode_start=start == ep_start,
        )

    def action_window(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Sample ``idx``'s full action window and mask, no video decoded."""
        return self._window_action(*self._index_window(idx))

    def _build_item(self, idx: int) -> dict[str, Any]:
        """One Case B sample."""
        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            truncate_to_clip,
        )

        mode = self._choose_mode()
        ep, ep_start, start = self._index_window(idx)
        episode_index = int(self._ep_vals[ep])
        episode = self._episodes[episode_index]

        n_rows = self._chunk_length + 1
        stop = start + n_rows
        timestamps = [float(self._row_timestamp[j]) for j in range(start, stop)]
        frames_by_view = self._decode_views(episode, timestamps)

        action_np, valid = self._window_action(ep, ep_start, start)
        action = torch.from_numpy(action_np)
        _t_clip, frames_by_view, action = truncate_to_clip(
            self._latent_action,
            frames_by_view,
            action,
            episode_index,
            start - ep_start,
            int(getattr(self, "_dp_epoch_hint", 0)),
        )
        self._pending_valid = valid[: action.shape[0]]

        keep = self._draw_views(episode_index, start - ep_start)
        kept_keys = [k for k, on in zip(self._video_keys, keep) if on]
        video = self._combine_views(frames_by_view, kept_keys)

        task = self._tasks[int(self._row_task[start])]
        ai_caption = random.choice(
            [p.strip() for p in task.split(" | ") if p.strip()] or [task]
        )

        extras: dict[str, Any] = {}
        if self._camera_mode == "concat_view":
            extras["additional_view_description"] = layout_sentence_for(kept_keys)
        extras.update(
            self._encoder_extras(
                frames_by_view,
                keep,
                episode_index,
                start - ep_start,
            )
        )
        result = self._build_result(
            mode=mode,
            video=video,
            action=action,
            ai_caption=ai_caption,
            **extras,
        )
        result["viewpoint"] = (
            "concat_view" if len(kept_keys) > 1 else _SINGLE_VIEWPOINT[kept_keys[0]]
        )
        return result

    def _build_result(
        self,
        *,
        mode: str,
        video: torch.Tensor,
        action: torch.Tensor,
        ai_caption: str,
        **extras: Any,
    ) -> dict[str, Any]:
        """Attach the ``[T, 56]`` mask built alongside this sample's action."""
        valid = self._pending_valid
        self._pending_valid = None
        if valid is None:
            raise RuntimeError(
                "no action_valid stashed for this sample. `_build_result` was reached without a "
                "preceding action build; emitting an all-ones default would unmask this member's "
                "blank left arm and its absent joint blocks."
            )
        if valid.shape != tuple(action.shape):
            raise RuntimeError(
                f"stashed action_valid is {valid.shape}, action is {tuple(action.shape)}"
            )
        extras.setdefault("action_valid", torch.from_numpy(valid).clone())
        return super()._build_result(
            mode=mode, video=video, action=action, ai_caption=ai_caption, **extras
        )


__all__ = [
    "check_libero_aligned_registration",
    "HOME_GRIP_SITE_IN_BASE_M",
    "JAW_WIDTH_OPEN_M",
    "libero_aligned_pose",
    "libero_aligned_components",
    "libero_jaw_closure",
    "libero_episode_start_command",
    "libero_scene_of_home",
    "libero_shift_native",
    "libero_aligned_action_and_valid",
    "LIBERO_ACTION_DIM",
    "LIBERO_ALIGNED_DOMAIN",
    "LIBERO_NATIVE_DIM",
    "LIBEROAlignedDataset",
    "SCENE_BASE_POS_WORLD",
    "scene_home_positions_world",
]
