# Copyright (c) Meta Platforms, Inc. and affiliates.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""RoboCasa365 LeRobot dataset (PandaOmron mobile manipulator).

Each window's action is the commanded end-effector delta (position + rot6d), gripper, planar base
motion (x, y, cos/sin yaw) and the control mode, one row per observation frame; row 0 is the
measured state mapped onto the command's scale.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from cosmos_framework.data.generator.action.action_normalization import (
    load_action_stats as _load_action_stats_file,
    normalizer_stats_dir,
)
from cosmos_framework.data.generator.action.action_spec import (
    ActionSpec,
    build_action_spec,
    Gripper,
    Joint,
    Pos,
    Rot,
)
from cosmos_framework.data.generator.action.datasets.base_dataset import (
    ActionBaseDataset,
)
from cosmos_framework.data.generator.action.latent_action_prompt import as_plain_dict
from cosmos_framework.data.generator.action.latent_action_slots import (
    build_encoder_slots,
    choose_present_slots,
)
from cosmos_framework.data.generator.action.pose_utils import convert_rotation
from cosmos_framework.utils import log

_JAW_SHUT_M = 0.0010
_JAW_OPEN_M = 0.0813


def _jaw_to_command_scale(width: torch.Tensor) -> torch.Tensor:
    """Measured jaw opening -> the command's own +-1 scale."""
    span = _JAW_OPEN_M - _JAW_SHUT_M
    return torch.clamp(1.0 - 2.0 * (width - _JAW_SHUT_M) / span, -1.0, 1.0)


CameraMode = Literal[
    "agentview_left", "agentview_right", "eye_in_hand", "concat_view", "wrist_top"
]

_LEFT_FEATURE = "observation.images.robot0_agentview_left"
_RIGHT_FEATURE = "observation.images.robot0_agentview_right"
_WRIST_FEATURE = "observation.images.robot0_eye_in_hand"
_ACTION_FEATURE = "action"

CAMERA_DESCRIPTION_STYLES = ("accurate",)

_VIEWPOINT_BY_CAMERA: dict[str, str] = {
    "agentview_left": "ego_view",
    "agentview_right": "ego_view",
    "eye_in_hand": "wrist_view",
    "concat_view": "concat_view",
    "wrist_top": "concat_view",
}

_VIDEO_KEYS_BY_CAMERA: dict[str, list[str]] = {
    "agentview_left": [_LEFT_FEATURE],
    "agentview_right": [_RIGHT_FEATURE],
    "eye_in_hand": [_WRIST_FEATURE],
    "concat_view": [_LEFT_FEATURE, _RIGHT_FEATURE, _WRIST_FEATURE],
    "wrist_top": [_WRIST_FEATURE, _LEFT_FEATURE, _RIGHT_FEATURE],
}

_ALL_VIDEO_FEATURES: tuple[str, ...] = (_LEFT_FEATURE, _RIGHT_FEATURE, _WRIST_FEATURE)

ALL_CAMERA_MODES: tuple[str, ...] = (
    "agentview_left",
    "agentview_right",
    "eye_in_hand",
    "concat_view",
    "wrist_top",
)

_CONCAT_CAMERA_NAMES_ACCURATE = (
    "robot-mounted left-facing camera",
    "robot-mounted right-facing camera",
    "wrist-mounted camera",
)
_CONCAT_LAYOUT_SENTENCE_ACCURATE = (
    "All views are mounted on the robot and look outward at the workspace. They are concatenated "
    "horizontally from left to right as: "
    + ", ".join(_CONCAT_CAMERA_NAMES_ACCURATE)
    + "."
)

_WRIST_TOP_LAYOUT_SENTENCE_ACCURATE = (
    "All views are mounted on the robot and look outward at the workspace. The top two-thirds "
    "shows the wrist-mounted camera; the bottom left shows the robot-mounted left-facing camera "
    "and the bottom right shows the robot-mounted right-facing camera."
)

_SINGLE_VIEW_SENTENCE_ACCURATE: dict[str, str] = {
    "agentview_left": (
        "This view comes from the left-facing camera, which is mounted on the robot and looks "
        "outward at the workspace."
    ),
    "agentview_right": (
        "This view comes from the right-facing camera, which is mounted on the robot and looks "
        "outward at the workspace."
    ),
}


def viewpoint_map_for(style: str) -> dict[str, str]:
    """camera_mode -> viewpoint label, for one description style."""
    if style not in CAMERA_DESCRIPTION_STYLES:
        raise ValueError(
            f"camera_description must be one of {CAMERA_DESCRIPTION_STYLES}, got {style!r}"
        )
    return _VIEWPOINT_BY_CAMERA


def layout_sentence_for(camera_mode: str, style: str) -> str | None:
    """The extra sentence naming which camera(s) this sample shows, or None if there is nothing left to say."""
    if style not in CAMERA_DESCRIPTION_STYLES:
        raise ValueError(
            f"camera_description must be one of {CAMERA_DESCRIPTION_STYLES}, got {style!r}"
        )
    if camera_mode == "concat_view":
        return _CONCAT_LAYOUT_SENTENCE_ACCURATE
    if camera_mode == "wrist_top":
        return _WRIST_TOP_LAYOUT_SENTENCE_ACCURATE
    return _SINGLE_VIEW_SENTENCE_ACCURATE.get(camera_mode)


def resolve_camera_pool(
    camera_mode: str,
    camera_modes: Sequence[str] | None,
    *,
    needs_all_views: bool,
) -> tuple[str, tuple[str, ...], bool, list[str]]:
    """Settle what the decoder may be asked for, and what therefore has to be decoded."""
    if camera_mode not in _VIEWPOINT_BY_CAMERA:
        raise ValueError(
            f"camera_mode must be one of {sorted(_VIEWPOINT_BY_CAMERA)}, got {camera_mode!r}"
        )
    if isinstance(camera_modes, str):
        raise TypeError(
            "camera_modes must be a sequence of mode names, not a single string; "
            f"pass [{camera_modes!r}] (or leave it None to use camera_mode)."
        )
    pool = tuple(camera_modes) if camera_modes is not None else (camera_mode,)
    if not pool:
        raise ValueError("camera_modes must be non-empty when given")
    for m in pool:
        if m not in _VIEWPOINT_BY_CAMERA:
            raise ValueError(
                f"camera_modes entries must be one of {sorted(_VIEWPOINT_BY_CAMERA)}, got {m!r}"
            )
    randomize = len(set(pool)) > 1
    if camera_modes is not None:
        camera_mode = pool[0]
    needed = {k for m in pool for k in _VIDEO_KEYS_BY_CAMERA[m]}
    if needs_all_views:
        needed |= set(_ALL_VIDEO_FEATURES)
    return camera_mode, pool, randomize, [k for k in _ALL_VIDEO_FEATURES if k in needed]


_S_EEF_POS = slice(0, 3)
_S_EEF_QUAT = slice(3, 7)
_S_BASE_POS = slice(7, 10)
_S_BASE_QUAT = slice(10, 14)
_S_GRIP = slice(14, 16)
_STATE_FEATURE = "observation.state"

_POS = slice(0, 3)
_ROT = slice(3, 6)

_CANONICAL_DEAD_ACTION = (10,)
_CANONICAL_DEAD_STATE = (10, 11)


_GRIPPER = slice(6, 7)
_BASE_MOTION = slice(7, 10)

_STATS_STEM = "robocasa365_lerobot_stats"
_BUNDLED_STATS_DIR = (
    Path(__file__).resolve().parent.parent / "stats_fit" / "bundled"
)


def _resolve_robocasa_stats_path(filename: str) -> Path:
    """Resolve ``filename`` in ``LAXE_ACTION_STATS_DIR``, falling back to ``stats_fit/bundled``."""
    primary = normalizer_stats_dir() / filename
    if primary.is_file():
        return primary
    bundled = _BUNDLED_STATS_DIR / filename
    if bundled.is_file():
        return bundled
    return primary


class RoboCasa365LeRobotDataset(ActionBaseDataset):
    """RoboCasa365 mobile-manipulation dataset."""

    def __init__(
        self,
        root: str,
        fps: float = 20.0,
        chunk_length: int = 16,
        mode: str = "wam",
        camera_mode: CameraMode = "concat_view",
        camera_modes: Sequence[str] | None = None,
        camera_description: str = "accurate",
        image_size: int = 256,
        tolerance_s: float = 1e-4,
        action_normalization: str | None = "quantile",
        sample_stride: int = 1,
        latent_action: dict | None = None,
    ) -> None:
        self._latent_action = as_plain_dict(latent_action)
        camera_mode, self._camera_modes, self._randomize_views, self._decode_keys = (
            resolve_camera_pool(
                camera_mode,
                camera_modes,
                needs_all_views=self._latent_action is not None,
            )
        )
        if int(sample_stride) != 1:
            raise ValueError(
                f"sample_stride={sample_stride} is not honoured by this dataset: it "
                "overrides __len__ and _build_item and indexes the compact index directly, "
                "so the stride would be silently ignored."
            )
        self._camera_mode = camera_mode
        if camera_description not in CAMERA_DESCRIPTION_STYLES:
            raise ValueError(
                f"camera_description must be one of {CAMERA_DESCRIPTION_STYLES}, got "
                f"{camera_description!r}"
            )
        self._camera_description = camera_description
        self._image_size = int(image_size)
        if self._latent_action is not None and not self._randomize_views:
            if camera_mode != "wrist_top":
                raise ValueError(
                    f"latent_action requires camera_mode='wrist_top', got {camera_mode!r}. "
                    "To vary the DECODER's view on purpose, pass camera_modes=[...] instead."
                )
        super().__init__(
            root=root,
            domain_name="robocasa365_lerobot",
            fps=fps,
            chunk_length=chunk_length,
            mode=mode,
            pose_convention="backward_framewise",
            tolerance_s=tolerance_s,
            viewpoint=viewpoint_map_for(camera_description)[camera_mode],
            action_normalization=action_normalization,
            sample_stride=sample_stride,
        )
        self._video_keys = _VIDEO_KEYS_BY_CAMERA[camera_mode]

        index_parts, episode_parts, task_parts, ts_parts, action_parts = (
            [],
            [],
            [],
            [],
            [],
        )
        self._state_q = None
        state_parts: list[np.ndarray] = []
        for path in sorted((self._root / "data").glob("chunk-*/file-*.parquet")):
            table = pq.read_table(
                path,
                columns=[
                    "index",
                    "episode_index",
                    "task_index",
                    "timestamp",
                    _ACTION_FEATURE,
                    _STATE_FEATURE,
                ],
            )
            state_parts.append(
                np.asarray(table[_STATE_FEATURE].to_pylist(), dtype=np.float32)
            )
            index_parts.append(table["index"].to_numpy())
            episode_parts.append(table["episode_index"].to_numpy())
            task_parts.append(table["task_index"].to_numpy())
            ts_parts.append(table["timestamp"].to_numpy())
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
        self._row_timestamp = np.concatenate(ts_parts).astype(np.float64)[order]
        self._row_action = np.concatenate(action_parts, axis=0).astype(np.float32)[
            order
        ]
        self._row_state = np.concatenate(state_parts, axis=0).astype(np.float32)[order]

        def _check_dead(arr, chans, what):
            if arr is None or arr.ndim != 2:
                return
            for c in chans:
                if c < arr.shape[1] and float(np.abs(arr[:, c]).max()) > 1e-6:
                    raise ValueError(
                        f"{self._root}: {what} channel {c} should be identically zero for this "
                        f"embodiment but reaches {float(np.abs(arr[:, c]).max()):.4f}; the "
                        "columns are not in the expected (arm first) order."
                    )

        _check_dead(self._row_action, _CANONICAL_DEAD_ACTION, _ACTION_FEATURE)
        _check_dead(self._row_state, _CANONICAL_DEAD_STATE, _STATE_FEATURE)

        assert np.all(np.diff(self._row_episode) >= 0), (
            "episode_index not contiguous after sorting by frame index"
        )
        ep_vals, ep_starts, ep_counts = np.unique(
            self._row_episode, return_index=True, return_counts=True
        )
        self._ep_vals = ep_vals.astype(np.int64)
        self._ep_starts = ep_starts.astype(np.int64)

        self._valid_cum = np.cumsum(
            np.maximum(0, ep_counts.astype(np.int64) - self._chunk_length)
        ).astype(np.int64)
        _cam = (
            f"camera_modes={list(self._camera_modes)!r}"
            if self._randomize_views
            else f"camera_mode={camera_mode!r}"
        )
        log.info(
            f"Loaded RoboCasa365 root={self._root} {_cam} fps={self._fps} "
            f"episodes={len(self._ep_vals)} valid_indices={int(self._valid_cum[-1]) if self._valid_cum.size else 0}"
        )

    def __len__(self) -> int:
        return int(self._valid_cum[-1]) if self._valid_cum.size else 0

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """Per-episode ``(start, length)`` flat-index blocks for ``ActionIterableShuffleDataset``."""
        blocks: list[tuple[int, int]] = []
        prev = 0
        for c in np.asarray(self._valid_cum).tolist():
            c = int(c)
            if c > prev:
                blocks.append((prev, c - prev))
            prev = c
        return blocks

    @property
    def action_dim(self) -> int:
        return 15

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(
            Pos(),
            Rot("rot6d"),
            Gripper(),
            Joint(n=2, label="base", prefix=""),
            Joint(n=2, label="yaw", prefix="base"),
            Joint(n=1, label="mode", prefix="ctrl"),
        )

    @classmethod
    def _stats_path(cls) -> Path:
        return _resolve_robocasa_stats_path(f"{_STATS_STEM}.json")

    def load_action_stats(self):  # type: ignore[override]
        """Stats of the command representation."""
        return self._stats_for_space("relative_cond")

    def _norm_stats_path(self, space: str):
        """The quantile stats file of one representation: ``absolute`` (the state) or ``relative_cond``."""
        suffix = "_relcond" if space == "relative_cond" else ""
        filename = f"{_STATS_STEM}{suffix}.json"
        path = _resolve_robocasa_stats_path(filename)
        if not path.is_file():
            raise FileNotFoundError(
                f"RoboCasa365 needs the {space!r} quantile stats at {path} (also checked "
                f"{_BUNDLED_STATS_DIR / filename}; q01/q99 of the 15-channel representation). "
                "`python -m cosmos_framework.data.generator.action.stats_fit` copies them into "
                "its --out directory when it fits robocasa365."
            )
        return path

    def _stats_for_space(self, space: str) -> dict[str, torch.Tensor]:
        """Stats for one representation, resolved per instance (never on the class)."""
        path = self._norm_stats_path(space)
        return {
            key: torch.from_numpy(value).float()
            for key, value in _load_action_stats_file(str(path)).items()
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if getattr(self, "_strict_no_resampling", False):
            return self._build_item(int(idx))
        n = len(self)
        last_err: Exception | None = None
        signatures: set[str] = set()
        for _attempt in range(8):
            try:
                return self._build_item(idx)
            except Exception as e:  # noqa: BLE001
                last_err = e
                signatures.add(f"{type(e).__name__}: {e}")
                log.warning(
                    f"RoboCasa365: sample idx={idx} failed ({type(e).__name__}: {e}); resampling"
                )
                if n > 0:
                    idx = random.randint(0, n - 1)
        if len(signatures) == 1:
            raise RuntimeError(
                "RoboCasa365: the SAME error occurred on 8 independently drawn samples, so this "
                "is a code or config defect, not undecodable data. Fix the error below rather "
                f"than the dataset: {last_err}"
            ) from last_err
        raise RuntimeError(
            f"RoboCasa365: failed to load a sample after 8 resamples; last error: {last_err}"
        ) from last_err

    def _instruction_for(self, ep: int, start: int) -> str:
        """The prompt text for one sample."""
        return self._tasks[int(self._row_task[start])]

    def _index_window(self, idx: int) -> tuple[int, int]:
        """flat index -> ``(kept-episode position, window first row)``, as ``_build_item`` reads it."""
        idx = int(idx)
        ep = int(np.searchsorted(self._valid_cum, idx, side="right"))
        prev = int(self._valid_cum[ep - 1]) if ep > 0 else 0
        return ep, int(self._ep_starts[ep]) + (idx - prev)

    def _build_item(self, idx: int) -> dict[str, Any]:
        mode = self._choose_mode()
        ep, start = self._index_window(idx)
        episode = self._episodes[int(self._ep_vals[ep])]

        stop = start + self._chunk_length + 1
        timestamps = [float(self._row_timestamp[j]) for j in range(start, stop)]
        cam = (
            self._choose_camera_mode(ep, start)
            if self._randomize_views
            else self._camera_mode
        )
        video, frames_by_view = self._load_video_and_views(episode, timestamps, cam)
        action = self._build_action_for_window(start)

        from cosmos_framework.data.generator.action.latent_action_slots import (  # noqa: PLC0415
            truncate_to_clip,
        )

        _t_clip, frames_by_view, action = truncate_to_clip(
            self._latent_action,
            frames_by_view,
            action,
            ep,
            start,
            int(getattr(self, "_dp_epoch_hint", 0)),
        )
        if _t_clip < int(video.shape[0]):
            video = video[:_t_clip]

        task = self._instruction_for(ep, start)
        ai_caption = random.choice(
            [part.strip() for part in task.split(" | ") if part.strip()] or [task]
        )

        extras: dict[str, Any] = {}
        layout = layout_sentence_for(cam, self._camera_description)
        if layout is not None:
            extras["additional_view_description"] = layout
        if cam not in ("concat_view", "wrist_top"):
            _cam_sentence = _SINGLE_VIEW_SENTENCE_ACCURATE.get(cam) or (
                "This view comes from the wrist-mounted camera."
                if cam == "eye_in_hand"
                else None
            )
            extras.pop("additional_view_description", None)
            extras["view_framing_override"] = "This video is a single camera view." + (
                f" {_cam_sentence}" if _cam_sentence else ""
            )
        if self._latent_action is not None:
            present = self._choose_latent_action_present(ep, start)
            extras["latent_action_present"] = torch.tensor(present, dtype=torch.bool)
            extras.update(self._build_encoder_slots(frames_by_view, ep, start))
        result = self._build_result(
            mode=mode, video=video, action=action, ai_caption=ai_caption, **extras
        )
        if self._randomize_views:
            result["viewpoint"] = viewpoint_map_for(self._camera_description)[cam]
        return result

    def _choose_camera_mode(self, episode_idx: int, start: int) -> str:
        """Draw THIS sample's decoder view from the pool."""
        epoch = int(getattr(self, "_dp_epoch_hint", 0))
        rng = random.Random((int(episode_idx), int(start), epoch, 0xCA13A).__hash__())
        return self._camera_modes[rng.randrange(len(self._camera_modes))]

    def _choose_latent_action_present(self, episode_idx: int, start: int) -> bool:
        """Does THIS sample carry a latent action?"""
        return choose_present_slots(
            self._latent_action,
            episode_idx,
            start,
            int(getattr(self, "_dp_epoch_hint", 0)),
        )

    def _build_encoder_slots(
        self, frames_by_view: dict[str, torch.Tensor], episode_idx: int, start: int
    ) -> dict[str, Any]:
        """Frames for the paired encoder's prompt slots, plus which of them survived dropout."""
        return build_encoder_slots(
            self._latent_action,
            frames_by_view,
            core_key=_WRIST_FEATURE,
            aux_keys=(_LEFT_FEATURE, _RIGHT_FEATURE),
            camera_labels=self._encoder_camera_labels(),
            episode_idx=episode_idx,
            start=start,
            epoch=int(getattr(self, "_dp_epoch_hint", 0)),
            dataset_name="RoboCasa365",
        )

    def _encoder_camera_labels(self) -> list[str]:
        """Prompt names for the encoder's cameras: core first, then the auxiliaries in slot order."""
        return [
            "Wrist-mounted camera",
            "Robot-mounted left-facing camera",
            "Robot-mounted right-facing camera",
        ]

    def _build_action_for_window(self, start: int) -> torch.Tensor:
        """``[chunk_length + 1, 15]`` for the window at ``start``.

        Row ``k`` holds the command issued at frame ``start + k - 1`` (at an episode's first frame
        the first command is repeated); row 0 is then replaced by the measured state mapped onto
        the command's scale (``_state_row``).
        """
        at_ep_start = bool(np.isin(start, self._ep_starts))
        lo = start if at_ep_start else start - 1
        win = self._row_action[lo : lo + self._chunk_length + 1]
        if at_ep_start:
            win = np.concatenate([win[:1], win[:-1]], axis=0)
        out = self._build_frame_wise_action(win)
        yaw_cmd = out[:, 12]
        out = torch.cat(
            [
                out[:, 0:12],
                torch.cos(yaw_cmd).unsqueeze(-1),
                torch.sin(yaw_cmd).unsqueeze(-1),
            ],
            dim=-1,
        )
        mode = torch.from_numpy(np.ascontiguousarray(win[:, 11])).float().reshape(-1, 1)
        out = torch.cat([out, mode], dim=-1)
        at0 = bool(np.isin(start, self._ep_starts))
        pm = float(self._row_action[start if at0 else start - 1, 11])
        out[0] = self._state_row(start, pm)
        return out

    def _state_row(self, start: int, prev_mode: float = 0.0) -> torch.Tensor:
        """The conditioning row: the measured state, mapped onto the command's scale."""
        st = torch.from_numpy(np.ascontiguousarray(self._row_state[start])).float()
        rot6d = convert_rotation(
            convert_rotation(
                st[_S_EEF_QUAT].unsqueeze(0),
                input_format="quat_xyzw",
                output_format="matrix",
            ),
            input_format="matrix",
            output_format="rot6d",
        )[0]
        jaw = _jaw_to_command_scale(st[_S_GRIP][0] - st[_S_GRIP][1]).reshape(1)
        yaw = 2.0 * torch.atan2(st[12], st[13])
        row = torch.cat(
            [
                st[_S_EEF_POS],
                rot6d,
                jaw,
                st[7:9],
                torch.cos(yaw).reshape(1),
                torch.sin(yaw).reshape(1),
                torch.tensor([prev_mode], dtype=torch.float32),
            ]
        )
        return self._premap_state_row(row)

    def _premap_state_row(self, row: torch.Tensor) -> torch.Tensor:
        """state -> [-1,1] by state quantiles -> back through the command quantiles."""
        if self._state_q is None:
            import json as _json

            with open(self._norm_stats_path("absolute")) as fh:
                sj = _json.load(fh)
            _cmd_path = self._norm_stats_path("relative_cond")
            with open(_cmd_path) as fh:
                cj = _json.load(fh)
            self._state_q = (
                torch.tensor(sj["q01"], dtype=torch.float32),
                torch.tensor(sj["q99"], dtype=torch.float32),
                torch.tensor(cj["q01"], dtype=torch.float32),
                torch.tensor(cj["q99"], dtype=torch.float32),
            )
        sq01, sq99, cq01, cq99 = self._state_q
        unit = 2.0 * (row - sq01) / (sq99 - sq01).clamp(min=1e-8) - 1.0
        return cq01 + (unit + 1.0) * 0.5 * (cq99 - cq01)

    def _build_frame_wise_action(self, raw_np: np.ndarray) -> torch.Tensor:
        """Raw ``action`` rows -> the trained vector."""
        raw = torch.from_numpy(np.ascontiguousarray(raw_np)).float()
        translation = raw[:, _POS]
        rotation_matrix = convert_rotation(
            raw[:, _ROT], input_format="axisangle", output_format="matrix"
        )
        rotation = convert_rotation(
            rotation_matrix, input_format="matrix", output_format="rot6d"
        )
        parts = [translation, rotation, raw[:, _GRIPPER], raw[:, _BASE_MOTION]]
        return torch.cat(parts, dim=-1)

    def _load_video_and_views(
        self,
        episode: dict[str, Any],
        timestamps: list[float],
        camera_mode: str | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Composite plus the per-view frames it was built from."""
        from lerobot.datasets.video_utils import decode_video_frames

        cam = self._camera_mode if camera_mode is None else camera_mode
        frames_by_view: dict[str, torch.Tensor] = {}
        for key in self._decode_keys:
            from_ts = float(episode.get(f"videos/{key}/from_timestamp", 0.0))
            frames = decode_video_frames(
                self._video_path(episode, key),
                [from_ts + ts for ts in timestamps],
                self._tolerance_s,
            )
            frames_by_view[key] = self._resize(frames)
        stitch = _VIDEO_KEYS_BY_CAMERA[cam]
        if cam == "concat_view":
            return (
                torch.cat([frames_by_view[k] for k in stitch], dim=-1),
                frames_by_view,
            )
        if cam == "wrist_top":
            wrist = frames_by_view[_WRIST_FEATURE]
            half = self._image_size // 2
            small = [
                F.interpolate(
                    frames_by_view[k],
                    size=(half, half),
                    mode="bilinear",
                    align_corners=False,
                )
                for k in (_LEFT_FEATURE, _RIGHT_FEATURE)
            ]
            bottom = torch.cat(small, dim=-1)
            return torch.cat([wrist, bottom], dim=-2), frames_by_view
        return frames_by_view[stitch[0]], frames_by_view

    def _resize(self, frames: torch.Tensor) -> torch.Tensor:
        if (
            frames.shape[-1] == self._image_size
            and frames.shape[-2] == self._image_size
        ):
            return frames
        return F.interpolate(
            frames,
            size=(self._image_size, self._image_size),
            mode="bilinear",
            align_corners=False,
        )
