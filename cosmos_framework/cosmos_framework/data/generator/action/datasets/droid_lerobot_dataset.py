# Copyright (c) Meta Platforms, Inc. and affiliates.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import os
import random
from typing import Any

import torch
import torch.nn.functional as F
from cosmos_framework.data.generator.action.datasets.cosmos3_action_lerobot import (
    ActionNormalization,
    ActionSpec,
    BaseActionLeRobotDataset,
    build_action_spec,
    Gripper,
    Joint,
)
from cosmos_framework.data.generator.action.latent_action_prompt import as_plain_dict
from cosmos_framework.data.generator.action.latent_action_slots import (
    build_encoder_slots,
    choose_present_slots,
    truncate_to_clip,
)
from cosmos_framework.data.generator.action.viewpoint_utils import Viewpoint

# The DROID LeRobot export: a success and a failure dataset, three cameras, and per-frame
# cartesian / joint / gripper state and commands.
LEROBOT_ROOTS: tuple[str, ...] = ("success", "failure")

IMAGE_FEATURES: dict[str, str] = {
    "wrist": "observation.image.wrist_image_left",
    "left": "observation.image.exterior_image_1_left",
    "right": "observation.image.exterior_image_2_left",
}
STATE_FEATURE = "observation.state.cartesian_position"
ACTION_FEATURE = "action.gripper_position"
_JOINT_ACTION_FEATURE = "action.joint_position"
_JOINT_STATE_FEATURE = "observation.state.joint_positions"
_GRIPPER_STATE_FEATURE = "observation.state.gripper_position"

_ENCODER_CAMERA_LABELS: tuple[str, ...] = (
    "Wrist-mounted camera",
    "Left third-person camera",
    "Right third-person camera",
)


class DROIDLeRobotDataset(BaseActionLeRobotDataset):
    """DROID windows: the 8D joint-position action and the wrist + exterior camera canvas.

    Each task string may hold several annotations separated by `` | ``; one is drawn per sample.
    The gripper column is ``1 - action.gripper_position`` (0 = closed in the export).
    """

    EMBODIMENT_TYPE: str = "droid_lerobot"

    def __init__(
        self,
        root: str,
        fps: float = 15.0,
        chunk_length: int = 16,
        split_seed: int = 42,
        split_val_ratio: float = 0.03,
        split: str = "train",
        mode: str = "wam",
        action_normalization: ActionNormalization | None = None,
        tolerance_s=2e-4,
        viewpoint: Viewpoint = "concat_view",
        use_success_only: bool = False,
        view_size: tuple[int, int] | None = None,
        latent_action: dict | None = None,
        sample_stride: int = 1,
    ) -> None:
        """ """
        if viewpoint != "concat_view":
            raise ValueError(
                f"{type(self).__name__} composes the wrist and both exterior cameras; viewpoint "
                f"must be 'concat_view', got {viewpoint!r}."
            )
        super().__init__(
            sample_stride=sample_stride,
            fps=fps,
            chunk_length=chunk_length,
            split_seed=split_seed,
            split_val_ratio=split_val_ratio,
            split=split,
            mode=mode,
            embodiment_type=self.EMBODIMENT_TYPE,
            viewpoint=viewpoint,
            pose_convention="backward_framewise",
            rotation_format="rot6d",
            action_normalization=action_normalization,
            tolerance_s=tolerance_s,
        )
        self._latent_action = as_plain_dict(latent_action)
        self._last_views_by_key: dict[str, torch.Tensor] | None = None
        self._view_size: tuple[int, int] | None = (
            (int(view_size[0]), int(view_size[1])) if view_size else None
        )
        self._image_features = IMAGE_FEATURES
        self._state_features = STATE_FEATURE
        self._action_features = ACTION_FEATURE

        lerobot_roots = (
            [x for x in LEROBOT_ROOTS if x == "success"]
            if use_success_only
            else list(LEROBOT_ROOTS)
        )
        self._all_shard_roots = [os.path.join(root, x) for x in lerobot_roots]

        observation_ts = [i * self._dt for i in range(0, self._chunk_length + 1)]
        action_ts = [i * self._dt for i in range(0, self._chunk_length)]
        self._delta_timestamps: dict[str, list[float]] = {
            self._state_features: observation_ts,
            self._action_features: action_ts,
            self._image_features["wrist"]: observation_ts,
            self._image_features["left"]: observation_ts,
            self._image_features["right"]: observation_ts,
            _JOINT_ACTION_FEATURE: action_ts,
            _JOINT_STATE_FEATURE: observation_ts,
            _GRIPPER_STATE_FEATURE: observation_ts,
        }

        # The flat index is built at construction: ActionIterableShuffleDataset strides over
        # episode blocks and needs the full index in every worker. Only metadata is read here
        # (info.json, episodes and tasks parquets); the per-shard LeRobot datasets load lazily
        # behind the LRU in _get_dataset.
        self._register_sources()

    def _compose_multi_view(self, sample: dict[str, Any]) -> torch.Tensor:
        """Compose wrist, left, and right views into a single frame.

        Layout (per frame):
            ┌──────────────┐
            │    wrist     │   (H, W)
            ├───────┬──────┤
            │ left  │ right│   (H/2, W/2) each
            └───────┴──────┘

        Left and right exterior cameras are downscaled by 2x so that they
        tile to the same width as the wrist view. The output height is 3H/2.

        Returns:
            Composited raw video tensor in ``(T,C,H_out,W)`` float format.
        """
        wrist = sample[self._image_features["wrist"]]  # [T,C,H,W]
        left = sample[self._image_features["left"]]  # [T,C,H_l,W_l]
        right = sample[self._image_features["right"]]  # [T,C,H_r,W_r]

        if self._view_size is not None:
            _vh, _vw = self._view_size
            if (int(wrist.shape[-2]), int(wrist.shape[-1])) != (_vh, _vw):
                wrist, left, right = (
                    F.interpolate(
                        v, size=(_vh, _vw), mode="bilinear", align_corners=False
                    )
                    for v in (wrist, left, right)
                )

        if (
            self._latent_action is not None
            or getattr(self, "_view_policy", "all") != "all"
        ):
            self._last_views_by_key = {
                self._image_features["wrist"]: wrist,
                self._image_features["left"]: left,
                self._image_features["right"]: right,
            }

        _, _, h_w, w_w = wrist.shape
        half_h, half_w = h_w // 2, w_w // 2

        left = F.interpolate(
            left, size=(half_h, half_w), mode="bilinear", align_corners=False
        )  # [T,C,H/2,W/2]
        right = F.interpolate(
            right, size=(half_h, half_w), mode="bilinear", align_corners=False
        )  # [T,C,H/2,W/2]
        bottom = torch.cat([left, right], dim=-1)  # [T,C,H/2,W]

        composite = torch.cat([wrist, bottom], dim=-2)  # [T,C,3H/2,W]
        return composite  # [T,C,3H/2,W]

    def _build_action_spec(self) -> ActionSpec:
        """DROID: 8D ``[Joint(7), Gripper]``."""
        return build_action_spec(Joint(n=7, label="joint"), Gripper())

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """ """
        mode, _, _, sample = self._fetch_sample(idx)

        tasks = sample["task"].split(" | ")
        ai_caption = random.choice(tasks)

        video = self._compose_multi_view(sample)

        extras: dict[str, Any] = {}

        # Row 0 is the measured state (joints + gripper), rows 1..T the commanded joints + gripper.
        gripper = sample[self._action_features][-self._chunk_length :].unsqueeze(-1)
        gripper = 1.0 - gripper
        action = torch.cat((sample[_JOINT_ACTION_FEATURE], gripper), dim=-1).float()
        initial_gripper = sample[_GRIPPER_STATE_FEATURE][
            -self._chunk_length - 1
        ].unsqueeze(-1)
        initial_gripper = 1.0 - initial_gripper
        initial_state = torch.cat(
            (
                sample[_JOINT_STATE_FEATURE][-self._chunk_length - 1],
                initial_gripper,
            ),
            dim=-1,
        ).float()
        action = torch.cat([initial_state.unsqueeze(0), action], dim=0)

        extras["additional_view_description"] = (
            "The top row is from the wrist-mounted camera. "
            "The bottom row contains two horizontally concatenated third-person perspective views of the scene from opposite sides, with the robot visible."
        )

        if self._latent_action is not None:
            extras.update(self._build_encoder_extras(int(idx)))
            _labels = list(extras.get("encoder_camera_labels") or [])
            _keep = getattr(self, "_view_keep", None)
            if _keep is not None and len(_keep) == len(_labels):
                _labels = [lab for lab, on in zip(_labels, _keep) if on]
            if len(_labels) == 1:
                _one = str(_labels[0])
                extras.pop("additional_view_description", None)
                extras["view_framing_override"] = (
                    f"This video is a single view from the {_one[0].lower()}{_one[1:]}."
                )

        _t_clip = getattr(self, "_t_clip_this_sample", None)
        if _t_clip is not None:
            if _t_clip < int(video.shape[0]):
                offset = len(action) - int(video.shape[0])
                video = video[:_t_clip]
                action = action[: max(1, _t_clip + offset)]
            self._t_clip_this_sample = None

        return self._build_result(
            mode=mode,
            video=video,
            action=action,
            ai_caption=ai_caption,
            **extras,
        )

    def _build_encoder_extras(self, idx: int) -> dict[str, Any]:
        """The encoder input keys the latent action encoder needs, for one sample."""
        _, _, episode_id, frame_offset = self._resolve_index(idx)
        epoch = int(getattr(self, "_dp_epoch_hint", 0))
        views = self._last_views_by_key
        if views is None:
            raise RuntimeError(
                "latent_action is enabled but no per-view frames were captured for this sample; "
                "the composite path did not run."
            )
        self._last_views_by_key = None

        self._t_clip_this_sample, views, _ = truncate_to_clip(
            self._latent_action, views, None, episode_id, frame_offset, epoch
        )
        extras: dict[str, Any] = {
            "latent_action_present": torch.tensor(
                choose_present_slots(
                    self._latent_action, episode_id, frame_offset, epoch
                ),
                dtype=torch.bool,
            )
        }
        extras.update(
            build_encoder_slots(
                self._latent_action,
                views,
                core_key=self._image_features["wrist"],
                aux_keys=(
                    self._image_features["left"],
                    self._image_features["right"],
                ),
                camera_labels=_ENCODER_CAMERA_LABELS,
                episode_idx=episode_id,
                start=frame_offset,
                epoch=epoch,
                dataset_name="droid",
                keep_view_override=getattr(self, "_encoder_keep_view_override", None),
            )
        )
        return extras

    @property
    def action_dim(self) -> int:
        """ """
        return 8
