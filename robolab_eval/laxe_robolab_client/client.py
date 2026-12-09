# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Portions of this file (resize_with_pad) are adapted from NVIDIA RoboLab
# (https://github.com/NVlabs/RoboLab), robolab/core/utils/image_utils.py (_resize_with_pad_pil)
# at commit 7d45d74904eade3b578a8eb1f2f9f89bc3d40326 (Copyright (c) 2026 NVIDIA CORPORATION &
# AFFILIATES. All rights reserved.), licensed under the Apache License, Version 2.0
# (https://www.apache.org/licenses/LICENSE-2.0).
"""RoboLab client of the policy server (joint-position control of the DROID Franka).

Per env it keeps a bounded sliding window of the last 17 observed frames of the three cameras
(wrist, over-shoulder left/right), resized with padding to the server's view size (288x512). Each
chunk sends those 17 frames (clamped to the first frame early in the episode), the proprio state,
the episode anchor and the last gripper command the env executed (0 at the episode start), and
executes the returned 16 actions: native joints [48:55] and the binary gripper command [19] of the
aligned action vector.
"""

from __future__ import annotations

import collections
import inspect
from typing import Any

import numpy as np
import torch
from laxe_server.protocol import (
    DROID_ACTION_WIDTH,
    GRIPPER_CHANNEL,
    JOINT_SLICE,
    LAST_GRIPPER_FIELD,
    OP_ACT,
    OP_INFO,
    PolicyClient,
    VIEWS,
)
from PIL import Image
from robolab.eval.base_client import InferenceClient

try:
    from robolab.core.utils.image_utils import (
        _resize_with_pad_pil as _robolab_resize_with_pad_pil,
    )
except ImportError:
    _robolab_resize_with_pad_pil = None

OBS_CAMERA = {
    "wrist": "wrist_cam",
    "left": "over_shoulder_left_camera",
    "right": "over_shoulder_right_camera",
}


def _fallback_resize_with_pad_pil(
    im: Image.Image, height: int, width: int, method: int = Image.BILINEAR
) -> Image.Image:
    cur_w, cur_h = im.size
    ratio = max(cur_w / width, cur_h / height)
    new_h, new_w = int(cur_h / ratio), int(cur_w / ratio)
    im = im.resize((new_w, new_h), resample=method)
    canvas = Image.new(im.mode, (width, height), 0)
    canvas.paste(
        im, (max(0, int((width - new_w) / 2)), max(0, int((height - new_h) / 2)))
    )
    return canvas


def resize_with_pad(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Aspect-preserving bilinear resize (PIL) into a zero-padded height x width canvas."""
    if image.shape[:2] == (height, width):
        return image
    im = Image.fromarray(image)
    if _robolab_resize_with_pad_pil is not None:
        n_params = len(inspect.signature(_robolab_resize_with_pad_pil).parameters)
        resized = (
            _robolab_resize_with_pad_pil(im, height, width)
            if n_params == 3
            else _robolab_resize_with_pad_pil(im, height, width, Image.BILINEAR)
        )
        return np.asarray(resized)
    return np.asarray(_fallback_resize_with_pad_pil(im, height, width))


def aligned_to_robolab8(actions: np.ndarray) -> np.ndarray:
    """[T, 66] DROID actions -> [T, 8] RoboLab joint-position command (gripper = binary closure)."""
    a = np.asarray(actions, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != DROID_ACTION_WIDTH:
        raise ValueError(
            f"expected [T, {DROID_ACTION_WIDTH}] DROID actions, got {a.shape}"
        )
    grip = a[:, GRIPPER_CHANNEL]
    if not np.isin(grip, (0.0, 1.0)).all():
        raise ValueError("the server returned a non-binary gripper command")
    out = np.empty((a.shape[0], 8), dtype=np.float32)
    out[:, 0:7] = a[:, JOINT_SLICE[0] : JOINT_SLICE[1]]
    out[:, 7] = grip
    return out


class LaxePolicyClient(InferenceClient):
    def __init__(
        self, host: str = "127.0.0.1", port: int = 8001, ready_timeout_s: float = 2400.0
    ) -> None:
        super().__init__()
        self._server = PolicyClient(host, port)
        try:
            self._server.wait_ready(ready_timeout_s)
            info = self._server.call({"op": OP_INFO})
            self.exec_steps = int(info["chunk"])
            self.open_loop_horizon = self.exec_steps
            self._window_len = self.exec_steps + 1
            self._view_hw = tuple(int(x) for x in info["view_hw"])
            if int(info["action_dim"]) != DROID_ACTION_WIDTH:
                raise SystemExit(
                    f"server action_dim {info['action_dim']} is not the DROID action head ({DROID_ACTION_WIDTH})"
                )
        except BaseException:
            self._server.close()
            raise
        self._frames: dict[int, dict[str, collections.deque[np.ndarray]]] = {}
        self._step_count: dict[int, int] = {}
        self._served: set[int] = set()
        self._anchor: dict[int, dict[str, np.ndarray]] = {}
        self._last_grip: dict[int, float] = {}

    # ---------------------------------------------------------------- observations
    @staticmethod
    def _proprio(obs: Any, env_id: int) -> dict[str, np.ndarray]:
        p = obs["proprio_obs"]
        return {
            "joint_position": p["arm_joint_pos"][env_id].cpu().numpy(),
            "gripper_position": p["gripper_pos"][env_id].cpu().numpy(),
            "eef_pos": p["eef_pos"][env_id].cpu().numpy(),
            "eef_quat": p["eef_quat"][env_id].cpu().numpy(),
        }

    @staticmethod
    def _num_envs(obs: Any) -> int:
        return int(next(iter(obs["image_obs"].values())).shape[0])

    def begin_episode(self, obs: Any) -> None:
        """Store each env's first observation (the relative block's anchor) and reset its gripper command to 0."""
        self._anchor = {}
        self._last_grip = {}
        for env_id in range(self._num_envs(obs)):
            e = self._proprio(obs, env_id)
            self._anchor[env_id] = {
                "pos3": np.asarray(e["eef_pos"], dtype=np.float32).reshape(-1),
                "quat_wxyz": np.asarray(e["eef_quat"], dtype=np.float32).reshape(-1),
                "joint7": np.asarray(e["joint_position"], dtype=np.float32).reshape(-1),
            }
            self._last_grip[env_id] = 0.0

    def note_executed(self, actions: Any) -> None:
        """Record each env's executed gripper command from the [num_envs, 8] batch given to ``env.step``."""
        a = actions.detach().cpu().numpy() if hasattr(actions, "detach") else actions
        a = np.asarray(a, dtype=np.float32).reshape(-1, 8)
        for env_id in range(a.shape[0]):
            # RoboLab's binary gripper action closes on > 0.5.
            self._last_grip[env_id] = float(a[env_id, 7] > 0.5)

    def observe(self, obs: Any) -> None:
        h, w = self._view_hw
        cams = {
            v: obs["image_obs"][OBS_CAMERA[v]].detach().cpu().numpy() for v in VIEWS
        }
        for env_id in range(self._num_envs(obs)):
            buf = self._frames.setdefault(
                env_id,
                {v: collections.deque(maxlen=self._window_len) for v in VIEWS},
            )
            for v in VIEWS:
                buf[v].append(
                    np.ascontiguousarray(
                        resize_with_pad(cams[v][env_id], h, w), dtype=np.uint8
                    )
                )
            self._step_count[env_id] = self._step_count.get(env_id, 0) + 1

    def _window(self, env_id: int, length: int) -> dict[str, np.ndarray]:
        if length > self._window_len:
            raise ValueError(
                f"requested window length {length} exceeds buffer capacity {self._window_len}"
            )
        buf = self._frames[env_id]
        have = len(buf[VIEWS[0]])
        idx = [max(0, have - length + i) for i in range(length)]
        return {v: np.stack([buf[v][i] for i in idx]) for v in VIEWS}

    def _state(self, obs: Any, env_id: int) -> dict[str, np.ndarray]:
        state = {
            k: np.asarray(v, dtype=np.float32).reshape(-1)
            for k, v in self._proprio(obs, env_id).items()
        }
        for name, arr in self._anchor[env_id].items():
            state[f"episode_anchor_{name}"] = arr
        state[LAST_GRIPPER_FIELD] = np.float32([self._last_grip[env_id]])
        return state

    # ---------------------------------------------------------------- actions
    def action_chunk(
        self, obs: Any, instruction: str, active_ids: list[int] | None = None
    ) -> torch.Tensor:
        """[exec_steps, num_envs, 8] joint-position commands for the active envs (zeros elsewhere)."""
        n = self._num_envs(obs)
        ids = list(range(n)) if active_ids is None else [int(i) for i in active_ids]
        out = np.zeros((self.exec_steps, n, 8), dtype=np.float32)
        for env_id in ids:
            rep = self._server.call(
                {
                    "op": OP_ACT,
                    "frames": self._window(env_id, self._window_len),
                    "state": self._state(obs, env_id),
                    "instruction": str(instruction),
                    "env_id": env_id,
                    "reset": env_id not in self._served,
                    "step": self._step_count[env_id] - 1,
                }
            )
            self._served.add(env_id)
            out[:, env_id, :] = aligned_to_robolab8(
                np.asarray(rep["actions"])[: self.exec_steps]
            )
        return torch.as_tensor(out)

    # Abstract hooks declared by RoboLab's InferenceClient; unused because we drive chunk-wise.
    def _extract_observation(self, raw_obs: Any, *, env_id: int = 0) -> dict:
        raise NotImplementedError(
            "LaxePolicyClient overrides infer() / action_chunk() directly"
        )

    def _pack_request(self, extracted_obs: dict, instruction: str) -> Any:
        raise NotImplementedError(
            "LaxePolicyClient overrides infer() / action_chunk() directly"
        )

    def _query_server(self, request: Any) -> Any:
        raise NotImplementedError(
            "LaxePolicyClient overrides infer() / action_chunk() directly"
        )

    def _unpack_response(self, response: Any) -> np.ndarray:
        raise NotImplementedError(
            "LaxePolicyClient overrides infer() / action_chunk() directly"
        )

    def infer(self, obs: Any, instruction: str, *, env_id: int = 0) -> dict:
        raise RuntimeError(
            "driven chunk-wise by laxe_robolab_client.episode.run_policy_episode"
        )

    def reset(self, *, env_id: int | None = None) -> None:
        if env_id is None:
            self._frames.clear()
            self._step_count.clear()
            self._served.clear()
        else:
            self._frames.pop(env_id, None)
            self._step_count.pop(env_id, None)
            self._served.discard(env_id)
        super().reset(env_id=env_id)

    def close(self) -> None:
        self._server.close()

    def __enter__(self) -> LaxePolicyClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
