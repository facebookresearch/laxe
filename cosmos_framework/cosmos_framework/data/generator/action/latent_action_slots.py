# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Dataset-agnostic construction of the latent action encoder's image slots."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

import torch
from cosmos_framework.data.generator.action.latent_action_prompt import (
    encoder_mid_frame_indices,
)

_SALT_SLOTS = 10007
_SALT_PRESENT = 10009


def choose_present_slots(
    cfg: dict | None, episode_idx: int, start: int, epoch: int
) -> bool:
    """Does THIS sample carry a latent action?"""
    rate = float((cfg or {}).get("null_rate", 0.0) or 0.0)
    if rate <= 0.0:
        return True
    rng = random.Random(
        (int(episode_idx), int(start), int(epoch), _SALT_PRESENT).__hash__()
    )
    return rng.random() >= rate


def encoder_slot_roles(cfg: dict | None) -> list[int]:
    """The slot ROLE layout, identical for a present and for a withheld sample."""
    from cosmos_framework.model.generator.mot.latent_action_encoder import (
        ROLE_CORE_FIRST,
        ROLE_CORE_LAST,
        ROLE_MID,
        ROLE_VIEW,
    )

    cfg = cfg or {}
    aux_per_frame = int(cfg.get("num_aux_views", 0)) // 2
    n_mid = int(cfg.get("num_mid_frames", 0) or 0)
    roles: list[int] = []
    for core_role in [ROLE_CORE_FIRST] + [ROLE_MID] * n_mid + [ROLE_CORE_LAST]:
        roles.append(core_role)
        roles += [ROLE_VIEW] * aux_per_frame
    return roles


_SALT_CLIP_LEN = 0x0C11FA


def draw_clip_length(
    cfg: dict | None, n_frames: int, episode_idx: int, start: int, epoch: int = 0
) -> int:
    """How many frames THIS sample uses, drawn from ``cfg['decode_frame_counts']``."""
    counts = list((cfg or {}).get("decode_frame_counts") or [])
    if not counts:
        return int(n_frames)
    bad = [t for t in counts if t < 5 or (t - 1) % 4 or t > n_frames]
    if bad:
        raise ValueError(
            f"decode_frame_counts={counts} contains {bad}. Each entry must satisfy "
            f"(T - 1) % 4 == 0, be at least 5, and be at most the window length {n_frames}."
        )
    rng = random.Random(
        (int(episode_idx), int(start), int(epoch), _SALT_CLIP_LEN).__hash__()
    )
    return int(rng.choice(counts))


def truncate_to_clip(
    cfg: dict | None,
    frames_by_view: dict,
    action,
    episode_idx: int,
    start: int,
    epoch: int = 0,
) -> tuple[int, dict, object]:
    """Draw T and cut the per-view frames AND the action to it."""
    n_frames = int(next(iter(frames_by_view.values())).shape[0])
    t_clip = draw_clip_length(cfg, n_frames, episode_idx, start, epoch)
    if t_clip >= n_frames:
        return n_frames, frames_by_view, action
    views = {k: v[:t_clip] for k, v in frames_by_view.items()}
    if action is not None:
        offset = len(action) - n_frames
        action = action[: max(1, t_clip + offset)]
    return t_clip, views, action


def build_encoder_slots(
    cfg: dict,
    frames_by_view: dict[str, torch.Tensor],
    *,
    core_key: str,
    aux_keys: tuple[str, ...],
    camera_labels: Sequence[str],
    episode_idx: int,
    start: int,
    epoch: int,
    dataset_name: str,
    keep_view_override: Sequence[bool] | None = None,
    slots_are_decoder_tiles: bool = False,
) -> dict[str, Any]:
    """Frames for the encoder's prompt slots, plus which of them survived dropout."""
    from cosmos_framework.model.generator.mot.latent_action_encoder import (
        ROLE_CORE_FIRST,
        ROLE_CORE_LAST,
        ROLE_MID,
        ROLE_VIEW,
    )

    n_aux_cameras = len(aux_keys)
    n_aux = int(cfg.get("num_aux_views", 0))
    if n_aux not in (0, 2 * n_aux_cameras):
        raise ValueError(
            f"latent_action.num_aux_views={n_aux} is not supported: {dataset_name} has exactly "
            f"{n_aux_cameras} auxiliary camera(s), each contributing a first and a last frame, so "
            f"the only coherent values are 0 (core only) and {2 * n_aux_cameras}. Any other value "
            "renders a prompt whose slot count disagrees with the images this dataset emits."
        )
    if len(camera_labels) < 1 + n_aux_cameras:
        raise ValueError(
            f"{dataset_name}: encoder_camera_labels has {len(camera_labels)} entries but the slot "
            f"layout needs {1 + n_aux_cameras} (core plus {n_aux_cameras} auxiliaries). The "
            "prompt names cameras positionally, so a short list mislabels a real image."
        )

    rng = random.Random(
        (int(episode_idx), int(start), int(epoch), _SALT_SLOTS).__hash__()
    )

    def _u8(frame: torch.Tensor) -> torch.Tensor:
        return (frame * 255.0).clamp(0.0, 255.0).to(torch.uint8)

    keep_aux = (
        rng.random() >= float(cfg.get("p_drop_aux_views", 0.5)) if n_aux else False
    )
    n_mid = int(cfg.get("num_mid_frames", 0) or 0)
    keep_mid = (
        rng.random() >= float(cfg.get("p_drop_mid_frames", 0.5)) if n_mid else False
    )

    n_cams = 1 + (n_aux // 2)
    if keep_view_override is not None:
        keep_view = [bool(v) for v in keep_view_override]
        if not bool(cfg.get("per_view_drop", False)):
            raise ValueError(
                f"{dataset_name}: keep_view_override needs latent_action.per_view_drop=True. The "
                "prompt schema groups every auxiliary camera into one channel unless per-camera "
                "mode is on, so it would render all the aux views or none while the pixels follow "
                "this per-camera mask -- a run/image count mismatch that only surfaces in the "
                "encoder's forward pass, after allocation."
            )
        if len(keep_view) != n_cams:
            raise ValueError(
                f"{dataset_name}: keep_view_override has {len(keep_view)} entries but the slot "
                f"layout has {n_cams} camera(s). The encoder pairs images to slots positionally, "
                "so a short or long list silently shifts one camera's frames under another's "
                "label."
            )
        if not any(keep_view):
            raise ValueError(
                f"{dataset_name}: keep_view_override withholds EVERY camera. A sample with no "
                "image evidence is not a view policy, it is an empty prompt -- the encoder would "
                "be asked to explain a transition it cannot see and would return whatever its "
                "query embeddings alone produce."
            )
    elif bool(cfg.get("per_view_drop", False)) and n_cams > 1:
        chosen = set(rng.sample(range(n_cams), rng.choice(range(1, n_cams + 1))))
        keep_view = [c in chosen for c in range(n_cams)]
        if bool(cfg.get("per_view_keep_all", False)):
            keep_view = [True] * n_cams
    else:
        keep_view = [True] + [keep_aux] * (n_cams - 1)

    used_aux = aux_keys if n_aux else ()
    n_frames = int(frames_by_view[core_key].shape[0])
    instants: list[tuple[int, int, bool]] = [(0, ROLE_CORE_FIRST, True)]
    for mid_idx in encoder_mid_frame_indices(n_frames, n_mid):
        instants.append((mid_idx, ROLE_MID, keep_mid))
    instants.append((n_frames - 1, ROLE_CORE_LAST, True))

    slots: list[torch.Tensor] = []
    roles: list[int] = []
    supplied: list[bool] = []
    for frame_idx, core_role, instant_kept in instants:
        slots.append(_u8(frames_by_view[core_key][frame_idx]))
        roles.append(core_role)
        supplied.append(instant_kept and keep_view[0])
        for aux_i, key in enumerate(used_aux):
            slots.append(_u8(frames_by_view[key][frame_idx]))
            roles.append(ROLE_VIEW)
            supplied.append(instant_kept and keep_view[1 + aux_i])

    _sizes = [tuple(s.shape[-2:]) for s in slots]
    return {
        "encoder_frames": (
            torch.stack(slots, dim=0) if len(set(_sizes)) <= 1 else list(slots)
        ),
        **({"encoder_slot_tiles": _sizes} if slots_are_decoder_tiles else {}),
        "encoder_slot_roles": torch.tensor(roles, dtype=torch.long),
        "encoder_slot_supplied": torch.tensor(supplied, dtype=torch.bool),
        "encoder_camera_labels": list(camera_labels[: 1 + n_aux_cameras]),
    }
