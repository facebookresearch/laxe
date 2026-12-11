# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Portions of this file are adapted from Xiaomi-Robotics-1
# (Copyright (C) 2026 Xiaomi Corporation), licensed under the Apache License 2.0.

"""The policy prompt: XR-1's conversation template with the `<a_i>` action block replaced by `<z_k>`."""

from __future__ import annotations

from typing import Any

from laxe_policy.latent_tokens import NUM_LATENT_TOKENS

VIEW_ORDER: tuple[str, ...] = ("left", "right", "wrist")
VIEW_LABEL: dict[str, str] = {
    "left": "Left camera: ",
    "right": "Right camera: ",
    "wrist": "Wrist camera: ",
}


def answer_turn_latent(n_latent: int = NUM_LATENT_TOKENS) -> str:
    """The answer turn: `<z_0>..<z_{K-1}><score>`."""
    if n_latent < 1:
        raise ValueError(f"n_latent must be at least 1, got {n_latent}")
    return "".join(f"<z_{k}>" for k in range(n_latent)) + "<score>"


def assert_views_agree_on_length(
    videos_by_name: dict[str, Any], views: tuple[str, ...], what: str
) -> None:
    """Every view in one turn must carry the same number of frames."""
    lengths = {v: len(videos_by_name[v]) for v in views}
    if len(set(lengths.values())) != 1:
        raise ValueError(
            f"{what} disagree on history length: {lengths}. The views of one turn are sampled at "
            "the same frame indices."
        )


def build_policy_messages(
    instruction: str,
    videos_by_name: dict[str, Any],
    n_state: int,
    n_latent: int = NUM_LATENT_TOKENS,
    views: tuple[str, ...] = VIEW_ORDER,
) -> list[dict[str, Any]]:
    """The conversation in the prompt format of XR-1's RoboCasa365 processor files.

    One video per camera, the instruction, an empty chain of thought, `n_state` `<state>` rows
    (they carry the previous window's latent) and the `<z_k>` answer block.
    """
    if n_state < 0:
        raise ValueError(f"n_state must not be negative, got {n_state}")
    missing = [v for v in views if v not in videos_by_name]
    if missing:
        raise KeyError(
            f"missing camera view(s) {missing}; have {sorted(videos_by_name)}"
        )
    assert_views_agree_on_length(videos_by_name, views, "cameras")

    content: list[dict[str, Any]] = []
    for i, v in enumerate(views):
        label = VIEW_LABEL[v] if i == 0 else "\n" + VIEW_LABEL[v]
        content.append({"type": "text", "text": label})
        content.append({"type": "video", "video": videos_by_name[v]})
    content.append(
        {
            "type": "text",
            "text": f"\n\nGenerate robot actions for the task:\n{instruction} /no_cot",
        }
    )
    return [
        {"role": "user", "content": content},
        {"role": "assistant", "content": [{"type": "text", "text": "<cot></cot>"}]},
        *(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Robot state: " + "<state>" * n_state}
                    ],
                }
            ]
            if n_state
            else []
        ),
        {
            "role": "assistant",
            "content": [{"type": "text", "text": answer_turn_latent(n_latent)}],
        },
    ]


def center_crop(image: Any, crop_ratio: float) -> Any:
    """Adapted from `center_crop` in Xiaomi-Robotics-1's RoboCasa365 evaluation."""
    from PIL import Image

    pil = image if hasattr(image, "crop") else Image.fromarray(image)
    if crop_ratio >= 1.0:
        return pil
    width, height = pil.size
    crop_width = max(1, int(width * crop_ratio))
    crop_height = max(1, int(height * crop_ratio))
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    cropped = pil.crop((left, top, left + crop_width, top + crop_height))
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    return cropped.resize((width, height), resampling)


def count_reserved(messages: list[dict[str, Any]], spelling: str) -> int:
    """How many times a reserved spelling appears across all text parts."""
    return sum(
        part.get("text", "").count(spelling)
        for msg in messages
        for part in msg["content"]
        if part.get("type") == "text"
    )


def assert_state_count_matches(messages: list[dict[str, Any]], state: Any) -> None:
    """The prompt's `<state>` rows must equal the state tensor's token count."""
    shape = tuple(getattr(state, "shape", ()))
    if len(shape) < 2:
        raise ValueError(
            f"state must be at least 2-D (tokens, features); got shape {shape}."
        )
    n_tokens = int(shape[-2])
    n_slots = count_reserved(messages, "<state>")
    if n_tokens != n_slots:
        raise ValueError(
            f"the prompt reserves {n_slots} <state> row(s) but the state tensor carries "
            f"{n_tokens} token(s) (shape {shape}); the backbone fills one row per token."
        )
