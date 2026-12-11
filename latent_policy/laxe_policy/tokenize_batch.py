# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Turn samples into the tokenized, packed tensors XR-1's model consumes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from laxe_policy.collate import (
    assert_keep_fraction,
    build_geometry,
    PackedGeometry,
    plan_pack,
    summarise,
)
from laxe_policy.messages import (
    assert_state_count_matches,
    build_policy_messages,
    center_crop,
    VIEW_ORDER,
)

# Robot type of the XR-1 RoboCasa365 processor files the policy is built with (prompt format).
CKPT_ROBOT_TYPE = "robocasa365"

PATCH_ALIGNMENT = 32
CKPT_CROP_RATIO = 0.95


def build_processor(ckpt_dir: str, n_latent: int) -> Any:
    """The XR-1 processor from `ckpt_dir`, extended with the `<z_k>` tokens."""
    from transformers import AutoProcessor

    special = {"score": "<score>", "state": "<state>"}
    special.update({f"a_{i}": f"<a_{i}>" for i in range(60)})
    special.update({f"z_{k}": f"<z_{k}>" for k in range(n_latent)})
    proc = AutoProcessor.from_pretrained(
        ckpt_dir, use_fast=True, extra_special_tokens=special, trust_remote_code=True
    )
    got = proc.tokenizer.convert_tokens_to_ids(
        ["<score>", "<state>", "<a_0>", "<a_59>", "<z_0>", f"<z_{n_latent - 1}>"]
    )
    want = [151669, 151670, 151671, 151730, 151731, 151731 + n_latent - 1]
    if got != want:
        raise ValueError(f"reserved ids resolved to {got}, expected {want}")
    return proc


def assert_views_patch_aligned(views: dict[str, Any]) -> None:
    """Every view's height and width must be a multiple of 32, since resizing is off."""
    bad = {}
    for name, img in views.items():
        size = getattr(img, "size", None)
        if not isinstance(size, tuple):
            size = None
        if size is None:
            shape = getattr(img, "shape", None)
            if shape is None or len(shape) < 2:
                continue
            h, w = int(shape[0]), int(shape[1])
        else:
            w, h = int(size[0]), int(size[1])
        if h % PATCH_ALIGNMENT or w % PATCH_ALIGNMENT:
            bad[name] = (w, h)
    if bad:
        raise ValueError(
            f"views {bad} are not multiples of {PATCH_ALIGNMENT}. `do_resize=False` sends images "
            "to the Qwen patcher at native size, and a misaligned side fails inside a tensor "
            "`view()` with a shape error naming neither the image nor the dimension."
        )


@dataclass
class TokenizedSample:
    input_ids: list[int]
    pixel_values: Any
    image_grid_thw: Any
    episode: int
    start: int
    z: Any
    state: Any = None
    prev_z: Any = None


def tokenize_sample(
    proc: Any,
    sample: Any,
    state: Any,
    *,
    n_state: int,
    n_latent: int,
    views: tuple[str, ...] = VIEW_ORDER,
    crop_ratio: float = CKPT_CROP_RATIO,
) -> TokenizedSample:
    """One sample -> its own (not yet packed) tensors, each camera history as one video."""
    clips = {
        v: [center_crop(f, crop_ratio) for f in sample.views[v]]
        for v in views
        if v in sample.views
    }
    for v, frames in clips.items():
        assert_views_patch_aligned({f"{v}[{i}]": f for i, f in enumerate(frames)})
    messages = build_policy_messages(
        sample.instruction,
        clips,
        n_state=int(n_state),
        n_latent=n_latent,
        views=views,
    )
    assert_state_count_matches(messages, state)
    text = proc.apply_chat_template(messages, tokenize=False)
    out = proc(
        text=[text],
        videos=[clips[v] for v in views],
        return_tensors="pt",
        do_resize=False,
        do_sample_frames=False,
        state=state,
        robot_type=CKPT_ROBOT_TYPE,
    )
    return TokenizedSample(
        input_ids=out["input_ids"][0].tolist(),
        pixel_values=out.get("pixel_values_videos", out.get("pixel_values")),
        image_grid_thw=out.get("video_grid_thw", out.get("image_grid_thw")),
        episode=sample.episode,
        start=sample.start,
        z=sample.z,
        state=state,
        prev_z=getattr(sample, "prev_z", None),
    )


def pack(
    tokenized: list[TokenizedSample | None],
    max_length: int,
    keep_floor: float = 0.5,
) -> tuple[list[TokenizedSample], PackedGeometry, dict[str, Any]]:
    """XR-1's accumulate-and-skip, then the geometry, with the drop rate reported.

    `None` entries are windows whose read failed in the dataset; they count as offered and dropped.
    """
    live = [t for t in tokenized if t is not None]
    n_pre = len(tokenized) - len(live)

    lengths = [len(t.input_ids) for t in live]
    plan = replace(plan_pack(lengths, max_length), n_predropped=n_pre)
    assert_keep_fraction(plan, keep_floor, where="tokenize_batch.pack")
    kept = [live[i] for i in plan.kept]
    geo = build_geometry([t.input_ids for t in kept])
    return kept, geo, summarise(plan)
