# Copyright (c) Meta Platforms, Inc. and affiliates.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Prompt schema for the paired latent action encoder."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EncoderVocab:
    """The four placeholder tokens of the Qwen3-VL tokenizer."""

    name: str
    image_pad: str
    latent_pad: str
    vision_start: str
    vision_end: str
    image_pad_id: int
    latent_pad_id: int
    vision_start_id: int
    vision_end_id: int


QWEN3VL_VOCAB = EncoderVocab(
    name="qwen3vl",
    image_pad="<|image_pad|>",
    latent_pad="<|video_pad|>",
    vision_start="<|vision_start|>",
    vision_end="<|vision_end|>",
    image_pad_id=151655,
    latent_pad_id=151656,
    vision_start_id=151652,
    vision_end_id=151653,
)

ENCODER_VOCABS: dict[str, EncoderVocab] = {
    QWEN3VL_VOCAB.name: QWEN3VL_VOCAB,
}


def resolve_vocab(name: str) -> EncoderVocab:
    """Look a vocabulary up by ``latent_action.vocab``, or raise naming the legal set."""
    try:
        return ENCODER_VOCABS[name]
    except KeyError:
        raise ValueError(
            f"latent prompt: unknown vocab {name!r}. Known: {sorted(ENCODER_VOCABS)}."
        ) from None


IMAGE_PAD = QWEN3VL_VOCAB.image_pad
LATENT_PAD = QWEN3VL_VOCAB.latent_pad
VISION_START = QWEN3VL_VOCAB.vision_start
VISION_END = QWEN3VL_VOCAB.vision_end

IMAGE_PAD_ID = QWEN3VL_VOCAB.image_pad_id
LATENT_PAD_ID = QWEN3VL_VOCAB.latent_pad_id
VISION_START_ID = QWEN3VL_VOCAB.vision_start_id
VISION_END_ID = QWEN3VL_VOCAB.vision_end_id

# Fixed marker string trained into the codec checkpoint prompt.
DECODER_LATENT_MARKER = " latent token: "

_STATUS_CANDIDATES: tuple[tuple[str, str], ...] = (
    (" supplied", " withheld"),
    (" provided", " withheld"),
    (" present", " absent"),
    (" available", " missing"),
    (" yes", " no"),
)

DEFAULT_SYSTEM_PROMPT = (
    "You analyse short state transitions in manipulation scenes. Given observations of the same "
    "scene before and after a brief interval, plus whatever auxiliary evidence is supplied, you "
    "produce a compact description of (a) the motion the agent executed and (b) the resulting "
    "change in the environment: object positions and orientations, contacts formed or broken, "
    "articulated parts opened or closed, and the state of the end effector."
)

DEFAULT_QUESTION = (
    "Describe the transition from the start observation to the end observation: what the agent "
    "did, and how the environment changed as a result."
)

CORE_FIRST_LABEL = "Scene at the start of the interval"
CORE_LAST_LABEL = "Scene at the end of the interval"


def mid_frame_label(index: int, total: int) -> str:
    """Header for the ``index``-th of ``total`` intermediate instants, 0-based."""
    return f"Intermediate observation {index + 1} of {total}"


# Frames between consecutive encoder instants of a 17-frame clip (frames 0, 4, 8, 12, 16).
FRAME_STRIDE = 4


DEFAULT_CAMERA_LABELS: tuple[str, ...] = (
    "Primary camera",
    "Secondary camera 1",
    "Secondary camera 2",
)


def as_plain_dict(cfg) -> dict | None:
    """Coerce a latent-action config to a plain dict, whatever shape it arrives in."""
    if cfg is None:
        return None
    if hasattr(cfg, "__attrs_attrs__"):
        import attrs

        out = attrs.asdict(cfg)
    elif hasattr(cfg, "keys"):
        out = {k: cfg[k] for k in cfg.keys()}
    else:
        try:
            from omegaconf import OmegaConf

            out = OmegaConf.to_container(cfg, resolve=True)
        except Exception as exc:  # noqa: BLE001
            raise TypeError(
                f"latent_action config is a {type(cfg).__name__}, which is neither a dict, an "
                "OmegaConf node, nor an attrs instance."
            ) from exc
    return out if out.get("enabled") else None


def validate_ragged_flags(omit_withheld: bool, packed: bool) -> None:
    """`omit_withheld` needs `packed`."""
    if omit_withheld and not packed:
        raise ValueError(
            "latent_action.omit_withheld=True requires packed=True. Withholding a channel now "
            "SHORTENS the prompt, and a ragged batch cannot be stacked into [B, L]."
        )


def validate_position_dropout_combo(
    omit_withheld: bool, drop_probs: dict[str, float]
) -> None:
    """3-D mRoPE cannot render a withheld image slot."""
    if omit_withheld:
        return
    live = {k: v for k, v in drop_probs.items() if v and float(v) > 0.0}
    if not live:
        return
    raise ValueError(
        "latent_action: the 3-D mRoPE positions cannot be combined with channel "
        f"dropout {live} while omit_withheld=False. The fixed-length prompt renders a placeholder "
        "run for every declared slot, but only supplied images produce a grid, and the position "
        "builder requires them to correspond one-to-one -- so the first sample that drops a channel "
        "raises 'found N placeholder run(s) but M image grid(s)'. Set omit_withheld=True (which "
        "needs packed=True) so withheld slots render nothing, or set the drop probabilities to 0."
    )


def encoder_mid_frame_indices(n_frames: int, num_mid_frames: int) -> list[int]:
    """Frame indices for the intermediate instants: evenly spaced, strictly between the endpoints."""
    if num_mid_frames <= 0:
        return []
    if num_mid_frames > n_frames - 2:
        raise ValueError(
            f"latent_action.num_mid_frames={num_mid_frames} needs at least {num_mid_frames + 2} "
            f"frames to sit strictly between the endpoints, but the window has {n_frames}. "
            "Lower num_mid_frames or raise chunk_length."
        )
    span = n_frames - 1
    out = [round((k + 1) * span / (num_mid_frames + 1)) for k in range(num_mid_frames)]
    if out != sorted(set(out)) or out[0] <= 0 or out[-1] >= span:
        raise ValueError(
            f"latent_action: mid-frame indices {out} for a {n_frames}-frame window are not "
            "strictly increasing and interior. Two instants would render the same image under "
            "different headers, which nothing downstream can detect."
        )
    return out


def validate_atomic_mid_instants(
    num_mid_frames: int,
    aux_per_frame: int,
    p_drop_aux_views: float,
    per_view_drop: bool = False,
) -> None:
    """A mid instant is all-or-nothing, so it cannot also honour the auxiliary-view draw."""
    if per_view_drop:
        return
    if num_mid_frames and aux_per_frame and p_drop_aux_views > 0.0:
        raise ValueError(
            f"latent_action: num_mid_frames={num_mid_frames} with {aux_per_frame} auxiliary "
            f"camera(s) per instant cannot be combined with p_drop_aux_views={p_drop_aux_views}. "
            "A mid instant is atomic -- all of its slots belong to the `mid_frames` drop group -- "
            "so its auxiliaries ignore the aux draw, and a sample that withholds auxiliary views "
            "would still render three cameras at every mid instant while saying 'withheld'. Set "
            "p_drop_aux_views=0, or split the mid auxiliaries into their own drop group."
        )


def resolve_status_words(tokenize) -> tuple[str, str]:
    """Pick a supplied/withheld pair that costs the same number of tokens."""
    matched: list[tuple[str, str, int]] = []
    for supplied, withheld in _STATUS_CANDIDATES:
        n_supplied = len(tokenize(supplied))
        n_withheld = len(tokenize(withheld))
        if n_supplied == n_withheld:
            matched.append((supplied, withheld, n_supplied))
    if not matched:
        raise ValueError(
            "No supplied/withheld status pair tokenizes to a matched length under this tokenizer. "
            f"Tried {[c[0].strip() + '/' + c[1].strip() for c in _STATUS_CANDIDATES]}. The encoder "
            "prompt must be a fixed length for every dropout draw; add a matched pair to "
            "_STATUS_CANDIDATES rather than relaxing this check."
        )
    matched.sort(key=lambda item: item[2])
    supplied, withheld, _ = matched[0]
    return supplied, withheld


_CHANNEL_LABELS: dict[str, str] = {
    "aux_views": "Additional camera views",
    "mid_frames": "Intermediate observations, evenly spaced",
}


def _channel_label(name: str) -> str:
    return _CHANNEL_LABELS.get(name, name)


@dataclass
class EncoderImageSlot:
    """One image in the prompt: which camera it is, how big, and which drop group it belongs to."""

    camera: str
    tokens: int
    channel: str = "core"
    tokens_single: int = 0


@dataclass
class EncoderFrameGroup:
    """All cameras at ONE instant, rendered together."""

    label: str
    slots: list[EncoderImageSlot] = field(default_factory=list)


@dataclass
class LatentPromptSchema:
    """The fixed prompt layout for one recipe."""

    core_tokens_per_image: int
    num_latent_tokens: int = 1
    channel_labels: dict[str, str] = field(default_factory=dict)
    groups: list[EncoderFrameGroup] = field(default_factory=list)
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    question: str = DEFAULT_QUESTION
    status_supplied: str = " supplied"
    status_withheld: str = " withheld"
    omit_withheld: bool = False
    vocab: EncoderVocab = QWEN3VL_VOCAB

    def image_slots(self) -> list[EncoderImageSlot]:
        """Every image slot, in the order the dataset must stack ``encoder_frames``."""
        return [slot for group in self.groups for slot in group.slots]

    def image_channels(self) -> list[str]:
        """Droppable image groups, by name, in first-appearance order."""
        seen: list[str] = []
        for slot in self.image_slots():
            if slot.channel != "core" and slot.channel not in seen:
                seen.append(slot.channel)
        return seen

    def total_image_slots(self) -> int:
        return len(self.image_slots())

    def _n_kept_cameras(self, present: dict[str, bool] | None) -> int:
        """How many distinct cameras this draw keeps, read off the FIRST frame group."""
        if not self.groups:
            return 0
        keep = self._kept_slot_mask(present)
        return sum(keep[: len(self.groups[0].slots)])

    def slot_tokens(self, slot: EncoderImageSlot, n_kept: int) -> int:
        """Tokens this slot costs under a draw that keeps ``n_kept`` cameras."""
        if n_kept == 1 and slot.tokens_single:
            return slot.tokens_single
        return slot.tokens

    def _kept_slot_mask(self, present: dict[str, bool] | None) -> list[bool]:
        """Which image slots this draw actually renders, in ``image_slots()`` order."""
        slots = self.image_slots()
        if not self.omit_withheld:
            return [True] * len(slots)
        if present is None:
            raise ValueError(
                "latent prompt: omit_withheld=True but no `present` dict was supplied. The rendered "
                "length depends on the draw, so a count computed without it would be wrong for "
                "every sample that dropped a channel."
            )
        kept = [
            slot.channel == "core" or bool(present.get(slot.channel, False))
            for slot in slots
        ]
        if slots and not any(kept):
            raise ValueError(
                "latent prompt: this draw withholds EVERY image slot, so the encoder would be shown "
                f"no pixels at all. present={present!r}. Under per-camera drop the sampler must "
                "keep at least one camera; without it, the 'core' channel is never dropped."
            )
        return kept

    def build(self, present: dict[str, bool]) -> str:
        """Render the prompt for one sample."""
        keep = self._kept_slot_mask(present)
        _n_kept = self._n_kept_cameras(present)
        lines = [
            "<|im_start|>system",
            self.system_prompt,
            "<|im_end|>",
            "<|im_start|>user",
        ]
        for name in self.image_channels():
            supplied = present.get(name, False)
            if self.omit_withheld and not supplied:
                continue
            status = self.status_supplied if supplied else self.status_withheld
            lines.append(
                f"{self.channel_labels.get(name) or _channel_label(name)}:{status}"
            )
        slot_idx = -1
        for group in self.groups:
            group_slots = []
            for slot in group.slots:
                slot_idx += 1
                if keep[slot_idx]:
                    group_slots.append(slot)
            if not group_slots:
                continue
            lines.append(f"{group.label}:")
            for slot in group_slots:
                lines.append(
                    f"{slot.camera}: {self.vocab.vision_start}"
                    f"{self.vocab.image_pad * self.slot_tokens(slot, _n_kept)}"
                    f"{self.vocab.vision_end}"
                )
        lines.append(self.question)
        lines.append("<|im_end|>")
        lines.append("<|im_start|>assistant")
        lines.append("Transition summary:")
        if self.num_latent_tokens:
            lines.append(self.vocab.latent_pad * self.num_latent_tokens)
        lines.append("<|im_end|>")
        return "\n".join(lines)

    def expected_run_counts(
        self, present: dict[str, bool] | None = None
    ) -> dict[str, int]:
        """Number of contiguous placeholder RUNS the rendered prompt must contain."""
        keep = self._kept_slot_mask(present)
        return {
            self.vocab.image_pad: sum(keep),
            self.vocab.latent_pad: len(self.latent_run_lengths(present)),
        }

    def latent_run_lengths(self, present: dict[str, bool] | None = None) -> list[int]:
        """Lengths of the latent runs this draw renders, in prompt order: one trailing run."""
        return [self.num_latent_tokens] if self.num_latent_tokens else []

    def expected_pad_counts(
        self, present: dict[str, bool] | None = None
    ) -> dict[str, int]:
        """Placeholder-id counts the rendered prompt must contain, for a post-tokenization assert."""
        keep = self._kept_slot_mask(present)
        _n_kept = self._n_kept_cameras(present)
        image_pads = sum(
            self.slot_tokens(slot, _n_kept)
            for slot, kept in zip(self.image_slots(), keep, strict=True)
            if kept
        )
        return {
            self.vocab.image_pad: image_pads,
            self.vocab.latent_pad: self.num_latent_tokens,
        }

    def assert_placeholders_survived(
        self, token_ids: list[int], present: dict[str, bool] | None = None
    ) -> None:
        """Verify the tokenized prompt still carries every placeholder slot AND run."""
        want_pads = self.expected_pad_counts(present)
        want_runs = self.expected_run_counts(present)
        for pad_text, pad_id in (
            (self.vocab.image_pad, self.vocab.image_pad_id),
            (self.vocab.latent_pad, self.vocab.latent_pad_id),
        ):
            got_pads = sum(1 for t in token_ids if t == pad_id)
            if got_pads != want_pads[pad_text]:
                raise ValueError(
                    f"latent prompt: {want_pads[pad_text]} {pad_text} slots were rendered but "
                    f"{got_pads} survived tokenization ({len(token_ids)} tokens). Truncation at "
                    "_MAX_NUM_TOKENS severs slots from their features; shrink the schema."
                )
            got_runs = _count_runs(token_ids, pad_id)
            if got_runs != want_runs[pad_text]:
                raise ValueError(
                    f"latent prompt: {pad_text} forms {got_runs} contiguous run(s), expected "
                    f"{want_runs[pad_text]}. The pad COUNT is right, so this is a structural "
                    "error -- most likely adjacent blocks merged into one."
                )


def _count_runs(token_ids: list[int], token_id: int) -> int:
    """Number of maximal contiguous runs of ``token_id``."""
    runs, prev = 0, None
    for tok in token_ids:
        if tok == token_id and prev != token_id:
            runs += 1
        prev = tok
    return runs
