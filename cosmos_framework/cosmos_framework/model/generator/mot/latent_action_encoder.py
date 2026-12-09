# Copyright (c) Meta Platforms, Inc. and affiliates.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Paired encoder that compresses a state transition into a few reasoner-width latent tokens."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Any

import torch
from cosmos_framework.data.generator.action.latent_action_prompt import (
    EncoderVocab,
    QWEN3VL_VOCAB,
    resolve_vocab,
)
from torch import nn


ROLE_CORE_FIRST = 0
ROLE_CORE_LAST = 1
ROLE_MID = 2
ROLE_VIEW = 3

_GEN_ATTRS_ATTENTION = (
    "q_proj_moe_gen",
    "k_proj_moe_gen",
    "v_proj_moe_gen",
    "o_proj_moe_gen",
    "q_norm_moe_gen",
    "k_norm_moe_gen",
    "k_norm_und_for_gen",
)
_GEN_ATTRS_LAYER = (
    "mlp_moe_gen",
    "input_layernorm_moe_gen",
    "post_attention_layernorm_moe_gen",
)
_GEN_ATTRS_MODEL = ("norm_moe_gen",)


def strip_generation_pathway(language_model: nn.Module) -> int:
    """Remove the `*_moe_gen` half from a tower that will only ever run `reasoner_forward`."""
    removed = 0

    def _clear(module: nn.Module, names: tuple[str, ...]) -> int:
        n = 0
        for attr in names:
            if getattr(module, attr, None) is not None:
                setattr(module, attr, None)
                n += 1
        return n

    text_model = getattr(language_model, "model", language_model)
    removed += _clear(text_model, _GEN_ATTRS_MODEL)
    for layer in getattr(text_model, "layers", []):
        removed += _clear(layer, _GEN_ATTRS_LAYER)
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            removed += _clear(attn, _GEN_ATTRS_ATTENTION)
    return removed


@dataclass
class LatentEncoderInputs:
    """Per-batch encoder inputs, collated and on device."""

    prompt_ids: torch.Tensor
    pixel_values: torch.Tensor | None
    image_grid_thw: torch.Tensor | None
    image_sample_ids: torch.Tensor | None
    image_slot_ids: torch.Tensor | None
    slot_roles: torch.Tensor
    prompt_lens: tuple[int, ...] | None = None

    @property
    def batch_size(self) -> int:
        return int(self.prompt_ids.shape[0])


def pack_latent_encoder_inputs(
    inputs: LatentEncoderInputs,
) -> tuple[LatentEncoderInputs, Any]:
    """Concatenate an encoder batch into one ``[1, S_total]`` sequence plus its boundaries."""
    from cosmos_framework.model.generator.mot.unified_mot import (  # noqa: PLC0415
        VarlenPack,
    )

    ids = inputs.prompt_ids
    if ids.dim() != 2:
        raise ValueError(
            f"latent encoder: prompt_ids must be 2-D to pack, got {tuple(ids.shape)}."
        )
    if inputs.prompt_lens is None:
        raise ValueError(
            "latent encoder: packed=True but the collate declared no prompt_lens. The boundaries "
            "would have to be inferred from the padded tensor width, and that is precisely the "
            "quantity padding corrupts."
        )
    lens = tuple(int(v) for v in inputs.prompt_lens)
    if not lens or any(v <= 0 for v in lens):
        raise ValueError(
            f"latent encoder: prompt_lens must be all-positive, got {lens}."
        )
    total = sum(lens)
    n_rows, row_len = int(ids.shape[0]), int(ids.shape[1])

    if n_rows != 1 and n_rows == len(lens):
        if any(v != row_len for v in lens):
            raise ValueError(
                f"latent encoder: prompt_ids is [{n_rows}, {row_len}] but the tokenizer reports "
                f"lengths {lens}. The rows were padded to a common width; packing them at a "
                f"uniform stride would feed the pad tail into the segment as real tokens."
            )
        flat = ids.reshape(1, total)
        cu = torch.arange(
            0, n_rows * row_len + 1, row_len, dtype=torch.int32, device=ids.device
        )
    elif n_rows == 1:
        if row_len != total:
            raise ValueError(
                f"latent encoder: a pre-concatenated prompt is {row_len} tokens but prompt_lens "
                f"sums to {total}. The tail would never be attended."
            )
        flat = ids
        offsets = [0]
        for v in lens:
            offsets.append(offsets[-1] + v)
        cu = torch.tensor(offsets, dtype=torch.int32, device=ids.device)
    else:
        raise ValueError(
            f"latent encoder: prompt_ids is [{n_rows}, {row_len}] but prompt_lens declares "
            f"{len(lens)} sample(s). Neither one-row-per-sample nor pre-concatenated."
        )

    pack = VarlenPack(
        cu=cu,
        max_len=max(lens),
        n_samples=len(lens),
        total_len=total,
        seg_lens=lens,
    )
    return replace(inputs, prompt_ids=flat), pack


@dataclass
class LatentActionEncoderSpec:
    """Architecture and behaviour settings, read from ``LatentActionConfig``.

    The encoder is a separate, LoRA-trained Qwen3-VL tower whose latent read-out is used
    unquantized, with Qwen3-VL's 3-D mRoPE positions and deepstack visual features.
    """

    num_latent_tokens: int = 1
    null_rate: float = 0.1
    use_deepstack: bool = True

    packed: bool = False

    vocab: str = "qwen3vl"

    @property
    def vocab_ids(self) -> EncoderVocab:
        """The resolved placeholder table."""
        return resolve_vocab(self.vocab)

    @classmethod
    def from_config(cls, cfg: object) -> "LatentActionEncoderSpec":
        """Build the spec from the recipe-facing ``LatentActionConfig``, exhaustively."""
        missing = [f.name for f in fields(cls) if not hasattr(cfg, f.name)]
        if missing:
            raise ValueError(
                f"LatentActionEncoderSpec fields {missing} have no counterpart on "
                f"{type(cfg).__name__}. Declare them there too -- a spec field the config cannot "
                "set is a knob no recipe can reach, and one the config sets but the spec ignores "
                "does nothing."
            )
        return cls(**{f.name: getattr(cfg, f.name) for f in fields(cls)})

    def validate(self) -> None:
        fixed = {
            "use_deepstack": True,
            "vocab": "qwen3vl",
        }
        for name, want in fixed.items():
            got = getattr(self, name)
            if got != want:
                raise ValueError(
                    f"latent_action.{name}={got!r} is not supported; the encoder implements "
                    f"{name}={want!r}."
                )
        if self.num_latent_tokens < 1:
            raise ValueError(
                f"latent_action.num_latent_tokens must be >= 1, got {self.num_latent_tokens}"
            )


def ensure_encoder_vision_tower(lm: nn.Module, vocab_name: str) -> None:
    """Verify that the encoder's tower carries its ``visual`` ViT."""
    if getattr(lm, "visual", None) is not None:
        return
    raise ValueError(
        f"latent encoder: vocab={vocab_name!r} builds its ViT through "
        "`vlm_config.model_instance.config.include_visual=True`, but the constructed tower has "
        "no `visual`; the encoder would run with no vision at all."
    )


def encode_images(
    lm: nn.Module,
    vocab_name: str,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
) -> tuple[tuple[torch.Tensor, ...] | list[torch.Tensor], list[torch.Tensor]]:
    """``(per-image embeddings, deepstack blocks)`` from the tower's Qwen3-VL ViT."""
    from cosmos_framework.model.generator.reasoner.qwen3_vl.utils import (  # noqa: PLC0415
        get_image_features,
    )

    return get_image_features(lm, pixel_values, image_grid_thw)


def _mrope_position_block(
    prompt_row_ids: list[int],
    grid_rows: torch.Tensor,
    lm_config: Any,
    vocab: EncoderVocab = QWEN3VL_VOCAB,
) -> torch.Tensor:
    """One sample's prompt -> official Qwen3-VL 3-D mRoPE positions, ``[3, L]`` int64."""
    from cosmos_framework.data.generator.sequence_packing.mrope import (  # noqa: PLC0415
        get_3d_mrope_ids_text_with_images,
    )

    vis = getattr(lm_config, "vision_config", None)
    merge = int(getattr(vis, "spatial_merge_size", 0) or 0)
    if merge <= 0:
        raise ValueError(
            "latent encoder: lm.config.vision_config.spatial_merge_size is missing; the position "
            "builder cannot convert a pre-merge grid into placeholder counts without it."
        )
    for name, ours, theirs in (
        (
            "image_token_id",
            vocab.image_pad_id,
            getattr(lm_config, "image_token_id", None),
        ),
        (
            "video_token_id",
            vocab.latent_pad_id,
            getattr(lm_config, "video_token_id", None),
        ),
        (
            "vision_start_token_id",
            vocab.vision_start_id,
            getattr(lm_config, "vision_start_token_id", None),
        ),
    ):
        if theirs is not None and int(theirs) != int(ours):
            raise ValueError(
                f"latent encoder: prompt uses {name}={ours} but the checkpoint declares {theirs}. "
                "A mismatch makes every image run invisible to the position builder and silently "
                "restores the flat 1-D ramp."
            )

    block, _next_offset, _runs = get_3d_mrope_ids_text_with_images(
        token_ids=prompt_row_ids,
        image_token_id=vocab.image_pad_id,
        image_grid_thw=grid_rows,
        temporal_offset=0,
        spatial_merge_size=merge,
        use_float_positions=False,
        reset_spatial_indices=False,
    )
    if block.dtype != torch.long:
        raise ValueError(
            f"latent encoder: position block is {block.dtype}, expected torch.long. A float block "
            "would promote the whole concatenation and change the rotary's inputs."
        )
    if tuple(block.shape) != (3, len(prompt_row_ids)):
        raise ValueError(
            f"latent encoder: position block is {tuple(block.shape)}, expected "
            f"(3, {len(prompt_row_ids)})."
        )
    return block


class LatentActionEncoder(nn.Module):
    """(first frame, last frame, + droppable extras) -> ``K`` tokens at reasoner width."""

    def __init__(
        self,
        spec: LatentActionEncoderSpec,
        *,
        hidden_size: int,
        language_model: nn.Module | None = None,
    ) -> None:
        super().__init__()
        spec.validate()
        self.spec = spec
        self.vocab: EncoderVocab = spec.vocab_ids
        self.hidden_size = hidden_size
        self.num_latent_tokens = spec.num_latent_tokens

        self.language_model = language_model

        self.query_embed = nn.Parameter(
            torch.zeros(spec.num_latent_tokens, hidden_size)
        )

        self.readout_norm = nn.LayerNorm(hidden_size, eps=1e-6)

    def init_weights(self, buffer_device: torch.device | None = None) -> None:
        """Initialize every parameter this module owns."""
        std = 1.0 / math.sqrt(self.hidden_size)
        for param in (self.query_embed,):
            torch.nn.init.trunc_normal_(param, std=std, a=-3 * std, b=3 * std)

        torch.nn.init.ones_(self.readout_norm.weight)
        torch.nn.init.zeros_(self.readout_norm.bias)

        if self.language_model is not None and hasattr(
            self.language_model, "init_weights"
        ):
            self.language_model.init_weights(buffer_device=buffer_device)

    def unwritten_parameters(self) -> list[str]:
        """Names of parameters :meth:`init_weights` does not write."""
        written = {
            "query_embed",
            "readout_norm.weight",
            "readout_norm.bias",
        }
        return [
            name
            for name, _ in self.named_parameters()
            if not name.startswith("language_model.") and name not in written
        ]

    def _keep_mask(
        self, rate: float, batch_size: int, device: torch.device
    ) -> torch.Tensor:
        """Per-sample keep mask."""
        if not self.training or rate <= 0.0:
            return torch.ones(batch_size, dtype=torch.bool, device=device)
        return torch.rand(batch_size, device=device) >= rate

    @staticmethod
    def _slot_runs(row_ids: torch.Tensor, pad_id: int) -> list[tuple[int, int]]:
        """``[(start, length), ...]`` for each maximal run of ``pad_id`` in one prompt row."""
        hits = (row_ids == pad_id).nonzero().flatten().tolist()
        runs: list[tuple[int, int]] = []
        for pos in hits:
            if runs and pos == runs[-1][0] + runs[-1][1]:
                runs[-1] = (runs[-1][0], runs[-1][1] + 1)
            else:
                runs.append((pos, 1))
        return runs

    def _prompt_layout(
        self, prompt_ids: torch.Tensor, varlen: "object | None" = None
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Placeholder runs for images / latents, verified against the layout contract."""
        if varlen is not None:
            return self._prompt_layout_packed(prompt_ids, varlen)
        image_runs = self._slot_runs(prompt_ids[0], self.vocab.image_pad_id)
        latent_runs = self._slot_runs(prompt_ids[0], self.vocab.latent_pad_id)
        for row in range(1, int(prompt_ids.shape[0])):
            if (
                self._slot_runs(prompt_ids[row], self.vocab.image_pad_id) != image_runs
                or self._slot_runs(prompt_ids[row], self.vocab.latent_pad_id)
                != latent_runs
            ):
                raise ValueError(
                    f"latent encoder: prompt row {row} has a different placeholder layout than row "
                    "0. The schema is fixed-length by construction, so this means the dataset "
                    "rendered a variable prompt -- features would be scattered into wrong slots."
                )
        total = sum(length for _, length in latent_runs)
        if not latent_runs or total != self.num_latent_tokens:
            raise ValueError(
                f"latent encoder: latent runs must total {self.num_latent_tokens} tokens, found "
                f"{latent_runs} summing to {total}."
            )
        return image_runs, latent_runs

    def _prompt_layout_packed(
        self, prompt_ids: torch.Tensor, varlen: "object"
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """The same contract, per segment, on a `[1, S_total]` pack."""
        if int(prompt_ids.shape[0]) != 1:
            raise ValueError(
                f"latent encoder: a packed prompt must be [1, S_total], got "
                f"{tuple(prompt_ids.shape)}."
            )
        row = prompt_ids[0]
        image_runs = self._slot_runs(row, self.vocab.image_pad_id)
        latent_runs = self._slot_runs(row, self.vocab.latent_pad_id)
        cu = varlen.cu.detach().cpu().tolist()
        n_seg = len(cu) - 1

        for name, runs in (
            ("image", image_runs),
            ("latent", latent_runs),
        ):
            for start, length in runs:
                lo = max(i for i in range(n_seg) if cu[i] <= start)
                if start + length > cu[lo + 1]:
                    raise ValueError(
                        f"latent encoder: a {name} run at {start}+{length} crosses the boundary at "
                        f"{cu[lo + 1]}. That is what a merged pair of segments looks like, and "
                        "nothing downstream would notice."
                    )

        per_seg: list[int] = [0] * n_seg
        for start, length in latent_runs:
            seg = max(i for i in range(n_seg) if cu[i] <= start)
            per_seg[seg] += length
        bad = [(i, n) for i, n in enumerate(per_seg) if n != self.num_latent_tokens]
        if bad:
            raise ValueError(
                f"latent encoder: every segment must carry {self.num_latent_tokens} latent tokens "
                f"in total; these do not: {bad}. Runs found: {latent_runs}."
            )
        return image_runs, latent_runs

    def _latent_rows(
        self, latent_runs: list[tuple[int, int]], varlen: "object"
    ) -> list[tuple[int, int, int]]:
        """``[(query_row_start, prompt_start, length)]`` -- the run order, defined ONCE."""
        runs = sorted(latent_runs)
        if varlen is None:
            row = 0
            out = []
            for start, length in runs:
                out.append((row, start, length))
                row += length
            return out
        cu = varlen.cu.detach().cpu().tolist()
        n_seg = len(cu) - 1
        row_by_seg = [0] * n_seg
        out = []
        for start, length in runs:
            seg = max(i for i in range(n_seg) if cu[i] <= start)
            out.append((row_by_seg[seg], start, length))
            row_by_seg[seg] += length
        return out

    @staticmethod
    def _align_deepstack(
        placed: list[tuple[int, int, int, int]],
        deepstack: list[torch.Tensor],
        hidden_shape: torch.Size,
        target_dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Reorder deepstack rows from IMAGE order into the order the consumer indexes them in."""
        batch_size, seq_len = int(hidden_shape[0]), int(hidden_shape[1])
        visual_pos_masks = torch.zeros(
            (batch_size, seq_len), dtype=torch.bool, device=device
        )
        for sample_idx, start, length, _off in placed:
            visual_pos_masks[sample_idx, start : start + length] = True

        row_index = torch.cat(
            [
                torch.arange(off, off + length, device=device, dtype=torch.long)
                for _s, _st, length, off in sorted(placed, key=lambda p: (p[0], p[1]))
            ]
        )
        n_masked = int(visual_pos_masks.sum().item())
        n_rows = int(row_index.numel())
        if n_rows != n_masked:
            raise ValueError(
                f"latent encoder: {n_rows} deepstack rows for {n_masked} masked image positions. "
                "These must match exactly or the per-layer add is misaligned."
            )
        for layer_idx, d in enumerate(deepstack):
            if int(d.shape[0]) != n_rows:
                raise ValueError(
                    f"latent encoder: deepstack layer {layer_idx} has {int(d.shape[0])} rows but "
                    f"the images occupy {n_rows}. The ViT and the prompt layout disagree."
                )
        aligned = [
            d.index_select(0, row_index).to(device=device, dtype=target_dtype)
            for d in deepstack
        ]
        return visual_pos_masks, aligned

    def forward(
        self,
        language_model: nn.Module | None,
        inputs: LatentEncoderInputs,
        target_dtype: torch.dtype,
        varlen: "object | None" = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Encode one batch: ``(z [B, K, hidden], kept [B], diagnostics)``."""
        lm = self.language_model
        if lm is None:
            raise ValueError(
                "latent encoder: the encoder was constructed without its language model."
            )

        prompt_ids = inputs.prompt_ids
        batch_size = inputs.batch_size
        device = prompt_ids.device
        image_runs, latent_runs = self._prompt_layout(prompt_ids, varlen)

        hidden = lm.model.embed_tokens(prompt_ids).to(target_dtype)

        slot_roles = inputs.slot_roles.to(device)
        n_images = (
            0 if inputs.image_grid_thw is None else int(inputs.image_grid_thw.shape[0])
        )
        n_seg_layout = (int(varlen.cu.numel()) - 1) if varlen is not None else 1
        expected_slots = n_seg_layout * int(slot_roles.numel())
        omitted_layout = len(image_runs) != expected_slots
        if omitted_layout and varlen is None:
            raise ValueError(
                f"latent encoder: prompt has {len(image_runs)} image slots but slot_roles declares "
                f"{int(slot_roles.numel())} per sample x {n_seg_layout} segment(s) = "
                f"{expected_slots}. One vision block per image is the contract. (If the schema is "
                "omitting withheld slots, that makes the prompt length depend on the draw and "
                "requires packed=True; a dense batch cannot represent it.)"
            )
        if omitted_layout and len(image_runs) != n_images:
            raise ValueError(
                f"latent encoder: prompt has {len(image_runs)} image run(s), which matches neither "
                f"the full layout ({int(slot_roles.numel())} slots x {n_seg_layout} segment(s) = "
                f"{expected_slots}) nor the omit-withheld layout ({n_images} supplied image(s)). "
                "One vision block per rendered slot is the contract."
            )

        visual_pos_masks: torch.Tensor | None = None
        deepstack_embeds: list[torch.Tensor] | None = None

        if n_images:
            assert inputs.pixel_values is not None
            assert (
                inputs.image_slot_ids is not None
                and inputs.image_sample_ids is not None
            )
            with torch.no_grad():
                embeds, deepstack = encode_images(
                    lm,
                    self.spec.vocab,
                    inputs.pixel_values,
                    inputs.image_grid_thw,
                )
            flat_offset = 0
            placed: list[tuple[int, int, int, int]] = []
            slots_per_sample = int(slot_roles.numel())
            _pad_bad: list[torch.Tensor] = []
            _pad_ctx: list[tuple[int, int, int]] = []
            _slot_ids = inputs.image_slot_ids.tolist()
            _sample_ids = inputs.image_sample_ids.tolist()
            for img_idx in range(n_images):
                slot_idx = int(_slot_ids[img_idx])
                sample_idx = int(_sample_ids[img_idx])
                if omitted_layout:
                    run_idx = img_idx
                    row_idx = 0 if varlen is not None else sample_idx
                elif varlen is None:
                    run_idx, row_idx = slot_idx, sample_idx
                else:
                    run_idx, row_idx = sample_idx * slots_per_sample + slot_idx, 0
                if not (0 <= run_idx < len(image_runs)):
                    raise ValueError(
                        f"latent encoder: image {img_idx} maps to run {run_idx} of "
                        f"{len(image_runs)} (sample {sample_idx}, slot {slot_idx})."
                    )
                start, length = image_runs[run_idx]
                feat = embeds[img_idx].to(target_dtype)
                if int(feat.shape[0]) != length:
                    raise ValueError(
                        f"latent encoder: image {img_idx} produced {int(feat.shape[0])} ViT tokens "
                        f"for a {length}-token slot. The schema pins one max_pixels per channel "
                        "precisely so this cannot drift."
                    )
                _pad_bad.append(
                    (
                        prompt_ids[row_idx, start : start + length]
                        != self.vocab.image_pad_id
                    ).any()
                )
                _pad_ctx.append((run_idx, start, length))
                hidden[row_idx, start : start + length, :] = feat
                placed.append((row_idx, start, length, flat_offset))
                flat_offset += length

            if _pad_bad:
                _bad = torch.stack(_pad_bad)
                if bool(_bad.any()):
                    _i = int(torch.nonzero(_bad)[0])
                    _run, _start, _len = _pad_ctx[_i]
                    raise ValueError(
                        f"latent encoder: run {_run} at {_start}+{_len} is not all image pads; "
                        "the scatter would overwrite real tokens."
                    )

            if self.spec.use_deepstack and deepstack:
                visual_pos_masks, deepstack_embeds = self._align_deepstack(
                    placed, deepstack, hidden.shape, target_dtype, device
                )

        n_units = (int(varlen.cu.numel()) - 1) if varlen is not None else batch_size

        _q = self.query_embed.to(target_dtype)
        if varlen is None:
            for row_start, run_start, run_len in self._latent_rows(latent_runs, None):
                hidden[:, run_start : run_start + run_len, :] = _q[
                    row_start : row_start + run_len
                ]
        else:
            for row_start, run_start, run_len in self._latent_rows(latent_runs, varlen):
                hidden[0, run_start : run_start + run_len, :] = _q[
                    row_start : row_start + run_len
                ]

        if varlen is not None and not self.spec.packed:
            raise ValueError(
                "latent encoder: a VarlenPack was supplied but packed=False. Refusing rather than "
                "ignoring it -- a pack silently run dense gets one causal mask over every sample."
            )
        if self.spec.packed and varlen is None:
            raise ValueError(
                "latent encoder: packed=True but no VarlenPack was supplied. Without boundaries "
                "the whole pack attends to itself, with no error and an improved loss."
            )
        row_ids = prompt_ids.detach().cpu().tolist()
        sample_of = (
            inputs.image_sample_ids.detach().cpu().tolist()
            if inputs.image_sample_ids is not None
            else []
        )
        grids = (
            inputs.image_grid_thw.detach().cpu()
            if inputs.image_grid_thw is not None
            else torch.zeros((0, 3), dtype=torch.long)
        )
        lm_config = getattr(lm, "config", None)
        if lm_config is None:
            raise ValueError(
                "latent encoder: the 3-D mRoPE positions need `lm.config` for "
                "spatial_merge_size and the token ids; the tower given has none."
            )
        if varlen is None:
            blocks = []
            for b in range(batch_size):
                sel = [k for k, sid in enumerate(sample_of) if int(sid) == b]
                blocks.append(
                    _mrope_position_block(row_ids[b], grids[sel], lm_config, self.vocab)
                )
            positions = torch.stack(blocks, dim=1).to(device)
            expected = (3, batch_size, int(hidden.shape[1]))
        else:
            n_seg = int(varlen.cu.numel()) - 1
            cu_host = varlen.cu.detach().cpu().tolist()
            blocks = []
            for i in range(n_seg):
                lo, hi = cu_host[i], cu_host[i + 1]
                sel = [k for k, sid in enumerate(sample_of) if int(sid) == i]
                blocks.append(
                    _mrope_position_block(
                        row_ids[0][lo:hi], grids[sel], lm_config, self.vocab
                    )
                )
            positions = torch.cat(blocks, dim=1).unsqueeze(1).to(device)
            expected = (3, 1, int(hidden.shape[1]))

            zeros = (positions[0, 0] == 0).nonzero().flatten().to(torch.int32)
            if not torch.equal(zeros, varlen.cu[:-1].to(zeros.device)):
                raise ValueError(
                    f"latent encoder: position-zero tokens are at {zeros.tolist()} but the "
                    f"pack declares segment starts {varlen.cu[:-1].tolist()}. A mismatch is a "
                    "merged or split seam."
                )
            img_mask = prompt_ids[0] == self.vocab.image_pad_id
            if bool(img_mask.any()):
                t_ax = positions[0, 0][img_mask]
                h_ax = positions[1, 0][img_mask]
                w_ax = positions[2, 0][img_mask]
                if torch.equal(t_ax, h_ax) and torch.equal(h_ax, w_ax):
                    raise ValueError(
                        "latent encoder: every image row has t == h == w, which is the "
                        "degenerate 1-D ramp this arm exists to remove -- the h and w mRoPE "
                        "axes carry no grid information. Expected official Qwen3-VL geometry, "
                        "where a patch at (row, col) differs from its neighbours by 1 in h or w."
                    )
            off = sum(int(b.shape[1]) for b in blocks)
            if off != int(hidden.shape[1]):
                raise ValueError(
                    f"latent encoder: segments cover {off} tokens, hidden has "
                    f"{int(hidden.shape[1])}."
                )
        if tuple(positions.shape) != expected:
            raise ValueError(
                f"latent encoder: positions are {tuple(positions.shape)}, expected {expected}."
            )
        from cosmos_framework.model.generator.mot.unified_mot import (  # noqa: PLC0415
            VARLEN_DENSE,
        )

        out = lm.model.reasoner_forward(
            None,
            cache=None,
            position_ids=positions,
            inputs_embeds=hidden,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_embeds,
            varlen=VARLEN_DENSE if varlen is None else varlen,
        )
        _order = self._latent_rows(latent_runs, varlen)
        _cols = [s + k for _, s, n in _order for k in range(n)]
        if varlen is None:
            rows = torch.tensor(_cols, device=out.device, dtype=torch.long)
            if int((prompt_ids[:, rows.cpu()] != self.vocab.latent_pad_id).sum()):
                raise ValueError(
                    "latent encoder: a gathered latent row is not a latent pad; the readout would "
                    "return hidden states from somewhere other than the query slots."
                )
            latent_out = out[:, rows, :].view(out.shape[0], self.num_latent_tokens, -1)
        else:
            rows = torch.tensor(_cols, device=out.device, dtype=torch.long)
            if int((prompt_ids[0, rows.cpu()] != self.vocab.latent_pad_id).sum()):
                raise ValueError(
                    "latent encoder: a gathered latent row is not a latent pad; the readout would "
                    "return another sample's hidden states."
                )
            latent_out = out[0, rows, :].view(-1, self.num_latent_tokens, out.shape[-1])
        readout = self.readout_norm(latent_out.to(self.readout_norm.weight.dtype))

        z = readout.to(target_dtype)

        kept = torch.ones(n_units, dtype=torch.bool, device=device)

        diagnostics: dict = {
            "kept": kept,
            "num_image_slots": len(image_runs),
            "num_images_supplied": n_images,
            "prompt_len": (
                int(inputs.prompt_lens[0])
                if varlen is not None and inputs.prompt_lens
                else int(prompt_ids.shape[1])
            ),
            "seg_len_min": (
                min(int(v) for v in inputs.prompt_lens)
                if varlen is not None and inputs.prompt_lens
                else None
            ),
            "seg_len_max": (
                max(int(v) for v in inputs.prompt_lens)
                if varlen is not None and inputs.prompt_lens
                else None
            ),
            "seg_len_distinct": (
                len({int(v) for v in inputs.prompt_lens})
                if varlen is not None and inputs.prompt_lens
                else None
            ),
        }
        return z, kept, diagnostics

    @staticmethod
    def dummy_loss(z: torch.Tensor) -> torch.Tensor:
        """Zero-valued term keeping the encoder in the backward graph on a no-latent batch."""
        return 0.0 * z.sum()
