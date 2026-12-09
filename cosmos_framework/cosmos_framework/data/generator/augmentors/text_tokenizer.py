# Copyright (c) Meta Platforms, Inc. and affiliates.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Augmentor for tokenizing input text

import json
import random
from typing import Any, Optional

import torch
from cosmos_framework.data.imaginaire.webdataset.augmentors.augmentor import Augmentor
from cosmos_framework.utils.lazy_config import instantiate as lazy_instantiate

_MAX_NUM_TOKENS = 4096


def encoder_slot_token_counts(
    frame_hw,
    aux_per_frame: int,
    slot_tiles=None,
) -> tuple[int, int, int]:
    """``(core_tokens, aux_tokens, single_tokens)`` the prompt must RESERVE for one instant."""
    from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
        view_target_dims,
    )

    def tok(hw) -> int:
        return (int(hw[0]) // 32) * (int(hw[1]) // 32)

    if slot_tiles:
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            ViewLayout,
        )

        lay = ViewLayout(
            panel_hw=tuple(int(x) for x in slot_tiles[0]),
            tile_hw=(
                tuple(int(x) for x in slot_tiles[1])
                if aux_per_frame and len(slot_tiles) > 1
                else None
            ),
            n_aux=int(aux_per_frame),
        )
        return lay.core_tokens, lay.aux_tokens, lay.core_tokens
    if not frame_hw:
        return 0, 0, 0
    fhw = (int(frame_hw[0]), int(frame_hw[1]))
    n_cam = 1 + aux_per_frame
    core = tok(view_target_dims(fhw, n_cam, n_cam, 0))
    aux = tok(view_target_dims(fhw, n_cam, n_cam, 1)) if aux_per_frame else core
    return core, aux, tok(view_target_dims(fhw, 1, n_cam, 0))


def _encoder_run_processor(proc, image_np, max_px: int, merge: int):
    """Run the image processor for ONE encoder frame and return ``(pixel_values, grid_thw)``."""
    out = proc(
        images=image_np,
        return_tensors="pt",
        max_pixels=max_px,
        min_pixels=min(
            proc.size.get("shortest_edge", max_px)
            if isinstance(proc.size, dict)
            else max_px,
            max_px,
        ),
    )
    return out["pixel_values"], out["image_grid_thw"].reshape(-1, 3)


class TextTokenizerTransform(Augmentor):
    def __init__(
        self,
        input_keys: list,
        output_keys: Optional[list] = None,
        args: Optional[dict] = None,
    ) -> None:
        super().__init__(input_keys, output_keys, args)

        tokenizer_config = self.args["tokenizer_config"]
        self.cfg_dropout_rate = self.args["cfg_dropout_rate"]
        self.use_system_prompt = self.args.get("use_system_prompt", False)

        self._processor = lazy_instantiate(tokenizer_config)

        from cosmos_framework.data.generator.action.latent_action_prompt import as_plain_dict

        self._latent_action = as_plain_dict(self.args.get("latent_action"))
        self._encoder_schemas: dict[tuple[Any, ...], Any] = {}

    def _build_encoder_schema(
        self,
        slot_tiles: tuple[tuple[int, int], ...] | None = None,
        n_cam: int | None = None,
    ):
        """Build the encoder's prompt schema once, resolving status words against the tokenizer."""
        from cosmos_framework.data.generator.action.latent_action_prompt import (
            CORE_FIRST_LABEL,
            CORE_LAST_LABEL,
            DEFAULT_CAMERA_LABELS,
            EncoderFrameGroup,
            EncoderImageSlot,
            LatentPromptSchema,
            mid_frame_label,
            QWEN3VL_VOCAB,
            resolve_status_words,
            validate_atomic_mid_instants,
            validate_position_dropout_combo,
            validate_ragged_flags,
        )

        cfg = self._latent_action
        tok = self._processor.processor.tokenizer

        def _encode(text: str) -> list[int]:
            return tok.encode(text, add_special_tokens=False)

        supplied, withheld = resolve_status_words(_encode)

        core_tokens = int(cfg.get("core_tokens_per_image", 98))
        n_aux = int(cfg.get("num_aux_views", 0))
        if n_aux % 2:
            raise ValueError(
                f"latent_action.num_aux_views={n_aux} is odd. Auxiliary views are per-camera "
                "first/last pairs, so the count must be even to group by frame."
            )
        aux_per_frame = (int(n_cam) - 1) if n_cam else (n_aux // 2)
        if aux_per_frame < 0:
            raise ValueError(
                f"latent prompt: n_cam={n_cam} implies {aux_per_frame} auxiliary cameras. The core "
                "camera is always present, so n_cam must be at least 1."
            )

        aux_tokens = int(cfg.get("aux_tokens_per_image", 49))
        _frame_hw = cfg.get("frame_hw")
        _tok_single = 0
        if _frame_hw:
            _fhw = (int(_frame_hw[0]), int(_frame_hw[1]))
            core_tokens, aux_tokens, _tok_single = encoder_slot_token_counts(
                _fhw, aux_per_frame, slot_tiles
            )
            if not getattr(self, "_px_inert_said", False):
                self._px_inert_said = True
                _src = "encoder_slot_tiles" if slot_tiles else f"frame_hw={tuple(_fhw)}"
                print(
                    f"[latent prompt] core_max_pixels={cfg.get('core_max_pixels')} / "
                    f"aux_max_pixels={cfg.get('aux_max_pixels')} are INERT whenever frame_hw is "
                    f"set. Budgets derive from {_src}, all cameras kept: "
                    f"core={core_tokens * 1024} px aux={aux_tokens * 1024} px "
                    f"(tokens core={core_tokens} aux={aux_tokens}); a LONE camera is drawn at core "
                    f"scale, {_tok_single * 1024} px / {_tok_single} tokens. "
                    "Tune frame_hw (or the dataset's slot tiles), not *_max_pixels.",
                    flush=True,
                )
        labels = list(cfg.get("camera_labels") or DEFAULT_CAMERA_LABELS)
        if not getattr(self, "_labels_said", False):
            self._labels_said = True
            print(
                f"[latent prompt] camera_labels={labels} "
                f"(source={'config' if cfg.get('camera_labels') else 'DEFAULT fallback'})",
                flush=True,
            )
        if len(labels) < 1 + aux_per_frame:
            raise ValueError(
                f"latent prompt: {1 + aux_per_frame} camera labels are needed (1 core + "
                f"{aux_per_frame} auxiliary) but {len(labels)} were supplied: {labels}. An unnamed "
                "camera is a prompt that cannot say which image is which."
            )

        view_drop = bool(cfg.get("per_view_drop", False))

        def _chan(is_mid: bool, cam_idx: int) -> str:
            if not view_drop:
                return "mid_frames" if is_mid else "core"
            base = f"view{cam_idx}"
            return f"mid_{base}" if is_mid else base

        def _instant_per_view(label: str, is_mid: bool) -> EncoderFrameGroup:
            return EncoderFrameGroup(
                label,
                [EncoderImageSlot(labels[0], core_tokens, _chan(is_mid, 0), _tok_single)]
                + [
                    EncoderImageSlot(
                        labels[1 + i], aux_tokens, _chan(is_mid, 1 + i), _tok_single
                    )
                    for i in range(aux_per_frame)
                ],
            )

        def _instant(label: str, channel: str) -> EncoderFrameGroup:
            return EncoderFrameGroup(
                label,
                [EncoderImageSlot(labels[0], core_tokens, channel)]
                + [
                    EncoderImageSlot(labels[1 + i], aux_tokens, channel)
                    for i in range(aux_per_frame)
                ],
            )

        n_mid = int(cfg.get("num_mid_frames", 0) or 0)
        if view_drop:
            groups = [_instant_per_view(CORE_FIRST_LABEL, False)]
            for k in range(n_mid):
                groups.append(_instant_per_view(mid_frame_label(k, n_mid), True))
            groups.append(_instant_per_view(CORE_LAST_LABEL, False))
        else:
            groups = [_instant(CORE_FIRST_LABEL, "core")]
            for k in range(n_mid):
                groups.append(_instant(mid_frame_label(k, n_mid), "mid_frames"))
            groups.append(_instant(CORE_LAST_LABEL, "core"))

        omit_withheld = bool(cfg.get("omit_withheld", False))
        validate_ragged_flags(omit_withheld, bool(cfg.get("packed", False)))
        validate_position_dropout_combo(
            omit_withheld,
            {
                "p_drop_aux_views": float(cfg.get("p_drop_aux_views", 0.0) or 0.0)
                if int(cfg.get("num_aux_views", 0) or 0)
                else 0.0,
                "p_drop_mid_frames": float(cfg.get("p_drop_mid_frames", 0.0) or 0.0)
                if int(cfg.get("num_mid_frames", 0) or 0)
                else 0.0,
            },
        )
        validate_atomic_mid_instants(
            n_mid,
            aux_per_frame,
            float(cfg.get("p_drop_aux_views", 0.0) or 0.0)
            if int(cfg.get("num_aux_views", 0) or 0)
            else 0.0,
            per_view_drop=view_drop,
        )
        channel_labels: dict[str, str] = {}
        if view_drop:
            for _c in range(1 + aux_per_frame):
                channel_labels[f"view{_c}"] = labels[_c]
                channel_labels[f"mid_view{_c}"] = (
                    f"Intermediate observations, evenly spaced — {labels[_c]}"
                )
        n_latent = int(cfg.get("num_latent_tokens", 1))
        return LatentPromptSchema(
            core_tokens_per_image=core_tokens,
            num_latent_tokens=n_latent,
            groups=groups,
            channel_labels=channel_labels,
            status_supplied=supplied,
            status_withheld=withheld,
            omit_withheld=omit_withheld,
            vocab=QWEN3VL_VOCAB,
        )

    def _encode_latent_action(self, data_dict: dict) -> None:
        """Turn the dataset's raw slot frames into the encoder's prompt + pixel values."""
        frames = data_dict.pop("encoder_frames", None)
        if frames is None:
            return
        roles = data_dict["encoder_slot_roles"]
        supplied = data_dict.pop("encoder_slot_supplied")
        labels = data_dict.pop("encoder_camera_labels", None)
        _slot_tiles = data_dict.pop("encoder_slot_tiles", None)

        from cosmos_framework.data.generator.action.latent_action_prompt import (  # noqa: PLC0415
            FRAME_STRIDE,
        )
        from cosmos_framework.data.generator.action.view_composite import (  # noqa: PLC0415
            fit_view_to_target,
            view_target_dims,
            view_tile_dims,
        )

        proc = self._processor.processor.image_processor
        merge = int(getattr(proc, "merge_size", 2))
        from cosmos_framework.model.generator.mot.latent_action_encoder import (
            ROLE_MID,
            ROLE_VIEW,
        )

        _iv_hw = self._latent_action.get("frame_hw")
        if not _iv_hw:
            raise ValueError(
                "latent_action.frame_hw is not set; it sizes every encoder view and its prompt slots."
            )
        _iv_hw = (int(_iv_hw[0]), int(_iv_hw[1]))
        _iv_ncam = (
            len(labels)
            if labels
            else 1 + int(self._latent_action.get("num_aux_views", 0) or 0)
        )
        _sup = [bool(x) for x in supplied.tolist()]
        _iv_kept = [c for c in range(_iv_ncam) if _sup[c]]
        if not _iv_kept:
            raise ValueError(
                "latent encoder: this draw kept no camera in the first frame group, so no "
                "view size can be resolved."
            )

        pixel_values, grids, slot_ids = [], [], []
        observed: dict[int, int] = {}
        for slot_idx in range(len(frames)):
            if not bool(supplied[slot_idx]):
                continue
            image = frames[slot_idx]
            if image.dtype != torch.uint8:
                raise ValueError(
                    f"encoder frame {slot_idx} is {image.dtype}, must be uint8. Float [0,1] would be "
                    "rescaled a second time by the image processor and silently go black."
                )
            _rank = _iv_kept.index(slot_idx % _iv_ncam)
            if _slot_tiles is not None:
                _tile = tuple(int(x) for x in _slot_tiles[slot_idx])
            else:
                _tile = view_tile_dims(_iv_hw, len(_iv_kept), _iv_ncam, _rank)
            _tgt = view_target_dims(_tile, 1, 1, 0)
            image = fit_view_to_target(image, _tile, _tgt)
            max_px = _tgt[0] * _tgt[1]
            _pv, grid = _encoder_run_processor(
                proc, image.permute(1, 2, 0).numpy(), max_px, merge
            )
            grid_t, grid_h, grid_w = (int(x) for x in grid[0])
            if grid_h % merge or grid_w % merge:
                raise ValueError(
                    f"encoder frame {slot_idx} grid {(grid_t, grid_h, grid_w)} is not divisible by "
                    f"merge_size {merge}; odd grid dims silently corrupt the ViT rotary positions."
                )
            observed[slot_idx] = grid_t * (grid_h // merge) * (grid_w // merge)
            pixel_values.append(_pv)
            grids.append(grid)
            slot_ids.append(slot_idx)

        if labels is not None:
            self._latent_action["camera_labels"] = labels
        _n_instants = int(roles.numel()) // _iv_ncam
        _t_sample = 1 + FRAME_STRIDE * (_n_instants - 1)
        _tiles_key = (
            tuple(tuple(int(x) for x in t) for t in _slot_tiles[:_iv_ncam])
            if _slot_tiles
            else None
        )
        _key = (_t_sample, _iv_ncam, _tiles_key)
        if _key not in self._encoder_schemas:
            self._encoder_schemas[_key] = self._build_encoder_schema(
                slot_tiles=_tiles_key, n_cam=_iv_ncam
            )
        schema = self._encoder_schemas[_key]

        aux_slots = [i for i in range(int(roles.numel())) if int(roles[i]) == ROLE_VIEW]
        mid_slots = [i for i in range(int(roles.numel())) if int(roles[i]) == ROLE_MID]
        present = {
            "aux_views": bool(supplied[aux_slots[0]]) if aux_slots else False,
            "mid_frames": bool(supplied[mid_slots[0]]) if mid_slots else False,
        }
        if bool((self._latent_action or {}).get("per_view_drop", False)):
            n_cam = int(_iv_ncam) or (
                1 + int((self._latent_action or {}).get("num_aux_views", 0) or 0) // 2
            )
            n_inst = int(roles.numel()) // n_cam if n_cam else 0
            for cam in range(n_cam):
                present[f"view{cam}"] = (
                    bool(supplied[cam]) if int(roles.numel()) > cam else False
                )
                mid_slot = n_cam + cam
                present[f"mid_view{cam}"] = (
                    bool(supplied[mid_slot])
                    if n_inst > 2 and int(roles.numel()) > mid_slot
                    else False
                )
        _slots = schema.image_slots()
        _n_kept_cams = schema._n_kept_cameras(present)
        for _slot_idx, _got_tokens in sorted(observed.items()):
            if _slot_idx >= len(_slots):
                raise ValueError(
                    f"latent encoder: this sample supplied slot {_slot_idx} but the schema "
                    f"declares only {len(_slots)} image slots. Images pair to slots "
                    "positionally, so the two layouts must be the same length."
                )
            _want_tokens = schema.slot_tokens(_slots[_slot_idx], _n_kept_cams)
            if _got_tokens != _want_tokens:
                raise ValueError(
                    f"latent encoder: slot {_slot_idx} ({_slots[_slot_idx].camera}) measures "
                    f"{_got_tokens} ViT tokens but the prompt reserves {_want_tokens} for it under "
                    f"a draw keeping {_n_kept_cams} camera(s). The pixels and the placeholder run "
                    "disagree, so the scatter would place the wrong number of features. Check this "
                    "sample's encoder_slot_tiles against latent_action.frame_hw."
                )
        prompt = schema.build(present)
        prompt_ids = self._processor.processor.tokenizer.encode(
            prompt, add_special_tokens=False
        )
        schema.assert_placeholders_survived(list(prompt_ids), present)

        data_dict["encoder_prompt_ids"] = torch.tensor(prompt_ids, dtype=torch.long)
        data_dict["encoder_pixel_values"] = (
            torch.cat(pixel_values, dim=0) if pixel_values else None
        )
        data_dict["encoder_image_grid_thw"] = torch.cat(grids, dim=0) if grids else None
        data_dict["encoder_image_slot_ids"] = torch.tensor(slot_ids, dtype=torch.long)

    def __call__(self, data_dict: dict) -> dict:
        input_caption = data_dict[self.input_keys[0]]

        if isinstance(input_caption, dict):
            # Encode dict into a json string. This json string is then passed to the transformer tokenizer.
            input_caption = json.dumps(input_caption)
            data_dict[self.input_keys[0]] = input_caption

        dropped = False
        if self.cfg_dropout_rate > 0:
            # If CFG is used, randomly dropout the input caption
            # We dropout the input caption by replacing it with an empty string
            if random.random() < self.cfg_dropout_rate:
                input_caption = ""
                data_dict[self.input_keys[0]] = input_caption
                dropped = True

        n_latent = 0
        if self._latent_action is not None and not dropped:
            from cosmos_framework.data.generator.action.latent_action_prompt import (
                DECODER_LATENT_MARKER,
                QWEN3VL_VOCAB as _vocab,
            )

            present = data_dict.get("latent_action_present", True)
            if isinstance(present, torch.Tensor):
                present = bool(present.reshape(-1)[0].item())
            if present:
                n_latent = int(self._latent_action.get("num_latent_tokens", 1))
                input_caption = (
                    input_caption + DECODER_LATENT_MARKER + _vocab.latent_pad * n_latent
                )

        text_ids = self._processor.tokenize_text(
            input_caption,
            is_video=False,
            use_system_prompt=self.use_system_prompt,
        )
        text_ids = text_ids[
            :_MAX_NUM_TOKENS
        ]  # truncate the text ids to the maximum number of tokens
        if n_latent:
            got = sum(1 for t in text_ids if t == _vocab.latent_pad_id)
            if got != n_latent:
                raise ValueError(
                    f"latent action: {n_latent} placeholders were injected but {got} survived "
                    f"tokenization/truncation at {_MAX_NUM_TOKENS} tokens. The encoder would emit "
                    f"{n_latent} embeddings for {got} slots."
                )
        data_dict[self.output_keys[0]] = torch.tensor(text_ids)  # [N_tokens]

        if self._latent_action is not None:
            data_dict["caption_dropped"] = torch.tensor(bool(dropped))
            data_dict["latent_action_present"] = torch.tensor(bool(n_latent))
            self._encode_latent_action(data_dict)

        return data_dict


_SYSTEM_PROMPT_IMAGE_EDITING = (
    "You are a helpful assistant who will edit images based on the user's instructions."
)

_SYSTEM_PROMPT_TRANSFER = "You are a helpful assistant that generates images or videos following the user's instructions and control signals (edge maps, blur, depth, or segmentation)."

_SYSTEM_PROMPTS = {
    "editing": _SYSTEM_PROMPT_IMAGE_EDITING,
    "transfer": _SYSTEM_PROMPT_TRANSFER,
}


class TextTokenizerTransformForEditing(Augmentor):
    """Tokenizer augmentor for interleaved tasks: image editing or transfer (control-conditioned generation).

    Uses a task-specific system prompt. Pass args["task"] = "editing" (default) or "transfer".
    """

    def __init__(
        self,
        input_keys: list,
        output_keys: Optional[list] = None,
        args: Optional[dict] = None,
    ) -> None:
        super().__init__(input_keys, output_keys, args)

        tokenizer_config = self.args["tokenizer_config"]
        self.cfg_dropout_rate = self.args.get("cfg_dropout_rate", 0.0)
        task = self.args.get("task", "editing")
        self._system_prompt = _SYSTEM_PROMPTS.get(task, _SYSTEM_PROMPTS["editing"])

        self._processor = lazy_instantiate(tokenizer_config)

    def __call__(self, data_dict: dict) -> dict | None:
        input_caption = data_dict.get(self.input_keys[0], "")
        if isinstance(input_caption, dict):
            input_caption = json.dumps(input_caption)
            data_dict[self.input_keys[0]] = input_caption
        if self.cfg_dropout_rate > 0 and random.random() < self.cfg_dropout_rate:
            input_caption = ""
            data_dict[self.input_keys[0]] = input_caption
        text_ids = self._processor.tokenize_text(
            input_caption, system_prompt=self._system_prompt
        )
        data_dict[self.output_keys[0]] = torch.tensor(text_ids)  # [N_tokens]
        return data_dict


class TextTokenizerTransformForTransfer(TextTokenizerTransformForEditing):
    """Tokenizer augmentor for transfer (control-conditioned) generation. Uses transfer system prompt."""

    def __init__(
        self,
        input_keys: list,
        output_keys: Optional[list] = None,
        args: Optional[dict] = None,
    ) -> None:
        args = dict(args) if args else {}
        args["task"] = "transfer"
        super().__init__(input_keys, output_keys, args)
