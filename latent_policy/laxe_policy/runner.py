# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The LAXE latent policy model: XR-1's backbone with a `<z_k>` readout head, and its training runner.

The previous window's extracted latent enters through the `<state>` rows of the prompt
(`prev_latent_projector`; a learned placeholder on an episode's first window). The hidden states
at the `<z_k>` rows are projected to the next latent and regressed onto the target latent.
"""

from __future__ import annotations

import os
from importlib import import_module
from typing import Any

import torch
import torch.nn as nn
from laxe_policy.latent_tokens import ENV_VAR as LATENT_K_ENV_VAR, NUM_LATENT_TOKENS

# Parameters that receive no gradient: XR-1's action-diffusion pathway and frozen embeddings.
FROZEN_PREFIXES: tuple[str, ...] = (
    "dit.",
    "state_projector.",
    "action_projector.",
    "action_output_layer.",
    "t_embedder.",
    "t_projector.",
    "sink.",
    "action_projector_choice.",
    "vlm.model.action_embed",
    "vlm.model.language_model.embed_tokens",
    "vlm.lm_head",
)

# Parameters initialised fresh rather than loaded from the XR-1 checkpoint; they train at
# `head_lr_mult` times the base learning rate.
FRESH_PREFIXES: tuple[str, ...] = (
    "latent_projector_choice.",
    "score_projector_choice.",
    "state_projector_choice.",
    "vlm.model.z_embed",
    "vlm.model.score_embed",
    "prev_latent_projector.",
    "prev_latent_placeholder.",
)

# Frozen as well when `use_score_head` is false.
SCORE_PREFIXES: tuple[str, ...] = (
    "score_projector_choice.",
    "vlm.model.score_embed",
)


def is_fresh(name: str) -> bool:
    """Is this parameter randomly initialised rather than loaded from the checkpoint?"""
    return name.startswith(FRESH_PREFIXES)


def is_frozen(name: str) -> bool:
    return name.startswith(FROZEN_PREFIXES)


def build_latent_head(
    hidden_size: int, latent_dim: int, n_choices: int, projector_cls: Any
) -> nn.Module:
    """`hidden -> latent_dim * n_choices`, shaped like XR-1's `action_projector_choice`."""
    return nn.Sequential(
        projector_cls(hidden_size, hidden_size, num_layers=4),
        projector_cls(hidden_size, latent_dim * n_choices),
    )


class LatentLossMixin:
    """The latent loss, separate from the model so it can be tested without building one."""

    n_choices: int = 1
    latent_dim: int = 4096
    use_score_head: bool = False
    loss_type: str = "mse"

    def latent_loss(
        self,
        latent_pred: torch.Tensor,
        score_pred: torch.Tensor,
        target: torch.Tensor,
        lengths: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """XR-1's choice loss with the action chunk replaced by the latent block.

        Each sample's `n_choices` candidates are scored by their mean error (`l1` or `mse`)
        against the target; the best candidate's error is the latent loss, and the score head
        regresses every candidate's error.
        """
        if sum(lengths) != latent_pred.shape[0]:
            raise ValueError(
                f"latent rows {latent_pred.shape[0]} != sum(lengths) {sum(lengths)}; the readout "
                "gathered a different number of rows than the collate reserved."
            )
        if len(lengths) != score_pred.shape[0]:
            raise ValueError(
                f"{len(lengths)} samples but {score_pred.shape[0]} score rows"
            )
        if lengths and len(set(lengths)) == 1 and lengths[0] > 0:
            b, k, c = len(lengths), lengths[0], self.n_choices
            pred = latent_pred.reshape(b, k, c, -1).transpose(1, 2)
            tgt = target.reshape(b, 1, k, -1)
            d = pred.float() - tgt.float()
            e = d.abs() if self.loss_type == "l1" else d.pow(2)
            err = e.reshape(b, c, -1).mean(dim=-1)
            win = err.argmin(dim=1)
            self._last_winners = win.detach()
            latent_term = err.gather(1, win[:, None]).squeeze(1).mean()
            if not self.use_score_head:
                return latent_term, torch.zeros(
                    (), device=latent_term.device, dtype=latent_term.dtype
                )
            score_term = ((score_pred.float() - err.detach()) ** 2).mean(dim=1).mean()
            return latent_term, score_term

        losses, score_losses, winners = [], [], []
        start = 0
        for i, length in enumerate(lengths):
            end = start + length
            pred = (
                latent_pred[start:end]
                .reshape(length, self.n_choices, -1)
                .transpose(0, 1)
            )
            tgt = target[start:end].unsqueeze(0).repeat(self.n_choices, 1, 1)
            d = pred.float() - tgt.float()
            e = d.abs() if self.loss_type == "l1" else d.pow(2)
            err = e.reshape(self.n_choices, -1).mean(dim=-1)
            winner = err.argmin()
            losses.append(err[winner])
            if self.use_score_head:
                score_losses.append(
                    ((score_pred[i].float() - err.detach()) ** 2).mean()
                )
            winners.append(winner.detach())
            start = end
        self._last_winners = torch.stack(winners) if winners else None
        latent_term = torch.stack(losses).mean()
        if not self.use_score_head:
            return latent_term, torch.zeros(
                (), device=latent_term.device, dtype=latent_term.dtype
            )
        return latent_term, torch.stack(score_losses).mean()


SCORE_ID = 151669


def tensorise_stats(stats: dict) -> dict:
    """Scalar stats as 0-d tensors, because the loss dict's consumer calls `.detach()` on them."""
    return {
        k: torch.as_tensor(float(v))
        for k, v in (stats or {}).items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }


def split_batch(batch: dict) -> tuple[dict, list[list[int]], torch.Tensor, list[int]]:
    """Separate the backbone inputs from the supervision the collate carries alongside them."""
    b = dict(batch)
    rows = b.pop("latent_rows")
    if "latent_target" not in b:
        raise ValueError(
            "the batch carries no `latent_target`; `collate_latents` always supplies it."
        )
    target = b.pop("latent_target")
    lengths = b.pop("lengths")
    for key in ("keys", "collate_stats", "state", "prev_z", "prev_z_valid"):
        b.pop(key, None)
    if len(rows) != len(lengths):
        raise ValueError(f"{len(rows)} row groups but {len(lengths)} lengths")
    if sum(lengths) != target.shape[0]:
        raise ValueError(
            f"lengths sum to {sum(lengths)} but the target has {target.shape[0]} rows"
        )
    return b, rows, target, lengths


def score_rows(
    hidden: torch.Tensor, input_ids: torch.Tensor, n_expected: int
) -> torch.Tensor:
    """Hidden states at the `<score>` positions, one per sample."""
    ids = input_ids[0] if input_ids.dim() == 2 else input_ids
    h = hidden[0] if hidden.dim() == 3 else hidden
    mask = ids == SCORE_ID
    got = int(mask.sum())
    if got != n_expected:
        raise ValueError(
            f"{got} <score> rows in the packed sequence but {n_expected} samples."
        )
    return h[mask]


def gather_rows(hidden: torch.Tensor, rows: list[list[int]]) -> torch.Tensor:
    """Hidden states at the packed latent rows, flattened sample-major."""
    if hidden.dim() == 3:
        if hidden.shape[0] != 1:
            raise ValueError(
                f"expected a packed sequence [1, T, H], got batch {hidden.shape[0]}"
            )
        hidden = hidden[0]
    flat = [r for sample in rows for r in sample]
    if not flat:
        raise ValueError("no latent rows to gather")
    if max(flat) >= hidden.shape[0]:
        raise ValueError(
            f"latent row {max(flat)} is past the packed sequence ({hidden.shape[0]} tokens)"
        )
    return hidden[torch.as_tensor(flat, device=hidden.device, dtype=torch.long)]


def set_vit_gradient_checkpointing(visual: Any, enabled: bool) -> None:
    """Turn the vision tower's gradient checkpointing off when `enabled` is false, and verify it."""
    if enabled:
        return
    disable = getattr(visual, "gradient_checkpointing_disable", None)
    if disable is None:
        raise AttributeError(
            "the vision tower has no `gradient_checkpointing_disable`, but XR-1 enables "
            "gradient checkpointing on it, so `vit_gradient_checkpointing=false` cannot be "
            "applied."
        )
    disable()
    still_on = [
        n
        for n, m in visual.named_modules()
        if getattr(m, "gradient_checkpointing", False)
    ]
    if still_on:
        raise RuntimeError(
            f"{len(still_on)} vision modules still have `gradient_checkpointing` set after "
            f"disable() (e.g. {still_on[:3]})."
        )


try:
    from mibot.models import MIMODEL
    from mibot.models.runner.base_runner import BaseRunner
    from mibot.models.VLA.XR1 import Projector as _Projector, xr1 as _XR1Base

    @MIMODEL.register_module()
    class LaxePolicy(_XR1Base, LatentLossMixin):
        """XR-1's backbone with a `<z_k>` readout head and the previous latent as input."""

        def __init__(
            self,
            latent_dim: int = 4096,
            n_latent: int = NUM_LATENT_TOKENS,
            n_choices: int = 1,
            use_score_head: bool = False,
            loss_type: str = "mse",
            ffn_gradient_checkpointing: bool = True,
            vit_gradient_checkpointing: bool = True,
            **kwargs: Any,
        ) -> None:
            kwargs.setdefault("async_train", False)
            super().__init__(
                ffn_gradient_checkpointing=ffn_gradient_checkpointing, **kwargs
            )
            set_vit_gradient_checkpointing(
                self.vlm.model.visual, vit_gradient_checkpointing
            )
            self.latent_dim = int(latent_dim)
            self.n_latent = int(n_latent)
            if self.n_latent != NUM_LATENT_TOKENS:
                raise ValueError(
                    f"K disagrees between the config and the environment: "
                    f"model.params.model.n_latent={self.n_latent} but "
                    f"{LATENT_K_ENV_VAR}={os.environ.get(LATENT_K_ENV_VAR) or '<unset>'} "
                    f"resolves to {NUM_LATENT_TOKENS}. Set both: "
                    f"`{LATENT_K_ENV_VAR}={self.n_latent}` in the environment and "
                    f"`data.params.n_latent={self.n_latent} "
                    f"model.params.model.n_latent={self.n_latent}` in the overrides."
                )
            z_rows = int(self.vlm.model.z_embed.num_embeddings)
            if z_rows != self.n_latent:
                raise ValueError(
                    f"the XR-1 backbone sized its `<z_k>` table for {z_rows} tokens but the "
                    f"policy uses K={self.n_latent}: {LATENT_K_ENV_VAR} differed when the "
                    f"backbone was imported. Set {LATENT_K_ENV_VAR}={self.n_latent} before "
                    "importing it."
                )
            self.n_choices = int(n_choices)
            self.use_score_head = bool(use_score_head)
            if loss_type not in ("l1", "mse"):
                raise ValueError(f"loss_type must be 'l1' or 'mse', got {loss_type!r}")
            self.loss_type = str(loss_type)
            hidden = self.vlm.config.text_config.hidden_size

            # The backbone and every head below train in float32.
            self.to(torch.float32)

            self.latent_projector_choice = build_latent_head(
                hidden, self.latent_dim, self.n_choices, projector_cls=_Projector
            )
            self.prev_latent_projector = _Projector(
                self.latent_dim, hidden, num_layers=2
            )
            self.prev_latent_placeholder = torch.nn.Embedding(
                self.n_latent, self.latent_dim
            )
            torch.nn.init.normal_(self.prev_latent_placeholder.weight, std=0.02)
            self.state_projector_choice.requires_grad_(False)

        SEGMENTED_ATTN = ("flash_attention_2", "flash_attention_3")

        def _assert_attention_respects_packing(self, n_samples: int) -> None:
            impl = getattr(
                self.vlm.config, "_attn_implementation", None
            ) or os.environ.get("XR1_ATTN", "flash_attention_2")
            if n_samples > 1 and impl not in self.SEGMENTED_ATTN:
                raise RuntimeError(
                    f"attention implementation {impl!r} does not honour `cu_seq_lens_*`, and this "
                    f"batch packs {n_samples} samples into one sequence, so samples would attend "
                    "to each other. Use XR1_ATTN=flash_attention_2, or pack one sample per "
                    "sequence."
                )

        def _assert_state_slots(self, state_embeds: Any, state: Any) -> None:
            """One projected row per reserved `<state>` token."""
            want = int(state.shape[0]) * int(state.shape[1])
            got = int(state_embeds.shape[0])
            if got != want:
                raise ValueError(
                    f"the previous-latent projection produced {got} rows for {want} reserved "
                    f"<state> slots (batch {int(state.shape[0])} x {int(state.shape[1])} rows); "
                    f"each sample needs K={self.n_latent} rows."
                )

        def _prev_latent_embeds(self, batch: dict, state: Any) -> Any:
            """`prev_z` `[B, K, D]` -> `[B*K, hidden]`, the placeholder where `prev_z_valid` is False."""
            prev_z = batch.get("prev_z")
            prev_ok = batch.get("prev_z_valid")
            if prev_z is None or prev_ok is None:
                raise ValueError(
                    "the batch carries no `prev_z`/`prev_z_valid`; `collate_latents` "
                    "supplies both."
                )
            if int(prev_z.shape[1]) != self.n_latent:
                raise ValueError(
                    f"prev_z is {tuple(prev_z.shape)}, so its K is {int(prev_z.shape[1])} "
                    f"while the model expects {self.n_latent}."
                )
            prev_z = prev_z.unsqueeze(1)
            prev_ok = prev_ok.unsqueeze(1)
            _sp = next(self.prev_latent_projector.parameters())
            prev_z = prev_z.to(device=_sp.device, dtype=_sp.dtype)
            miss = ~prev_ok.to(device=prev_z.device, dtype=torch.bool)
            ph = self.prev_latent_placeholder.weight.to(
                device=_sp.device, dtype=_sp.dtype
            )
            prev_z = torch.where(
                miss.view(*miss.shape, 1, 1).expand_as(prev_z),
                ph.view(1, 1, *ph.shape).expand_as(prev_z),
                prev_z,
            )
            state_embeds = self.prev_latent_projector(prev_z.flatten(0, 2))
            self._assert_state_slots(state_embeds, state)
            return state_embeds

        def forward(self, batch: dict, return_loss: bool = False) -> Any:
            state = batch.get("state")
            collate_stats = batch.get("collate_stats") or {}
            inputs, rows, target, lengths = split_batch(batch)
            self._assert_attention_respects_packing(len(lengths))
            if state is None:
                raise ValueError(
                    "the batch carries no `state`, but the prompt reserves <state> rows; "
                    "`collate_latents` supplies it."
                )
            state_embeds = self._prev_latent_embeds(batch, state)
            _emb_dtype = self.vlm.model.get_input_embeddings().weight.dtype
            if state_embeds.dtype != _emb_dtype:
                state_embeds = state_embeds.to(_emb_dtype)
            out = self.vlm(
                **inputs,
                state_embeds=state_embeds,
                use_cache=False,
                skip_logits=True,
            )
            hidden = out.hidden_states
            latent_pred = self.latent_projector_choice(gather_rows(hidden, rows))
            score_pred = self.score_projector_choice(
                score_rows(hidden, inputs["input_ids"], len(lengths))
            )
            if not return_loss:
                return latent_pred
            loss_latent, loss_score = self.latent_loss(
                latent_pred,
                score_pred,
                target.to(latent_pred.device),
                lengths,
            )
            if self.use_score_head:
                total = 0.5 * loss_latent + 0.5 * loss_score
            else:
                total = loss_latent
            out_dict = {
                "loss": total,
                "loss_latent": loss_latent,
                "loss_score": loss_score,
            }
            out_dict.update(self.readout_diagnostics(latent_pred, target))
            out_dict.update(tensorise_stats(collate_stats))
            return out_dict

        def readout_diagnostics(
            self, latent_pred: torch.Tensor, target: torch.Tensor
        ) -> dict:
            """Logged readout statistics: candidate usage and the first candidate's error."""
            with torch.no_grad():
                out: dict = {}
                w = getattr(self, "_last_winners", None)
                if w is not None and w.numel():
                    counts = torch.bincount(
                        w.flatten(), minlength=self.n_choices
                    ).float()
                    p_w = counts / counts.sum().clamp(min=1)
                    nz = p_w[p_w > 0]
                    out["winner_entropy"] = -(nz * nz.log()).sum()
                    out["winner_frac_top"] = p_w.max()
                tgt = target.to(latent_pred.device).float()
                cand = latent_pred.reshape(
                    latent_pred.shape[0], self.n_choices, -1
                ).float()
                c0 = cand[:, 0]
                out.update(
                    {
                        "floor_predict_mean": tgt.abs().mean(),
                        "l1_cand0": (c0 - tgt).abs().mean(),
                        "cos_cand0": torch.nn.functional.cosine_similarity(
                            c0, tgt, dim=-1
                        ).mean(),
                        "pred_absmean": cand.abs().mean(),
                        "tgt_absmean": tgt.abs().mean(),
                    }
                )
                return out

    @MIMODEL.register_module()
    class LatentPolicyRunner(BaseRunner):
        """`BaseRunner` that starts from the XR-1 checkpoint and trains the policy's parameter groups."""

        # Parameters the XR-1 checkpoint does not carry: the policy's heads and `<z_k>` table, and
        # XR-1's training-only choice heads.
        ALLOWED_MISSING_PREFIXES = (
            "model.latent_projector_choice.",
            "model.vlm.model.z_embed.",
            "model.vlm.model.action_embed.",
            "model.vlm.model.score_embed.",
            "model.state_projector_choice.",
            "model.action_projector_choice.",
            "model.score_projector_choice.",
            "model.prev_latent_projector.",
            "model.prev_latent_placeholder.",
        )

        CORE_PREFIXES = ("model.vlm.model.language_model.", "model.dit.")

        def _assert_trainable_and_fp32(self) -> None:
            """The backbone must be float32 and receive gradient."""
            tower = self.model.vlm.model.language_model
            dtypes = {p.dtype for p in tower.parameters()}
            if dtypes != {torch.float32}:
                raise RuntimeError(
                    f"the backbone's parameters are {sorted(str(d) for d in dtypes)}, not "
                    "float32. With DDP + torch.optim.AdamW and no float32 master copy, updates "
                    "at lr 2e-5 round to zero for most weights."
                )
            n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            if n_train < 1_000_000_000:
                raise RuntimeError(
                    f"only {n_train / 1e9:.3f} B parameters require grad, but the policy "
                    "fine-tunes the whole backbone."
                )
            print(
                f"[model] trainable {n_train / 1e9:.3f} B, backbone dtype float32",
                flush=True,
            )

        def configure_model(self) -> None:
            self.model = MIMODEL.build(self._model)
            if not self._pretrained:
                raise RuntimeError(
                    "no `model.params.pretrained` set; the policy fine-tunes the XR-1 checkpoint."
                )
            ckpt = torch.load(
                self._pretrained, map_location="cpu", mmap=True, weights_only=False
            )
            info = self.load_state_dict(ckpt["module"], strict=False)
            unexpected = list(info.unexpected_keys)
            missing = [
                k
                for k in info.missing_keys
                if not k.startswith(self.ALLOWED_MISSING_PREFIXES)
            ]
            if unexpected or missing:
                raise RuntimeError(
                    "checkpoint does not match the configured model.\n"
                    f"  unexpected: {unexpected[:10]}\n"
                    f"  missing (beyond the allowed heads): {missing[:10]}\n"
                    "Only the policy's heads and `<z_k>` table, and XR-1's training-only choice "
                    "heads, may be missing."
                )
            loaded = set(ckpt["module"].keys())
            for pfx in self.CORE_PREFIXES:
                if not any(k.startswith(pfx) for k in loaded):
                    raise RuntimeError(
                        f"the checkpoint has no `{pfx}*` tensors, so it is not the XR-1 "
                        "checkpoint the policy starts from."
                    )
            self._freeze_gradient_free_modules()
            self._assert_trainable_and_fp32()
            n_new = len(info.missing_keys) - len(missing)
            print(
                f"[model] loaded {self._pretrained}: {len(loaded)} tensors from the checkpoint, "
                f"{n_new} freshly initialised (the policy's heads and <z_k> table, and XR-1's "
                "training-only choice heads)",
                flush=True,
            )

        SUMMED_ACROSS_RANKS = ("collate/decode_failed", "collate/dropped")

        def training_step(self, batch: Any, batch_idx: int) -> Any:
            """`BaseRunner.training_step`, plus the drop counters summed over all ranks."""
            out = super().training_step(batch, batch_idx)
            stats = (batch or {}).get("collate_stats") or {}
            for key in self.SUMMED_ACROSS_RANKS:
                if key in stats:
                    self.log(
                        f"train/{key}_total",
                        torch.as_tensor(float(stats[key]), device=self.device),
                        sync_dist=True,
                        reduce_fx="sum",
                    )
            return out

        def _freeze_gradient_free_modules(self) -> int:
            """`requires_grad_(False)` on every parameter the latent loss does not reach."""
            extra = (
                () if getattr(self.model, "use_score_head", True) else SCORE_PREFIXES
            )
            n = 0
            for name, param in self.model.named_parameters():
                if (is_frozen(name) or name.startswith(extra)) and param.requires_grad:
                    param.requires_grad_(False)
                    n += param.numel()
            total = sum(p.numel() for p in self.model.parameters())
            train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(
                f"[model] froze {n / 1e9:.3f} B gradient-free params; trainable "
                f"{train / 1e9:.3f} B of {total / 1e9:.3f} B",
                flush=True,
            )
            return n

        def configure_optimizers(self):
            """Four parameter groups: {base, fresh} x {decay, no-decay}, fresh at `head_lr_mult`."""
            cfg = dict(self._optimizer.get("params", {}))
            base_wd = float(cfg.get("weight_decay", 0.1))
            mult = float(cfg.pop("head_lr_mult", 5.0))
            base_lr = float(cfg.get("lr", 1.0))

            no_decay = ("bias", "norm", "ln", "rotary_emb", "adaln")

            buckets: dict[tuple[bool, bool], list] = {
                (False, False): [],
                (False, True): [],
                (True, False): [],
                (True, True): [],
            }
            counts = dict.fromkeys(buckets, 0)
            for name, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                nd = any(k in name.lower() for k in no_decay)
                fr = is_fresh(name)
                buckets[(fr, nd)].append(p)
                counts[(fr, nd)] += p.numel()

            groups = []
            for (fr, nd), params in buckets.items():
                if not params:
                    continue
                groups.append(
                    {
                        "params": params,
                        "weight_decay": 0.0 if nd else base_wd,
                        "lr": base_lr * (mult if fr else 1.0),
                    }
                )

            n_fresh = counts[(True, False)] + counts[(True, True)]
            n_base = counts[(False, False)] + counts[(False, True)]
            print(
                f"[optim] {len(groups)} param groups | base {n_base / 1e9:.3f} B @ x1 | "
                f"fresh {n_fresh / 1e6:.1f} M @ x{mult} | weight_decay {base_wd} "
                f"(excluded on {(counts[(False, True)] + counts[(True, True)]) / 1e6:.1f} M)",
                flush=True,
            )
            if n_fresh == 0:
                raise RuntimeError(
                    "no trainable parameter matched FRESH_PREFIXES, so the head multiplier would "
                    "do nothing. Update `laxe_policy.runner.FRESH_PREFIXES` to the module names."
                )

            module_name, class_name = self._optimizer["type"].rsplit(".", 1)
            optimizer = getattr(import_module(module_name), class_name)(groups, **cfg)
            scheduler = self.build_scheduler(self._scheduler, optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
            }

        def on_after_backward(self) -> None:
            """Once: check that the trainable set receives gradient and the frozen set does not."""
            if getattr(self, "_grad_flow_checked", False):
                return
            self._grad_flow_checked = True

            dead, leaked = [], []
            n_grad = 0
            for name, p in self.model.named_parameters():
                has = p.grad is not None and bool(p.grad.abs().sum() > 0)
                if p.requires_grad:
                    n_grad += p.numel() if has else 0
                    if not has:
                        dead.append(name)
                elif p.grad is not None:
                    leaked.append(name)

            if leaked:
                raise RuntimeError(
                    f"{len(leaked)} frozen parameters received a gradient, e.g. {leaked[:5]}. "
                    "The freeze list and the loss path disagree."
                )
            if dead:
                print(
                    f"[gradcheck] warning: {len(dead)} trainable params got no gradient on the "
                    f"first step, e.g. {dead[:8]}",
                    flush=True,
                )
            else:
                print(
                    f"[gradcheck] ok: every trainable param received a gradient "
                    f"({n_grad / 1e9:.3f} B), no frozen param did",
                    flush=True,
                )

except ImportError:
    LaxePolicy = None  # type: ignore[assignment,misc]
    LatentPolicyRunner = None  # type: ignore[assignment,misc]
