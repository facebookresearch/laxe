# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The latent policy (Xiaomi-Robotics-1 backbone): camera history + instruction + previous latent -> next latent.

The policy reads the last ``obs_history`` frames at stride ``obs_interval`` (4 @ 2: s-6, s-4, s-2,
s) of the three cameras, the instruction, and in its ``<state>`` slot the PREVIOUS chunk's latent
z(s-16) through ``prev_latent_projector`` (the learned ``prev_latent_placeholder`` when there is
none, i.e. on the first chunk of an episode). It returns z(s) [K, 4096].
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import yaml

# View order the policy's prompt was trained with.
POLICY_VIEWS = ("left", "right", "wrist")
POLICY_FRAME_HW = (288, 512)
MODEL_STATE_DIM = 60


@dataclass(frozen=True)
class _Sample:
    """The fields ``laxe_policy.tokenize_batch.tokenize_sample`` reads from a sample."""

    views: dict[str, list[np.ndarray]]
    instruction: str
    episode: str
    start: int
    z: np.ndarray
    prev_z: np.ndarray | None = None


def history_indices(step: int, length: int, interval: int) -> list[int]:
    """``length`` frame indices ending at ``step``, oldest first, clamped at 0."""
    return [max(0, step - i * interval) for i in range(length - 1, -1, -1)]


class LatentPolicy:
    def __init__(
        self,
        checkpoint: str,
        config_path: str,
        processor_dir: str,
        vlm_config: str = "Qwen/Qwen3-VL-4B-Instruct",
        attn: str = "flash_attention_2",
    ) -> None:
        with open(config_path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        mdl = dict(cfg["model"]["params"]["model"])
        data = (cfg.get("data") or {}).get("params") or {}
        self.n_latent = int(mdl.get("n_latent", 1))
        self.latent_dim = int(mdl.get("latent_dim", 4096))
        self.n_choices = int(mdl.get("n_choices", 1))
        self.max_length = int(data.get("max_length", 13000))
        self.obs_history = int(data.get("obs_history", 4))
        self.obs_interval = int(data.get("obs_interval", 2))
        if self.n_choices != 1:
            raise SystemExit("this server serves n_choices=1 policies")

        # Read by the Xiaomi-Robotics-1 model when it is built.
        os.environ["XR1_VLM_CONFIG"] = vlm_config
        os.environ["XR1_ATTN"] = attn
        os.environ["XR1_NUM_LATENT_TOKENS"] = str(self.n_latent)

        import laxe_policy.runner  # noqa: F401  (registers LaxePolicy with MIMODEL)
        from laxe_policy.tokenize_batch import build_processor
        from mibot.models import MIMODEL

        ckpt = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
        sd = {
            k[len("model.") :]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("model.")
        }
        if len(sd) != len(ckpt["state_dict"]):
            raise SystemExit("policy checkpoint has keys outside `model.`")
        model = MIMODEL.build(mdl)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise SystemExit(
                f"policy checkpoint mismatch: missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}"
            )
        del ckpt, sd
        if torch.cuda.is_available():
            model.cuda()
        model.eval()
        model.requires_grad_(False)
        self.model = model
        self.proc = build_processor(processor_dir, n_latent=self.n_latent)

    def predict(
        self,
        frames: dict[str, np.ndarray],
        instruction: str,
        episode: str,
        prev_latent: np.ndarray | None,
    ) -> np.ndarray:
        """``frames[v]``: [T, 288, 512, 3] uint8, oldest first, ending at the current observation."""
        from laxe_policy.datamodule import collate_latents
        from laxe_policy.runner import gather_rows, split_batch
        from laxe_policy.tokenize_batch import tokenize_sample

        step = int(np.asarray(frames[POLICY_VIEWS[0]]).shape[0]) - 1
        idx = history_indices(step, self.obs_history, self.obs_interval)
        views = {}
        for v in POLICY_VIEWS:
            picked = [np.ascontiguousarray(frames[v][i], dtype=np.uint8) for i in idx]
            if picked[0].shape[:2] != POLICY_FRAME_HW:
                raise ValueError(
                    f"view {v} is {picked[0].shape[:2]}, expected {POLICY_FRAME_HW}"
                )
            views[v] = picked
        sample = _Sample(
            views=views,
            instruction=str(instruction),
            episode=str(episode),
            start=step,
            z=np.zeros((self.n_latent, self.latent_dim), dtype=np.float32),
            prev_z=(
                None
                if prev_latent is None
                else np.asarray(prev_latent, dtype=np.float32)
            ),
        )
        state = torch.zeros((self.n_latent, MODEL_STATE_DIM), dtype=torch.float32)
        ts = tokenize_sample(
            self.proc, sample, state, n_state=self.n_latent, n_latent=self.n_latent
        )
        batch = collate_latents([ts], max_length=self.max_length, keep_floor=1.0)
        dev = next(self.model.parameters()).device
        batch = {
            k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()
        }
        m = self.model
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"
            ),
        ):
            inputs, rows, _target, _lengths = split_batch(batch)
            # <state> rows: previous latent through the projector; placeholder where absent.
            pz = batch["prev_z"].unsqueeze(1)
            ok = batch["prev_z_valid"].unsqueeze(1)
            p0 = next(m.prev_latent_projector.parameters())
            pz = pz.to(device=p0.device, dtype=p0.dtype)
            ph = m.prev_latent_placeholder.weight.to(device=p0.device, dtype=p0.dtype)
            miss = ~ok.to(device=pz.device, dtype=torch.bool)
            pz = torch.where(
                miss.view(*miss.shape, 1, 1).expand_as(pz),
                ph.view(1, 1, *ph.shape).expand_as(pz),
                pz,
            )
            state_embeds = m.prev_latent_projector(pz.flatten(0, 2))
            state_embeds = state_embeds.to(
                m.vlm.model.get_input_embeddings().weight.dtype
            )
            out = m.vlm(
                **inputs, state_embeds=state_embeds, use_cache=False, skip_logits=True
            )
            latent = m.latent_projector_choice(gather_rows(out.hidden_states, rows))
            z = latent.reshape(int(latent.shape[0]), self.n_choices, self.latent_dim)[
                :, 0
            ]
        if int(z.shape[0]) != self.n_latent:
            raise RuntimeError(
                f"policy returned {int(z.shape[0])} latent rows, expected {self.n_latent}"
            )
        return z[: self.n_latent].float().cpu().numpy()
