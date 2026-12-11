# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The LAXE codec served on its 66-channel DROID action head (Cosmos3-Nano world action model).

Two operations, both on a 17-frame window of the three DROID-style cameras:

* ``encode``: the codec's encoder maps the window s-16..s to a latent z ([K, 4096]); this
  re-encodes the previous latent fed to the policy.
* ``decode``: the decoder generates the 16-step action chunk from the current observation (frame
  0 of the canvas), row 0 of the current state (``droid_actions``) and a supplied latent z, which
  replaces the encoder's output inside the model.

Before the model loads, the checkpoint's training ``config.yaml`` must record the action layout this
server serves (``checkpoint_layout.check_served_checkpoint``): the DROID member's layout version,
domain, domain id, width, and normaliser (the sha256 of the stats file served here), plus
``max_action_dim`` 96.
"""

from __future__ import annotations

import gc
import importlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from laxe_server.droid_actions import check_layout_constants, DOMAIN, row0_and_valid
from laxe_server.protocol import DROID_ACTION_WIDTH, VIEWS

MEMBER = "droid"
STATS_DIR_ENV = "LAXE_ACTION_STATS_DIR"
# The DROID stats file names, in the order the stats resolver tries them.
STATS_NAMES = ("droid_aligned_stats.json",)
CODEC_RECIPE = (
    "cosmos_framework.configs.base.experiment.action.posttrain_config.laxe_codec"
)
# Recipe keys the transform takes from the model or sets explicitly, not from the dataset node.
_NOT_FORWARDED = {"cfg_dropout_rate", "max_action_dim"}


def resolve_stats_file(stats_dir: str) -> Path:
    """The DROID normaliser stats file in ``stats_dir`` (default ``$LAXE_ACTION_STATS_DIR``)."""
    root = stats_dir or os.environ.get(STATS_DIR_ENV, "")
    if not root:
        raise SystemExit(
            f"--stats-dir (or {STATS_DIR_ENV}) is required: the directory holding the fitted "
            f"{STATS_NAMES[-1]} the decoder was trained with"
        )
    for name in STATS_NAMES:
        path = Path(root).expanduser() / name
        if path.is_file():
            return path
    raise SystemExit(f"{root} holds none of {list(STATS_NAMES)}")


def load_stats(path: Path) -> dict[str, torch.Tensor]:
    """``block_affine`` scale / offset of a DROID stats file."""
    raw = json.loads(path.read_text())
    if raw.get("method") != "block_affine":
        raise SystemExit(f"{path}: the DROID stats must be block_affine")
    if int(raw.get("action_dim", -1)) != DROID_ACTION_WIDTH:
        raise SystemExit(
            f"{path} is {raw.get('action_dim')} wide, the {DOMAIN} head is {DROID_ACTION_WIDTH}"
        )
    return {
        "scale": torch.tensor(raw["scale"], dtype=torch.float32),
        "offset": torch.tensor(raw["offset"], dtype=torch.float32),
    }


def served_normalizer(path: Path) -> dict[str, Any]:
    """The normaliser record of the served stats file, as a training run records it (``repo_stats`` + sha256)."""
    from cosmos_framework.data.generator.action.checkpoint_layout import (
        normalizer_identity,
    )

    return normalizer_identity(
        MEMBER,
        action_normalization="block_affine",
        dataset_kwargs={"action_stats_path": str(path)},
    )


def check_checkpoint(
    checkpoint: str, checkpoint_config: str, normalizer: dict[str, Any]
) -> dict[str, Any]:
    """Refuse a checkpoint whose recorded layout, domain, width, normaliser, or max_action_dim disagrees."""
    from cosmos_framework.data.generator.action.checkpoint_layout import (
        check_served_checkpoint,
        CheckpointLayoutError,
    )

    try:
        record = check_served_checkpoint(
            checkpoint,
            domain_name=DOMAIN,
            checkpoint_config=checkpoint_config or None,
            normalizers={MEMBER: normalizer},
            where="laxe_server",
        )
    except CheckpointLayoutError as exc:
        raise SystemExit(f"decoder checkpoint refused: {exc}") from None
    if record is None:
        raise SystemExit(f"{checkpoint}: no action layout record")
    return record


def install_eval_setup_overrides(use_ema: bool) -> None:
    """Inference setup used for serving: no guardrails, no torch.compile, EMA or raw weights."""
    from cosmos_framework.inference import args as inference_args

    orig = inference_args.OmniSetupOverrides.build_setup

    def build_setup(self):  # noqa: ANN001, ANN202
        s = orig(self)
        s.guardrails = False
        s.use_torch_compile = False
        s.use_ema_weights = use_ema
        return s

    inference_args.OmniSetupOverrides.build_setup = build_setup


class _Substitute:
    """Replace the encoder's output with a given latent without running the encoder."""

    def __init__(self, encoder: Any, z: np.ndarray) -> None:
        self.encoder = encoder
        t = torch.as_tensor(np.asarray(z, dtype=np.float32))
        self.z = t[None] if t.dim() == 2 else t
        self.replaced = 0

    def __enter__(self) -> _Substitute:
        self._orig = self.encoder.forward

        def forward(lm: Any, inputs: Any, target_dtype: Any, varlen: Any = None):
            batch_size = (
                int(varlen.n_samples)
                if varlen is not None
                else int(inputs.prompt_ids.shape[0])
            )
            device = inputs.prompt_ids.device
            k = int(self.encoder.num_latent_tokens)
            d = int(self.encoder.hidden_size)
            expected = (batch_size, k, d)
            new_z = (
                self.z
                if self.z.shape[0] == batch_size
                else self.z.expand(batch_size, -1, -1)
            )
            if tuple(new_z.shape) != expected:
                raise ValueError(
                    f"latent {tuple(new_z.shape)} != encoder output {expected}"
                )
            kept = torch.ones(batch_size, dtype=torch.bool, device=device)
            self.replaced += 1
            return new_z.to(device=device, dtype=target_dtype), kept, {}

        self.encoder.forward = forward
        return self

    def __exit__(self, *exc: Any) -> None:
        try:
            del self.encoder.forward
        except AttributeError:
            self.encoder.forward = self._orig


class LaxeDecoder:
    def __init__(
        self,
        checkpoint: str,
        experiment: str,
        *,
        stats_dir: str,
        checkpoint_config: str = "",
        use_ema: bool = True,
        use_encoder: bool = False,
        num_steps: int = 1,
        guidance: float = 1.0,
        vae_path: str = "",
    ) -> None:
        # The recipe reads the dataset roots and LAXE_ACTION_STATS_DIR from the environment.
        from cosmos_framework.configs.base.config import make_config
        from cosmos_framework.data.generator.action.checkpoint_layout import (
            SERVED_MAX_ACTION_DIM,
        )
        from cosmos_framework.data.generator.action.latent_action_prompt import (
            as_plain_dict,
        )
        from cosmos_framework.scripts.action_policy_server_robolab import (
            RobolabPolicyService,
            RobolabServerArgs,
        )
        from cosmos_framework.utils.config_helper import override

        check_layout_constants()
        self.width = DROID_ACTION_WIDTH
        self.num_steps = int(num_steps)
        self.guidance = float(guidance)
        self.stats_path = resolve_stats_file(stats_dir)
        self.norm_stats = load_stats(self.stats_path)
        self.normalizer = served_normalizer(self.stats_path)
        self.layout = check_checkpoint(checkpoint, checkpoint_config, self.normalizer)

        cfg = override(make_config(), ["--", f"experiment={experiment}"])
        node_key = str(importlib.import_module(CODEC_RECIPE)._MEMBERS[MEMBER].domain)
        ds_cfg = cfg.dataloader_train.dataloader.datasets[node_key]["dataset"]
        self.latent_cfg = as_plain_dict(ds_cfg.get("latent_action"))
        if not self.latent_cfg:
            raise SystemExit(
                f"{experiment}: the {node_key} node has no latent_action block"
            )
        frame_hw = self.latent_cfg["frame_hw"]

        overrides = []
        if vae_path:
            overrides.append(f"model.config.tokenizer.vae_path={vae_path}")
        install_eval_setup_overrides(use_ema)
        # The service builds the model; `decode` samples with its own steps and guidance and
        # with this service's shift.
        self.svc = RobolabPolicyService(
            RobolabServerArgs(
                checkpoint_path=checkpoint,
                experiment=experiment,
                experiment_overrides=overrides,
                allow_dcp_checkpoint=True,
                host="127.0.0.1",
                port=20086,
                num_steps=4,
                guidance=3.0,
                shift=5.0,
                seed=0,
                resolution=str(ds_cfg.get("resolution", "480")),
                image_height=int(frame_hw[0]),
                image_width=int(frame_hw[1]),
                action_chunk_size=int(ds_cfg.get("chunk_length", 16)),
                action_dim=self.width,
                conditioning_fps=float(ds_cfg.get("fps", 15.0)),
                domain_name=DOMAIN,
                checkpoint_config=checkpoint_config or None,
                served_normalizers={MEMBER: self.normalizer},
                use_state=True,
                history_length=1,
                decode_video=False,
            )
        )
        self.model = self.svc.model
        model_max = getattr(getattr(self.model, "config", None), "max_action_dim", None)
        if model_max != SERVED_MAX_ACTION_DIM:
            raise SystemExit(
                f"the built model's max_action_dim is {model_max!r}, the server serves {SERVED_MAX_ACTION_DIM}"
            )
        self.max_action_dim = int(model_max)
        self.shift = float(self.svc.cfg.shift)
        self.transform = self._build_transform(ds_cfg)
        self.encoder = next(
            m
            for n, m in self.model.named_modules()
            if n.split(".")[-1] == "latent_encoder"
        )
        self.use_encoder = bool(use_encoder)
        self.encoder_lm = getattr(self.encoder, "language_model", None)
        if not self.use_encoder:
            self._release_encoder_tower()
        self.view_fields = self._view_fields(ds_cfg)

    def _release_encoder_tower(self) -> None:
        """Drop the separate encoder tower from GPU memory when serving encoder-free."""
        for net_name in ("net", "net_ema"):
            net = getattr(self.model, net_name, None)
            enc = getattr(net, "latent_encoder", None)
            if enc is not None and getattr(enc, "language_model", None) is not None:
                enc.language_model = None
        if getattr(self.encoder, "language_model", None) is not None:
            self.encoder.language_model = None
        self.encoder_lm = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ setup helpers
    def _build_transform(self, ds_cfg: Any) -> Any:
        """The training-time action transform (prompt formatting, text tokenizer, encoder slots)."""
        import inspect

        from cosmos_framework.data.generator.action.transforms import (
            ActionTransformPipeline,
        )

        def g(key: str, default: Any) -> Any:
            v = ds_cfg.get(key, default)
            return default if v is None else v

        kwargs: dict[str, Any] = {
            "max_action_dim": self.max_action_dim,
            "cfg_dropout_rate": 0.0,
            "append_viewpoint_info": bool(g("append_viewpoint_info", True)),
            "append_duration_fps_timestamps": bool(
                g("append_duration_fps_timestamps", True)
            ),
            "append_resolution_info": bool(g("append_resolution_info", True)),
            "append_idle_frames": bool(g("append_idle_frames", False)),
            "format_prompt_as_json": bool(g("format_prompt_as_json", True)),
            "json_include_description": bool(g("json_include_description", False)),
            "json_resolution_source": str(g("json_resolution_source", "canvas")),
            "tokenizer_config": ds_cfg.get("tokenizer_config"),
            "latent_action": self.latent_cfg,
        }
        params = set(inspect.signature(ActionTransformPipeline.__init__).parameters) - {
            "self"
        }
        missing = sorted((set(ds_cfg.keys()) & params) - set(kwargs) - _NOT_FORWARDED)
        if missing:
            raise RuntimeError(
                f"recipe keys {missing} are not forwarded to the transform"
            )
        return ActionTransformPipeline(**kwargs)

    @staticmethod
    def _view_fields(ds_cfg: Any) -> dict[str, str]:
        """``viewpoint`` and the all-three-views description, generated by the dataset class."""
        from cosmos_framework.data.generator.action.datasets.droid_aligned_dataset import (
            DROIDAlignedDataset,
        )

        stub = object.__new__(DROIDAlignedDataset)
        stub._view_keep = (True, True, True)
        return {
            "viewpoint": str(ds_cfg.get("viewpoint", "concat_view")),
            "additional_view_description": stub._view_description(),
        }

    # ------------------------------------------------------------------ per-request pieces
    def row0(self, state: dict[str, Any]) -> tuple[torch.Tensor, np.ndarray]:
        """Normalised conditioning row 0 (66,) and its validity mask [1, 66]."""
        from cosmos_framework.data.generator.action.action_normalization import (
            normalize_action,
        )

        row, valid = row0_and_valid(state)
        norm = normalize_action(
            torch.from_numpy(np.ascontiguousarray(row, dtype=np.float32)),
            "block_affine",
            self.norm_stats,
        )
        return norm, valid

    def sample(
        self,
        frames: dict[str, np.ndarray],
        state: dict[str, Any],
        instruction: str,
        *,
        include_encoder_slots: bool = True,
    ) -> dict[str, Any]:
        """One DROID training-format sample for a live window.

        ``frames[v]`` is [T, H, W, 3] uint8. The decoder's video canvas carries only frame 0 (later
        frames are zeros), the action stream only row 0 (the current state); when
        ``include_encoder_slots`` is true, the encoder slots are built from all T frames of all
        three views.
        """
        from cosmos_framework.data.generator.action.datasets.droid_aligned_dataset import (
            _ENCODER_CAMERA_LABELS,
        )
        from cosmos_framework.data.generator.action.domain_utils import get_domain_id
        from cosmos_framework.data.generator.action.latent_action_slots import (
            build_encoder_slots,
        )
        from cosmos_framework.data.generator.action.view_composite import (
            composite_views,
        )

        if not instruction.strip():
            raise ValueError("empty instruction")
        n_frames = int(frames[VIEWS[0]].shape[0])
        if include_encoder_slots:
            chw = {
                v: torch.from_numpy(np.ascontiguousarray(frames[v]))
                .permute(0, 3, 1, 2)
                .float()
                / 255.0
                for v in VIEWS
            }
            comp0 = composite_views(
                chw[VIEWS[0]][:1], [chw[VIEWS[1]][:1], chw[VIEWS[2]][:1]]
            )
        else:
            chw0 = {
                v: torch.from_numpy(np.ascontiguousarray(frames[v][:1]))
                .permute(0, 3, 1, 2)
                .float()
                / 255.0
                for v in VIEWS
            }
            comp0 = composite_views(chw0[VIEWS[0]], [chw0[VIEWS[1]], chw0[VIEWS[2]]])
        _, c, h, w = comp0.shape
        video = torch.zeros((c, n_frames, h, w), dtype=torch.uint8)
        video[:, 0] = (comp0[0] * 255.0).clamp(0.0, 255.0).to(torch.uint8)
        action = torch.zeros(
            (n_frames, int(self.svc.cfg.action_dim)), dtype=torch.float32
        )
        row0, valid0 = self.row0(state)
        action[0] = row0
        sample: dict[str, Any] = {
            "ai_caption": instruction,
            "video": video,
            "action": action,
            "conditioning_fps": torch.tensor(
                self.svc.cfg.conditioning_fps, dtype=torch.long
            ),
            "mode": "wam",
            "domain_id": torch.tensor(get_domain_id(DOMAIN), dtype=torch.long),
            "idle_frames": torch.tensor(0, dtype=torch.long),
            **self.view_fields,
            "action_valid": torch.from_numpy(np.repeat(valid0[:1], n_frames, axis=0)),
            "latent_action_present": torch.tensor(True),
        }
        if include_encoder_slots:
            sample.update(
                build_encoder_slots(
                    self.latent_cfg,
                    chw,
                    core_key=VIEWS[0],
                    aux_keys=(VIEWS[1], VIEWS[2]),
                    camera_labels=_ENCODER_CAMERA_LABELS,
                    episode_idx=0,
                    start=0,
                    epoch=0,
                    dataset_name=MEMBER,
                    keep_view_override=[True, True, True],
                )
            )
        return sample

    def _dummy_encoder_inputs(self) -> Any:
        """Minimal placeholder inputs for decode-only substitution (the encoder never runs)."""
        from cosmos_framework.model.generator.mot.latent_action_encoder import (
            LatentEncoderInputs,
        )

        device = next(self.encoder.parameters()).device
        return LatentEncoderInputs(
            prompt_ids=torch.zeros((1, 1), dtype=torch.long, device=device),
            pixel_values=None,
            image_grid_thw=None,
            image_sample_ids=None,
            image_slot_ids=None,
            slot_roles=torch.zeros((1, 1), dtype=torch.long, device=device),
            prompt_lens=(1,),
        )

    def _batch(
        self,
        sample: dict[str, Any],
        k: int,
        *,
        collect_encoder_inputs: bool = True,
    ) -> tuple[dict[str, Any], Any]:
        """Run the transform, re-append the latent marker + K pads, collect encoder inputs."""
        from cosmos_framework.data.generator.action.latent_action_prompt import (
            DECODER_LATENT_MARKER,
            LATENT_PAD,
        )
        from cosmos_framework.scripts.action_policy_server_robolab import (
            _build_data_batch_from_sample,
        )

        out = self.transform(dict(sample), self.svc.cfg.resolution)
        if isinstance(out.get("ai_caption"), dict):
            out["ai_caption"] = json.dumps(out["ai_caption"])
        cap = out.get("ai_caption", "")
        if DECODER_LATENT_MARKER not in cap:
            out["ai_caption"] = cap + DECODER_LATENT_MARKER + LATENT_PAD * k
        batch = _build_data_batch_from_sample(out)
        if not collect_encoder_inputs:
            return batch, self._dummy_encoder_inputs()
        encoder_inputs = self.model._collect_latent_encoder_inputs(batch, None)
        if encoder_inputs is None:
            raise RuntimeError("the transform produced no encoder inputs")
        return batch, encoder_inputs

    # ------------------------------------------------------------------ operations
    def encode(
        self,
        frames: dict[str, np.ndarray],
        state: dict[str, Any],
        instruction: str,
        k: int,
    ) -> np.ndarray:
        """Window s-16..s -> z [K, 4096] float32, from the loaded checkpoint's encoder (bf16)."""
        from dataclasses import fields, replace

        if not self.use_encoder:
            raise RuntimeError(
                "encoder is disabled; start the server with --use-encoder to re-encode windows"
            )
        _, enc_in = self._batch(
            self.sample(frames, state, instruction, include_encoder_slots=True),
            k,
            collect_encoder_inputs=True,
        )
        device = next(self.encoder.parameters()).device
        enc_in = replace(
            enc_in,
            **{
                f.name: getattr(enc_in, f.name).to(device)
                for f in fields(enc_in)
                if isinstance(getattr(enc_in, f.name, None), torch.Tensor)
            },
        )
        varlen = None
        if bool(getattr(self.encoder.spec, "packed", False)):
            from cosmos_framework.model.generator.mot.latent_action_encoder import (
                pack_latent_encoder_inputs,
            )

            enc_in, varlen = pack_latent_encoder_inputs(enc_in)
        z, _kept, _diag = self.encoder(self.encoder_lm, enc_in, torch.bfloat16, varlen)
        if z.dim() != 3 or int(z.shape[0]) != 1:
            raise RuntimeError(f"encoder returned {tuple(z.shape)} for one window")
        return np.asarray(z[0].float().cpu(), dtype=np.float32)

    def decode(
        self,
        z: np.ndarray,
        frames: dict[str, np.ndarray],
        state: dict[str, Any],
        instruction: str,
        seed: int,
    ) -> np.ndarray:
        """Latent z [K, 4096] + window -> un-normalised DROID actions [T-1, 66] float32."""
        from cosmos_framework.data.generator.action.action_normalization import (
            denormalize_action,
        )

        z = np.asarray(z, dtype=np.float32)
        batch, encoder_inputs = self._batch(
            self.sample(frames, state, instruction, include_encoder_slots=False),
            int(z.shape[0]),
            collect_encoder_inputs=False,
        )
        orig_pack = self.model._pack_input_sequence
        had_own = "_pack_input_sequence" in vars(self.model)

        def pack(*a: Any, **kw: Any):
            ps = orig_pack(*a, **kw)
            idx = getattr(ps, "und_latent_indexes", None)
            if idx is not None and int(idx.numel()) > 0:
                ps.latent_encoder_inputs = encoder_inputs
            return ps

        self.model._pack_input_sequence = pack
        try:
            with _Substitute(self.encoder, z) as sub, torch.inference_mode():
                samples = self.model.generate_samples_from_batch(
                    batch,
                    guidance=self.guidance,
                    seed=[int(seed)],
                    num_steps=self.num_steps,
                    shift=self.shift,
                )
        finally:
            if had_own:
                self.model._pack_input_sequence = orig_pack
            else:
                del self.model._pack_input_sequence
        if sub.replaced == 0:
            raise RuntimeError("the latent was never substituted into the decoder")
        raw = samples["action"][0].detach().cpu().float().numpy()
        if raw.ndim != 2 or raw.shape[1] != self.width:
            raise ValueError(
                f"decoder returned {raw.shape}, expected [T, {self.width}]"
            )
        norm = raw[int(self.svc.cfg.history_length) :]
        return (
            denormalize_action(
                torch.from_numpy(np.ascontiguousarray(norm)),
                "block_affine",
                self.norm_stats,
            )
            .numpy()
            .astype(np.float32)
        )
