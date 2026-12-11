# Copyright (c) Meta Platforms, Inc. and affiliates.

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Load an action checkpoint for serving.

``RobolabPolicyService`` checks that a checkpoint was trained on the action layout and normalizer
statistics it is served with (``checkpoint_layout.check_served_checkpoint``), then builds the model
through ``OmniInference`` on a single rank. ``_build_data_batch_from_sample`` turns one transformed
sample into the batch layout ``generate_samples_from_batch`` takes.
"""

# Initialize the script runtime before any cosmos-framework imports.
from cosmos_framework.inference.common.init import init_script

init_script()

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pydantic
import torch
from cosmos_framework.data.generator.action.checkpoint_layout import (
    check_served_checkpoint,
)
from cosmos_framework.data.generator.joint_dataloader import IterativeJointDataLoader
from cosmos_framework.inference.args import OmniSetupArgs, OmniSetupOverrides
from cosmos_framework.inference.common.init import init_output_dir
from cosmos_framework.inference.inference import OmniInference
from cosmos_framework.scripts.action_policy_server_utils import (
    DEFAULT_FALLBACK_OUTPUT_DIR,
    disable_runtime_ema_for_frozen_config,
    maybe_init_distributed,
)
from cosmos_framework.utils import log

_DEFAULT_CONDITIONING_FPS = 15.0
_DEFAULT_ACTION_CHUNK_SIZE = 32
_DEFAULT_IMAGE_HEIGHT = 540
_DEFAULT_IMAGE_WIDTH = 640
_DEFAULT_ACTION_DIM = 8
_DEFAULT_ROBOLAB_OUTPUT_DIR = DEFAULT_FALLBACK_OUTPUT_DIR / "robolab"


def _validate_checkpoint(checkpoint_path: str, *, allow_dcp_checkpoint: bool) -> None:
    if checkpoint_path in OmniSetupOverrides.CHECKPOINTS:
        return
    if "://" in checkpoint_path:
        if allow_dcp_checkpoint:
            return
        raise ValueError(
            "RoboLab OSS serving expects a consolidated local safetensors checkpoint directory, not a DCP path. "
            "Run cosmos_framework.scripts.export_model first and pass the exported model directory, or pass "
            "--allow-dcp-checkpoint to opt into direct DCP loading."
        )

    checkpoint_dir = Path(checkpoint_path).expanduser().absolute()
    if (checkpoint_dir / "model").is_dir():
        checkpoint_dir = checkpoint_dir / "model"
    if any(checkpoint_dir.glob("*.distcp")):
        if allow_dcp_checkpoint:
            return
        raise ValueError(
            "RoboLab OSS serving expects a consolidated safetensors checkpoint, but found a DCP checkpoint. "
            "Run cosmos_framework.scripts.export_model first and pass the exported model directory, or pass "
            "--allow-dcp-checkpoint to opt into direct DCP loading."
        )
    has_config = (checkpoint_dir / "config.json").exists()
    has_consolidated_safetensors = any(checkpoint_dir.glob("*.safetensors"))
    has_diffusers_safetensors_index = (
        checkpoint_dir / "model.safetensors.index.json"
    ).exists()
    if (
        not checkpoint_dir.is_dir()
        or not has_config
        or not (has_consolidated_safetensors or has_diffusers_safetensors_index)
    ):
        raise ValueError(f"Invalid safetensors checkpoint directory: {checkpoint_dir}")


def _build_data_batch_from_sample(sample: dict[str, Any]) -> dict[str, Any]:
    data_batch: dict[str, Any] = {}
    for key, value in sample.items():
        if key in IterativeJointDataLoader._MULTI_ITEM_KEYS:
            data_batch[key] = [[value]]
        elif isinstance(value, torch.Tensor):
            data_batch[key] = [value.unsqueeze(0)]  # value: [...], batch item: [1,...]
        else:
            data_batch[key] = [value]
    return data_batch


ActionSpace = Literal["joint_pos", "midtrain"]


@dataclass(frozen=True)
class RobolabPolicyConfig:
    checkpoint_path: str
    domain_name: str
    decode_video: bool
    seed: int
    deterministic_seed: bool
    guidance: float
    num_steps: int
    shift: float
    conditioning_fps: float
    resolution: str | None
    action_chunk_size: int
    action_dim: int
    image_height: int = _DEFAULT_IMAGE_HEIGHT
    image_width: int = _DEFAULT_IMAGE_WIDTH
    action_space: ActionSpace = "joint_pos"
    use_state: bool = True
    history_length: int = 1


class RobolabServerArgs(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", use_attribute_docstrings=True)

    checkpoint_path: str
    """Codec iteration directory (DCP, contains ``model/``) with --allow-dcp-checkpoint, or a consolidated safetensors directory."""
    allow_dcp_checkpoint: bool = False
    """If set, allow direct DCP checkpoint loading instead of requiring a consolidated safetensors export."""
    experiment: str | None = None
    """Experiment the checkpoint was trained with, e.g. ``laxe_codec``."""
    experiment_overrides: list[str] = pydantic.Field(default_factory=list)
    """Hydra experiment overrides forwarded to OmniSetup for DCP checkpoint loading."""
    credential_path: str | None = None
    """Optional checkpoint object-store credential path for DCP/S3 loading."""

    port: int = 8000
    """Port of the calling server (recorded only)."""
    host: str = "127.0.0.1"
    """Host of the calling server (recorded only)."""
    domain_name: str = "droid_aligned"
    """Action domain name passed to get_domain_id()."""
    decode_video: bool = False
    """Whether the caller decodes the predicted rollout video."""

    output_dir: Path | None = None
    """Output directory for OmniInference. Defaults to /tmp/cosmos3_action_server/robolab."""
    sampler: Literal["unipc", "edm"] = "unipc"
    """Diffusion sampler used by OmniInference."""

    seed: int = 0
    """Base generation seed."""
    deterministic_seed: bool = False
    """Use the same seed for every request."""
    guidance: float = 3.0
    """Guidance scale for denoising."""
    num_steps: int = 4
    """Number of denoising steps."""
    shift: float = 5.0
    """UniPC sampler shift."""

    resolution: str | None = "480"
    """Action transform resolution tier."""
    conditioning_fps: float | None = _DEFAULT_CONDITIONING_FPS
    """Conditioning FPS."""
    action_chunk_size: int | None = _DEFAULT_ACTION_CHUNK_SIZE
    """Number of action steps to predict."""
    action_dim: int | None = _DEFAULT_ACTION_DIM
    """Raw action dimension."""
    image_height: int = _DEFAULT_IMAGE_HEIGHT
    """Per-view image height."""
    image_width: int = _DEFAULT_IMAGE_WIDTH
    """Per-view image width."""
    action_space: ActionSpace = "joint_pos"
    """Action representation recorded in the config."""
    use_state: bool = True
    """Whether the first action row contains the current state."""
    history_length: int = 1
    """State/history action rows to trim from the generated action output."""
    checkpoint_config: str | None = None
    """The training run's config.yaml (default: found beside the checkpoint); its recorded action layout is checked before the model loads."""
    aligned_members: list[str] | None = None
    """Datasets whose action head this service decodes (default: the dataset of --domain-name)."""
    served_normalizers: dict[str, dict[str, Any]] | None = None
    """Per dataset, the normalizer the caller normalizes with (default: the stats file in $LAXE_ACTION_STATS_DIR)."""


class RobolabPolicyService:
    def __init__(self, args: RobolabServerArgs) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required for OmniMoTModel inference in this repo."
            )
        _validate_checkpoint(
            args.checkpoint_path, allow_dcp_checkpoint=args.allow_dcp_checkpoint
        )
        self.checkpoint_layout = check_served_checkpoint(
            args.checkpoint_path,
            domain_name=args.domain_name,
            served_members=args.aligned_members,
            checkpoint_config=args.checkpoint_config,
            normalizers=args.served_normalizers,
            where="RobolabPolicyService",
        )
        maybe_init_distributed()

        setup_args = self._build_setup_args(args)
        log.info(
            f"[robolab-policy-server] loading model: checkpoint_path={setup_args.checkpoint_path!r} "
            f"config_file={setup_args.config_file!r} experiment={setup_args.experiment!r}"
        )
        pipe = OmniInference.create(setup_args)
        self.pipe: OmniInference = pipe
        self.model = pipe.model
        self.model.eval()
        assert isinstance(pipe.setup_args, OmniSetupArgs)
        self.setup_args: OmniSetupArgs = pipe.setup_args

        self.cfg = RobolabPolicyConfig(
            checkpoint_path=self.setup_args.checkpoint_path,
            domain_name=args.domain_name,
            decode_video=bool(args.decode_video),
            seed=int(args.seed),
            deterministic_seed=bool(args.deterministic_seed),
            guidance=float(args.guidance),
            num_steps=int(args.num_steps),
            shift=float(args.shift),
            conditioning_fps=float(args.conditioning_fps or _DEFAULT_CONDITIONING_FPS),
            resolution=args.resolution,
            action_chunk_size=int(args.action_chunk_size or _DEFAULT_ACTION_CHUNK_SIZE),
            action_dim=int(
                args.action_dim or (8 if args.action_space == "joint_pos" else 10)
            ),
            image_height=int(args.image_height),
            image_width=int(args.image_width),
            action_space=args.action_space,
            use_state=bool(args.use_state),
            history_length=int(args.history_length),
        )
        if self.cfg.history_length < (1 if self.cfg.use_state else 0):
            raise ValueError("--history-length must be >= 1 when --use-state is true")
        if self.cfg.image_height <= 0 or self.cfg.image_width <= 0:
            raise ValueError("--image-height and --image-width must be positive")
        log.info(
            f"[robolab-policy-server] ready domain={self.cfg.domain_name!r} resolution={self.cfg.resolution!r} "
            f"action_dim={self.cfg.action_dim} chunk={self.cfg.action_chunk_size} "
            f"history={self.cfg.history_length} use_state={self.cfg.use_state} "
            f"fps={self.cfg.conditioning_fps} guidance={self.cfg.guidance} "
            f"num_steps={self.cfg.num_steps} shift={self.cfg.shift}"
        )

    def _build_setup_args(self, args: RobolabServerArgs) -> OmniSetupArgs:
        setup_overrides: dict[str, Any] = {
            "checkpoint_path": args.checkpoint_path,
            "output_dir": args.output_dir or _DEFAULT_ROBOLAB_OUTPUT_DIR,
            "sampler": args.sampler,
        }
        if args.experiment is not None:
            setup_overrides["experiment"] = args.experiment
        if args.experiment_overrides:
            setup_overrides["experiment_overrides"] = list(args.experiment_overrides)
        if args.credential_path is not None:
            setup_overrides["credential_path"] = args.credential_path
        overrides = OmniSetupOverrides.model_validate(setup_overrides)
        setup_args = overrides.build_setup()
        init_output_dir(setup_args.output_dir)
        return disable_runtime_ema_for_frozen_config(setup_args)
