# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""``laxe_codec``: the LAXE latent action codec recipe.

One latent action encoder (Qwen3-VL-8B architecture) and the Cosmos3-Nano world action model as
decoder, trained jointly on clips whose actions are expressed in the shared aligned action layout
(``datasets/aligned_action.py``). The encoder maps a 17-frame clip to one latent token.

Each dataset reads its root from its own environment variable (``DROID_ROOT``, ``ROBOCASA_ROOT``,
...; see ``required_roots()``), and the EgoDex ghost masks from ``EGODEX_GHOST_MASK_DIR``.
``LAXE_SKIP_DATASETS`` (colon-separated dataset names) leaves datasets out of the mixture; the
remaining entries keep their weights, which the loader renormalizes.
"""

from __future__ import annotations

import importlib
import inspect
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from cosmos_framework.configs.base.experiment.action.posttrain_config.laxe_codec_base import (
    laxe_codec_base,
)
from cosmos_framework.data.generator.action.checkpoint_layout import (
    layout_record,
    member_domain,
    member_layout,
    normalizer_identity,
    plain,
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    ALIGNED_DOMAIN,
    ALIGNED_WIDTH,
)
from cosmos_framework.data.generator.action.domain_utils import (
    EMBODIMENT_TO_DOMAIN_ID,
    EMBODIMENT_TO_RAW_ACTION_DIM,
)
from cosmos_framework.data.generator.action.datasets.robotwin_lerobot_dataset import (
    HELDOUT_TASKS as _ROBOTWIN_HELDOUT_TASKS,
)
from cosmos_framework.data.generator.action.robotwin_timing import ROBOTWIN_PHYSICAL_FPS
from cosmos_framework.utils.lazy_config import LazyCall as L
from hydra.core.config_store import ConfigStore

cs = ConfigStore.instance()

_DATASETS_PKG = "cosmos_framework.data.generator.action.datasets."

# Action vectors are padded to this width; the padding is masked per sample by `raw_action_dim`.
MAX_ACTION_DIM: int = 96
# Rows of the per-domain action input/output layers. Domain ids are fixed per dataset
# (`domain_utils.py`), so this must match the checkpoint.
NUM_EMBODIMENT_DOMAINS: int = 64

EGODEX_GHOST_MASK_ENV = "EGODEX_GHOST_MASK_DIR"
SKIP_DATASETS_ENV = "LAXE_SKIP_DATASETS"
# Threads that build the children of a bucket in parallel.
_BUCKET_BUILD_THREADS = 4


@dataclass(frozen=True)
class CodecMember:
    """One dataset (or one bucket of datasets) of the mixture and its dataset-specific settings."""

    module: str
    cls: str
    # Environment variable holding the dataset root, and the dataset's directory below it.
    env: str
    # Key in `ALIGNED_DOMAIN` (`droid` -> `droid_aligned`).
    domain_key: str
    # Sampling weight of the entry when it is a top-level mixture entry.
    ratio: int
    # Number of auxiliary encoder views, or None for a member that cannot feed the encoder.
    num_aux_views: int | None
    # Per-camera frame size the dataset renders for the encoder.
    frame_hw: tuple[int, int] | None = None
    fps: float | tuple[float, ...] | None = None
    resolution: str = "480"
    # Extra keyword arguments for the member's dataset class.
    kwargs: dict[str, Any] = field(default_factory=dict)
    action_normalization: str | None = "block_affine"
    subdir: str = ""
    # Environment variable naming the EgoDex ghost-mask directory (EgoDex only).
    ghost_mask_env: str | None = None
    # Other environment variables the dataset reads (RoboTwin: its ARX-5 URDF).
    extra_env: tuple[str, ...] = ()
    # Directory names that hold the videos, and how deep below the root they may sit.
    video_dirnames: tuple[str, ...] = ("videos",)
    video_depth: int = 1
    # Glob for HDF5-embedded video episodes (checked instead of video_dirnames in HDF5 mode).
    hdf5_episode_glob: str | None = None
    # The root is a directory of LeRobot datasets, one bucket child per dataset.
    multi_repo: bool = False
    # Buckets only: the child labels, the member each label is built as, and the sub-directory of
    # that member's root it reads.
    bucket: tuple[str, ...] = ()
    bucket_members: dict[str, str] = field(default_factory=dict)
    bucket_subdirs: dict[str, str] = field(default_factory=dict)

    @property
    def is_bucket(self) -> bool:
        return bool(self.bucket)

    def member_for(self, label: str) -> str:
        """The member a bucket child is built as."""
        return self.bucket_members.get(label, label)

    @property
    def domain(self) -> str:
        return ALIGNED_DOMAIN.get(self.domain_key, f"{self.domain_key}_aligned")

    @property
    def width(self) -> int:
        if self.is_bucket:
            raise TypeError(
                f"{self.domain_key} is a bucket; ask its members for their widths"
            )
        return ALIGNED_WIDTH[self.domain]

    @property
    def encoder_capable(self) -> bool:
        return self.num_aux_views is not None

    def dataset_class(self) -> type:
        return getattr(importlib.import_module(_DATASETS_PKG + self.module), self.cls)


_MULTI_VIEW = dict(view_policy="single_or_all", p_single_view=0.3)

_MEMBERS: dict[str, CodecMember] = {
    "droid": CodecMember(
        module="droid_aligned_dataset",
        cls="DROIDAlignedDataset",
        env="DROID_ROOT",
        domain_key="droid",
        ratio=12,
        num_aux_views=4,
        frame_hw=(288, 512),
        fps=15.0,
        kwargs=dict(
            # Wrist + two exterior cameras composited into one canvas; with probability 0.3 a
            # sample shows a single randomly chosen camera.
            viewpoint="concat_view",
            view_size=(288, 512),
            # Successful episodes only.
            use_success_only=True,
            **_MULTI_VIEW,
        ),
    ),
    "robocasa365": CodecMember(
        module="robocasa365_aligned_dataset",
        cls="RoboCasa365AlignedDataset",
        env="ROBOCASA_ROOT",
        domain_key="robocasa365",
        ratio=16,
        num_aux_views=4,
        frame_hw=(256, 256),
        fps=20.0,
        # `camera_modes` (the single/composite view multiset) is filled in below.
        kwargs=dict(
            match_encoder_views=True, image_size=256, camera_description="accurate"
        ),
    ),
    "egodex": CodecMember(
        module="egodex_aligned_dataset",
        cls="EgoDexAlignedDataset",
        env="EGODEX_ROOT",
        domain_key="egodex",
        ratio=12,
        num_aux_views=0,
        frame_hw=(288, 512),
        fps=30.0,
        kwargs=dict(split="train", image_height=288),
        ghost_mask_env=EGODEX_GHOST_MASK_ENV,
    ),
    "robotwin": CodecMember(
        module="robotwin_aligned_dataset",
        cls="RoboTwinAlignedDataset",
        env="ROBOTWIN_ROOT",
        domain_key="robotwin",
        ratio=4,
        extra_env=("ROBOTWIN_ARX5_URDF",),
        num_aux_views=4,
        frame_hw=(288, 384),
        fps=30.0,
        kwargs=dict(
            label_fps=ROBOTWIN_PHYSICAL_FPS,
            view_hw=(288, 384),
            match_encoder_views=True,
            emit_action_valid=True,
            # The clean (non-randomized) episodes of the 43 training tasks (7 tasks held out).
            archive_split="clean",
            exclude_tasks=list(_ROBOTWIN_HELDOUT_TASKS),
            **_MULTI_VIEW,
        ),
    ),
    "interna1": CodecMember(
        module="interna1_aligned_dataset",
        cls="Interna1AlignedDataset",
        env="HUMANGEN_ROOT",
        subdir="interna1_data/interna1_data",
        domain_key="interna1",
        ratio=4,
        num_aux_views=4,
        frame_hw=(288, 384),
        video_depth=2,
        kwargs=dict(
            view_hw=(288, 384),
            match_encoder_views=True,
            allow_mixed_view_counts=True,
            embodiments=["genie1", "lift2", "split_aloha", "franka"],
            **_MULTI_VIEW,
        ),
    ),
    "robocoin": CodecMember(
        module="robocoin_aligned_dataset",
        cls="RobocoinAlignedDataset",
        env="HUMANGEN_ROOT",
        subdir="robocoin_data/robocoin_data",
        domain_key="robocoin",
        ratio=4,
        num_aux_views=4,
        frame_hw=(288, 384),
        video_depth=2,
        kwargs=dict(match_encoder_views=True, require_video=True, **_MULTI_VIEW),
    ),
    "robodojo_sim": CodecMember(
        module="robodojo_sim_aligned_dataset",
        cls="RoboDojoSimAlignedDataset",
        env="ROBODOJO_ROOT",
        subdir="data/RoboDojo_ee_lerobot_v30_video",
        domain_key="robodojo_sim",
        ratio=4,
        num_aux_views=4,
        frame_hw=(288, 384),
        kwargs=dict(view_hw=(288, 384), match_encoder_views=True, **_MULTI_VIEW),
    ),
    "robodojo_real": CodecMember(
        module="robodojo_real_aligned_dataset",
        cls="RoboDojoRealAlignedDataset",
        env="ROBODOJO_ROOT",
        subdir="data/RoboDojo_real",
        domain_key="robodojo_real",
        ratio=4,
        num_aux_views=4,
        frame_hw=(288, 384),
        video_dirnames=("preview_video",),
        video_depth=2,
        hdf5_episode_glob="*/*/data/episode_*.hdf5",
        kwargs=dict(_MULTI_VIEW),
    ),
    "libero": CodecMember(
        module="libero_aligned_dataset",
        cls="LIBEROAlignedDataset",
        env="LIBERO_ROOT",
        domain_key="libero",
        ratio=4,
        num_aux_views=2,
        frame_hw=(256, 256),
        kwargs=dict(image_size=256, **_MULTI_VIEW),
    ),
    "oxe_bridge": CodecMember(
        module="oxe_bridge_aligned_dataset",
        cls="OxeBridgeAlignedDataset",
        env="HUMANGEN_ROOT",
        subdir="oxe_data/oxe_data/bridge_oxe",
        domain_key="oxe_bridge",
        ratio=2,
        num_aux_views=0,
        frame_hw=(288, 384),
    ),
    "human2robot": CodecMember(
        module="human2robot_aligned_dataset",
        cls="Human2RobotAlignedDataset",
        env="HUMAN2ROBOT_ROOT",
        domain_key="human2robot",
        ratio=4,
        num_aux_views=0,
        frame_hw=(224, 400),
        fps=15.0,
        resolution="256",
        kwargs=dict(image_size=256, split_views=True),
    ),
    "agibot": CodecMember(
        module="agibot_aligned_dataset",
        cls="AgiBotAlignedDataset",
        env="HUMANGEN_ROOT",
        subdir="agibot_data/agibot_data",
        domain_key="agibot",
        ratio=2,
        num_aux_views=4,
        frame_hw=(288, 384),
        multi_repo=True,
        kwargs=dict(emit_action_valid=True, **_MULTI_VIEW),
    ),
    "robomind_agilex": CodecMember(
        module="robomind_agilex_aligned_dataset",
        cls="RoboMINDAgilexAlignedDataset",
        env="HUMANGEN_ROOT",
        subdir="robomind_data/robomind_data/robomind_agliex_3rgb",
        domain_key="robomind_agilex",
        ratio=2,
        num_aux_views=4,
        frame_hw=(288, 384),
        multi_repo=True,
        kwargs=dict(_MULTI_VIEW),
    ),
    "robomind_tienkung": CodecMember(
        module="robomind_tienkung_aligned_dataset",
        cls="RoboMINDTienKungAlignedDataset",
        env="HUMANGEN_ROOT",
        subdir="robomind_data/robomind_data/robomind_tienkung_gello_1rgb",
        domain_key="robomind_tienkung",
        ratio=1,
        num_aux_views=0,
        frame_hw=(288, 384),
    ),
    "robomind_ur": CodecMember(
        module="robomind_ur_aligned_dataset",
        cls="RoboMINDURAlignedDataset",
        env="HUMANGEN_ROOT",
        subdir="robomind_data/robomind_data/robomind_ur",
        domain_key="robomind_ur",
        ratio=1,
        num_aux_views=0,
        frame_hw=(288, 384),
        multi_repo=True,
    ),
    "robomind_franka_1rgb": CodecMember(
        module="robomind_franka_1rgb_aligned_dataset",
        cls="RoboMINDFranka1RGBAlignedDataset",
        env="HUMANGEN_ROOT",
        subdir="robomind_data/robomind_data/robomind_franka_1rgb",
        domain_key="robomind_franka_1rgb",
        ratio=1,
        num_aux_views=0,
        frame_hw=(288, 512),
        multi_repo=True,
    ),
    "robomind_franka_3rgb": CodecMember(
        module="robomind_franka_3rgb_aligned_dataset",
        cls="RoboMINDFranka3RGBAlignedDataset",
        env="HUMANGEN_ROOT",
        subdir="robomind_data/robomind_data/robomind_franka_3rgb",
        domain_key="robomind_franka_3rgb",
        ratio=1,
        num_aux_views=4,
        frame_hw=(288, 512),
        multi_repo=True,
        kwargs=dict(view_hw=(288, 512), match_encoder_views=True, **_MULTI_VIEW),
    ),
    "robotwin_humangen": CodecMember(
        module="robotwin_humangen_aligned_dataset",
        cls="RoboTwinHumanGenAlignedDataset",
        env="HUMANGEN_ROOT",
        subdir="robotwin_data",
        domain_key="robotwin_humangen",
        ratio=1,
        num_aux_views=4,
        frame_hw=(288, 384),
        fps=(50.0, 25.0),
        video_depth=2,
        kwargs=dict(
            label_fps=(ROBOTWIN_PHYSICAL_FPS, ROBOTWIN_PHYSICAL_FPS / 2),
            match_encoder_views=True,
            exclude_tasks=list(_ROBOTWIN_HELDOUT_TASKS),
            **_MULTI_VIEW,
        ),
    ),
    "humangen_human": CodecMember(
        module="humangen_human_aligned_dataset",
        cls="HumanGenHumanAlignedDataset",
        env="HUMANGEN_ROOT",
        domain_key="humangen_human",
        ratio=4,
        num_aux_views=0,
        frame_hw=(288, 384),
        action_normalization=None,
        kwargs=dict(
            allow_action_free_targets=True,
            exclude_robotwin_tasks=list(_ROBOTWIN_HELDOUT_TASKS),
        ),
    ),
}

_DATASETS: tuple[str, ...] = tuple(_MEMBERS)

_LIBERO_SUITES: tuple[str, ...] = (
    "libero_10",
    "libero_90",
    "libero_goal",
    "libero_object",
    "libero_spatial",
)


def _bucket(
    name: str,
    labels: tuple[str, ...],
    *,
    ratio: int,
    num_aux_views: int,
    frame_hw: tuple[int, int],
    members: dict[str, str] | None = None,
    subdirs: dict[str, str] | None = None,
) -> CodecMember:
    return CodecMember(
        module="bucket_dataset",
        cls="BucketDataset",
        env="",
        domain_key=name,
        ratio=ratio,
        num_aux_views=num_aux_views,
        frame_hw=frame_hw,
        bucket=labels,
        bucket_members=dict(members or {}),
        bucket_subdirs=dict(subdirs or {}),
    )


# The codec mixture groups the smaller datasets into buckets; inside a bucket every window is
# equally likely (size-proportional sampling), and each bucket is one mixture entry.
_MEMBERS["bucket_small"] = _bucket(
    "bucket_small",
    (
        "interna1",
        "robocoin",
        "agibot",
        "robotwin_humangen",
        "robomind_agilex",
        "robomind_tienkung",
        "robomind_ur",
        "robomind_franka_3rgb",
        "robomind_franka_1rgb",
        "oxe_bridge",
    ),
    ratio=12,
    num_aux_views=4,
    frame_hw=(288, 384),
)
_MEMBERS["bucket_robodojo"] = _bucket(
    "bucket_robodojo",
    ("robodojo_sim", "robodojo_real"),
    ratio=4,
    num_aux_views=4,
    frame_hw=(288, 384),
)
_MEMBERS["bucket_micro"] = _bucket(
    "bucket_micro",
    ("human2robot", "robotwin", *_LIBERO_SUITES),
    ratio=4,
    num_aux_views=4,
    frame_hw=(288, 384),
    members={suite: "libero" for suite in _LIBERO_SUITES},
    subdirs={suite: suite for suite in _LIBERO_SUITES},
)

# The codec mixture: four standalone datasets and three buckets (ratios sum to 64:
# 24/32/24/8/8/8/24 ranks on 128 GPUs).
MIXTURE: tuple[str, ...] = (
    "droid",
    "robocasa365",
    "egodex",
    "humangen_human",
    "bucket_robodojo",
    "bucket_micro",
    "bucket_small",
)


def _split_env(raw: str) -> list[str]:
    return [p.strip() for p in raw.replace(",", ":").split(":") if p.strip()]


def skipped_datasets() -> frozenset[str]:
    """The datasets or buckets ``LAXE_SKIP_DATASETS`` leaves out (a LIBERO suite may be named on its own)."""
    names = _split_env(os.environ.get(SKIP_DATASETS_ENV, ""))
    known = set(_MEMBERS) | set(_LIBERO_SUITES)
    unknown = sorted(set(names) - known)
    if unknown:
        raise ValueError(
            f"{SKIP_DATASETS_ENV} names {unknown}; known datasets: {sorted(known)}"
        )
    return frozenset(names)


def bucket_children(
    name: str, skipped: frozenset[str] | None = None
) -> tuple[str, ...]:
    """The bucket's child labels that are not skipped."""
    skipped = skipped_datasets() if skipped is None else skipped
    if name in skipped:
        return ()
    spec = _MEMBERS[name]
    return tuple(
        label
        for label in spec.bucket
        if label not in skipped and spec.member_for(label) not in skipped
    )


def selected_members() -> tuple[str, ...]:
    """The mixture entries left after ``LAXE_SKIP_DATASETS``."""
    skipped = skipped_datasets()
    kept = tuple(
        n
        for n in MIXTURE
        if n not in skipped
        and (bucket_children(n, skipped) if _MEMBERS[n].is_bucket else True)
    )
    if not kept:
        raise ValueError(
            f"{SKIP_DATASETS_ENV}={sorted(skipped)} leaves no dataset in the mixture"
        )
    return kept


def ratios(members: tuple[str, ...]) -> dict[str, int]:
    """Per-entry sampling weights."""
    return {name: int(_MEMBERS[name].ratio) for name in members}


def required_roots(members: tuple[str, ...] | None = None) -> dict[str, str]:
    """``dataset -> environment variable`` of every root the selected mixture reads."""
    out: dict[str, str] = {}
    skipped = skipped_datasets()
    for name in members or selected_members():
        spec = _MEMBERS[name]
        for label in bucket_children(name, skipped) if spec.is_bucket else (name,):
            member = spec.member_for(label) if spec.is_bucket else label
            out[member] = _MEMBERS[member].env
            if _MEMBERS[member].ghost_mask_env:
                out[f"{member} ghost masks"] = _MEMBERS[member].ghost_mask_env
            for env in _MEMBERS[member].extra_env:
                out[f"{member} {env}"] = env
    return out


def dataset_roots(
    members: tuple[str, ...] | None = None,
    *,
    normalized_only: bool = False,
) -> list[tuple[str, str]]:
    """``[(dataset, root)]`` of the selected mixture, roots as ``${oc.env:VAR}/...`` templates."""
    out: list[tuple[str, str]] = []
    skipped = skipped_datasets()
    for name in members or selected_members():
        spec = _MEMBERS[name]
        if not spec.is_bucket:
            if normalized_only and spec.action_normalization is None:
                continue
            out.append((name, _root_of(name)))
            continue
        for label in bucket_children(name, skipped):
            member = spec.member_for(label)
            if normalized_only and _MEMBERS[member].action_normalization is None:
                continue
            out.append((member, _root_of(member, spec.bucket_subdirs.get(label, ""))))
    return out


def _declared_params(cls: type) -> set[str]:
    """Keyword arguments reachable through the class's ``__init__`` chain."""
    names: set[str] = set()
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        try:
            sig = inspect.signature(init)
        except (TypeError, ValueError):
            break
        for name, p in sig.parameters.items():
            if name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
                names.add(name)
        if not any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values()):
            break
    return names


def _member_normalizer(member: str, dataset_kwargs: Any = None) -> dict[str, Any]:
    """The normaliser the factory builds ``member`` with, as the recipe records it."""
    return normalizer_identity(
        member,
        action_normalization=_MEMBERS[member].action_normalization,
        dataset_kwargs=dict(dataset_kwargs or {}),
    )


def _check_action_layout(
    action_layout: Any,
    members: tuple[str, ...],
    *,
    where: str,
    normalizers: dict[str, Any],
) -> None:
    """Every built member's ``action_layout`` entry must be what this code emits for it."""
    if action_layout is None:
        return
    if not hasattr(action_layout, "items"):
        raise ValueError(f"{where}: action_layout must be a mapping")
    got = plain(action_layout, resolve=True)
    want = layout_record(members, normalizers)
    extra = set(got) - set(members)
    if extra or any(got.get(m) != rec for m, rec in want.items()):
        raise ValueError(
            f"{where}: action_layout records {got} but this code builds {want}. The record is "
            "written by the recipe (`checkpoint_layout.layout_record`); do not override it."
        )


def get_action_aligned_dataset(
    *,
    member: str,
    root: str,
    fps: float | Sequence[float] | None = None,
    chunk_length: int = 16,
    mode: str = "wam",
    action_normalization: str | None = None,
    sample_stride: int = 1,
    resolution: str | int | None = "480",
    max_action_dim: int = MAX_ACTION_DIM,
    tokenizer_config: dict | None = None,
    cfg_dropout_rate: float = 0.0,
    append_viewpoint_info: bool = True,
    append_duration_fps_timestamps: bool = True,
    append_resolution_info: bool = True,
    append_idle_frames: bool = False,
    format_prompt_as_json: bool = True,
    json_include_description: bool = False,
    iterable_shuffle: bool = True,
    episode_shuffle_seed: int = 42,
    latent_action: dict | None = None,
    ghost_mask_dir: str | None = None,
    dataset_kwargs: dict[str, Any] | None = None,
    action_layout: dict | None = None,
) -> Any:
    """Build one member dataset (aligned action layout) wrapped in the action SFT transform pipeline.

    ``root`` is a top-level argument so that ``RankPartitionedDataLoader`` can read it from the
    dataset config.
    """
    from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
        _egodex_attach_ghost_mask,
        ActionIterableShuffleDataset,
        ActionSFTDataset,
    )
    from cosmos_framework.data.generator.action.transforms import (
        ActionTransformPipeline,
    )

    spec = _MEMBERS[member]
    cls = spec.dataset_class()
    declared = _declared_params(cls)
    kwargs = plain(dataset_kwargs or {}, resolve=True)
    _check_action_layout(
        action_layout,
        (member,),
        where=f"member {member!r}",
        normalizers={
            member: normalizer_identity(
                member, action_normalization=action_normalization, dataset_kwargs=kwargs
            )
        },
    )
    if spec.ghost_mask_env and not ghost_mask_dir:
        raise ValueError(
            f"{member}: set {spec.ghost_mask_env} to the ghost-mask directory (README: EgoDex "
            "ghost masks)."
        )

    ctor: dict[str, Any] = {
        "root": root,
        "chunk_length": chunk_length,
        "mode": mode,
        "action_normalization": action_normalization,
        "sample_stride": sample_stride,
        **kwargs,
    }
    if fps is not None:
        ctor["fps"] = fps
    if latent_action is not None and "latent_action" in declared:
        ctor["latent_action"] = latent_action
    undeclared = sorted(set(ctor) - declared)
    if undeclared:
        raise TypeError(
            f"{member}: {cls.__name__} declares no {undeclared}; it declares {sorted(declared)}."
        )

    dataset = cls(**ctor)
    if ghost_mask_dir:
        _egodex_attach_ghost_mask(dataset, ghost_mask_dir, split=kwargs.get("split"))
    transform = ActionTransformPipeline(
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        latent_action=latent_action,
        max_action_dim=max_action_dim,
        append_viewpoint_info=append_viewpoint_info,
        append_duration_fps_timestamps=append_duration_fps_timestamps,
        append_resolution_info=append_resolution_info,
        append_idle_frames=append_idle_frames,
        format_prompt_as_json=format_prompt_as_json,
        json_include_description=json_include_description,
    )
    sft = ActionSFTDataset(dataset, transform, resolution)
    log_member_banner(member, sft, root)
    if iterable_shuffle and hasattr(dataset, "get_shuffle_blocks"):
        return ActionIterableShuffleDataset(sft, seed=episode_shuffle_seed)
    return sft


def _child_encoder_overrides(bucket: str, label: str, member: CodecMember) -> dict[str, Any]:
    """The two dataset-only ``latent_action`` keys a bucket child takes from its own member."""
    if member.num_aux_views is None or member.frame_hw is None:
        raise ValueError(
            f"bucket {bucket!r} child {label!r} ({member.cls}) cannot feed the latent action encoder"
        )
    return {"num_aux_views": member.num_aux_views, "frame_hw": member.frame_hw}


def get_action_bucket_dataset(
    *,
    bucket: str,
    children: dict[str, Any],
    latent_action: Any = None,
    episode_shuffle_seed: int = 42,
    iterable_shuffle: bool = True,
    action_layout: dict | None = None,
    **common: Any,
) -> Any:
    """Build one bucket entry: every child through the per-member factory, then concatenated.

    ``children`` maps a child label to ``{"member": ..., "root": ...}``; a root ending in ``/*`` is
    a directory of LeRobot datasets and becomes one child per dataset.
    """
    from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
        ActionIterableShuffleDataset,
    )
    from cosmos_framework.data.generator.action.datasets.bucket_dataset import (
        assert_root_serves_hdf5_episodes,
        assert_root_serves_video,
        BucketDataset,
        expand_repo_globs,
    )

    children = plain(children, resolve=True)
    member_of = {str(label): str(c["member"]) for label, c in children.items()}
    roots = expand_repo_globs(
        {str(label): str(c["root"]) for label, c in children.items()}
    )
    built_members = tuple(dict.fromkeys(member_of[label] for label in member_of))
    _check_action_layout(
        action_layout,
        built_members,
        where=f"bucket {bucket!r}",
        normalizers={
            m: _member_normalizer(m, _MEMBERS[m].kwargs) for m in built_members
        },
    )

    def _build_one(name: str) -> tuple[str, Any]:
        member_key = member_of[name.split("/", 1)[0]]
        member = _MEMBERS[member_key]
        if (
            member.hdf5_episode_glob is not None
            and member.kwargs.get("video_source", "hdf5") == "hdf5"
        ):
            assert_root_serves_hdf5_episodes(
                name,
                roots[name],
                episode_glob=member.hdf5_episode_glob,
            )
        else:
            assert_root_serves_video(
                name,
                roots[name],
                video_dirnames=member.video_dirnames,
                max_depth=member.video_depth,
            )
        node: dict[str, Any] = dict(
            member=member_key,
            root=roots[name],
            resolution=member.resolution,
            action_normalization=member.action_normalization,
            latent_action=(
                None
                if latent_action is None
                else {
                    **dict(latent_action),
                    **_child_encoder_overrides(bucket, name, member),
                }
            ),
            dataset_kwargs=dict(member.kwargs),
            iterable_shuffle=False,
            **common,
        )
        if member.fps is not None:
            node["fps"] = member.fps
        if action_layout is not None:
            node["action_layout"] = {
                member_key: plain(action_layout, resolve=True)[member_key]
            }
        return name, get_action_aligned_dataset(**node)

    names = sorted(roots)
    n_workers = max(1, min(_BUCKET_BUILD_THREADS, len(names)))
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = {n: pool.submit(_build_one, n) for n in names}
            built_children = [futures[n].result() for n in names]
    else:
        built_children = [_build_one(n) for n in names]
    # A child whose episodes are all shorter than one window has nothing to contribute.
    empty = sorted(n for n, d in built_children if len(d) == 0)
    if empty:
        from cosmos_framework.utils import log as _log  # noqa: PLC0415

        _log.warning(f"[bucket] {bucket}: dropped children with zero windows: {empty}")
        built_children = [(n, d) for n, d in built_children if len(d) > 0]

    built = BucketDataset(built_children)
    log_member_banner(
        bucket,
        built,
        ",".join(sorted(set(str(c["root"]) for c in children.values()))),
        extra=f"children={len(built_children)} members={sorted(set(built_members))}",
    )
    if not iterable_shuffle:
        return built
    return ActionIterableShuffleDataset(built, seed=episode_shuffle_seed)


def _install_robocasa_camera_multiset() -> None:
    """RoboCasa's single/composite view split, built from ``p_single=0.3`` over its three cameras."""
    from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
        robocasa_camera_modes_from_p_single,
    )

    _MEMBERS["robocasa365"].kwargs["camera_modes"] = (
        robocasa_camera_modes_from_p_single(
            "wrist_top", ("eye_in_hand", "agentview_left", "agentview_right"), 0.3
        )
    )


_SCREENING_KWARGS: tuple[str, ...] = (
    "archive_split",
    "embodiments",
    "use_success_only",
    "split",
    "min_episode_length",
    "camera_description",
    "exclude_tasks",
    "exclude_robotwin_tasks",
)


def log_member_banner(member: str, dataset: Any, root: str, extra: str = "") -> None:
    """One log line per dataset (from the first rank serving it) describing what was built."""
    if os.environ.get("COSMOS_RANK_DATASET_LEAD", "1") != "1":
        return
    from cosmos_framework.utils import log as _log  # noqa: PLC0415

    spec = _MEMBERS.get(member)
    screens = (
        {k: v for k, v in (spec.kwargs or {}).items() if k in _SCREENING_KWARGS}
        if spec is not None
        else {}
    )
    try:
        n = len(dataset)
    except Exception:  # noqa: BLE001
        n = None
    try:
        blocks = len(dataset.get_shuffle_blocks())
    except Exception:  # noqa: BLE001
        blocks = None
    _log.info(
        "[member] "
        + " ".join(
            [
                f"{member}",
                f"windows={n if n is not None else 'n/a'}",
                f"blocks={blocks if blocks is not None else 'n/a'}",
                f"norm={(spec.action_normalization if spec else None)!r}",
                f"screens={screens or '{}'}",
                f"root={root}",
            ]
            + ([extra] if extra else [])
        ),
        rank0_only=False,
    )


def _ds_latent_action(base: dict[str, Any], spec: CodecMember) -> dict[str, Any]:
    """The entry's ``latent_action`` dict: the model's plus the two dataset-only keys."""
    return {
        **base,
        "num_aux_views": int(spec.num_aux_views or 0),
        "frame_hw": (int(spec.frame_hw[0]), int(spec.frame_hw[1])),
    }


def _root_of(member: str, subdir: str = "") -> str:
    spec = _MEMBERS[member]
    root = "/".join(p for p in (f"${{oc.env:{spec.env}}}", spec.subdir, subdir) if p)
    return f"{root}/*" if spec.multi_repo else root


def build_codec_experiment(
    members: tuple[str, ...] | None = None, weights: dict[str, int] | None = None
) -> dict:
    """The codec experiment for ``members`` (default: the mixture after ``LAXE_SKIP_DATASETS``)."""
    exp = laxe_codec_base()
    mc = exp["model"]["config"]
    mc["max_action_dim"] = MAX_ACTION_DIM
    mc["num_embodiment_domains"] = NUM_EMBODIMENT_DOMAINS
    rf = dict(mc["rectified_flow_training_config"])
    rf["mask_invalid_action_channels"] = True
    mc["rectified_flow_training_config"] = rf

    members = selected_members() if members is None else tuple(members)
    weights = ratios(members) if weights is None else dict(weights)
    base_la = dict(mc["latent_action"])
    mc["latent_action"] = base_la

    common = dict(
        chunk_length=int(base_la["num_frames"]) - 1,
        mode="wam",
        max_action_dim="${model.config.max_action_dim}",
        tokenizer_config="${model.config.vlm_config.tokenizer}",
        cfg_dropout_rate=0.0,
        format_prompt_as_json=True,
        json_include_description=False,
        iterable_shuffle=True,
        episode_shuffle_seed=42,
    )
    skipped = skipped_datasets()
    datasets: dict[str, Any] = {}
    for name in members:
        spec = _MEMBERS[name]
        latent_cfg = _ds_latent_action(base_la, spec)
        if spec.is_bucket:
            labels = bucket_children(name, skipped)
            children = {
                label: dict(
                    member=spec.member_for(label),
                    root=_root_of(
                        spec.member_for(label), spec.bucket_subdirs.get(label, "")
                    ),
                )
                for label in labels
            }
            built = sorted({spec.member_for(label) for label in labels})
            datasets[spec.domain] = dict(
                ratio=int(weights[name]),
                dataset=L(get_action_bucket_dataset)(
                    bucket=name,
                    children=children,
                    action_layout=layout_record(
                        built,
                        {m: _member_normalizer(m, _MEMBERS[m].kwargs) for m in built},
                    ),
                    latent_action=latent_cfg,
                    **common,
                ),
            )
            continue
        if spec.multi_repo:
            raise ValueError(
                f"{name} is a directory of datasets; train it through its bucket"
            )
        node: dict[str, Any] = dict(
            member=name,
            root=_root_of(name),
            resolution=spec.resolution,
            action_normalization=spec.action_normalization,
            latent_action=latent_cfg,
            dataset_kwargs=dict(spec.kwargs),
            **common,
        )
        if spec.fps is not None:
            node["fps"] = list(spec.fps) if isinstance(spec.fps, tuple) else spec.fps
        if spec.ghost_mask_env:
            node["ghost_mask_dir"] = f"${{oc.env:{spec.ghost_mask_env}}}"
        node["action_layout"] = layout_record(
            (name,), {name: _member_normalizer(name, node["dataset_kwargs"])}
        )
        datasets[spec.domain] = dict(
            ratio=int(weights[name]),
            dataset=L(get_action_aligned_dataset)(**node),
        )

    exp["dataloader_train"]["dataloader"]["datasets"] = datasets
    exp["dataloader_train"]["dataset_name"] = "laxe_codec"
    exp["job"]["name"] = "laxe_codec"
    _assert_specs_do_not_diverge(exp)
    _assert_action_free_members_are_masked(exp)
    return exp


def _assert_registry_matches_the_layout_tables() -> None:
    """Every dataset maps to a registered domain with a unique id and the width the servers unpad to."""
    singles = {n: m for n, m in _MEMBERS.items() if not m.is_bucket}
    unknown = sorted(n for n, m in singles.items() if m.domain not in ALIGNED_WIDTH)
    if unknown:
        raise ValueError(
            f"members {unknown} resolve to a domain absent from ALIGNED_WIDTH"
        )
    missing = sorted(
        {m.domain for m in singles.values()} - set(EMBODIMENT_TO_DOMAIN_ID)
    )
    if missing:
        raise ValueError(f"domains {missing} have no EMBODIMENT_TO_DOMAIN_ID entry")
    ids = {n: EMBODIMENT_TO_DOMAIN_ID[m.domain] for n, m in singles.items()}
    if len(set(ids.values())) != len(ids):
        raise ValueError(f"members share a domain id: {ids}")
    if max(ids.values()) >= NUM_EMBODIMENT_DOMAINS:
        raise ValueError(
            f"domain id {max(ids.values())} does not fit num_embodiment_domains="
            f"{NUM_EMBODIMENT_DOMAINS}"
        )
    widest = max(m.width for m in singles.values())
    if widest > MAX_ACTION_DIM:
        raise ValueError(
            f"member width {widest} exceeds MAX_ACTION_DIM={MAX_ACTION_DIM}"
        )
    for name, m in singles.items():
        served = EMBODIMENT_TO_RAW_ACTION_DIM.get(m.domain)
        if served != m.width:
            raise ValueError(
                f"{name}: EMBODIMENT_TO_RAW_ACTION_DIM[{m.domain}]={served} but "
                f"ALIGNED_WIDTH says {m.width}"
            )
        rec = member_layout(name, {"kind": "none"})
        if member_domain(name) != m.domain or rec["width"] != m.width:
            raise ValueError(f"{name}: checkpoint_layout records {rec}")
    for name, m in _MEMBERS.items():
        for label in m.bucket:
            if m.member_for(label) not in singles:
                raise ValueError(f"bucket {name} child {label!r} is not a dataset")


def _assert_member_kwargs_are_declared() -> None:
    """Every dataset's settings name constructor arguments its class declares."""
    always = {"root", "chunk_length", "mode", "action_normalization", "sample_stride"}
    for name, m in _MEMBERS.items():
        if m.is_bucket:
            continue
        declared = _declared_params(m.dataset_class())
        undeclared = sorted((always | set(m.kwargs)) - declared)
        if undeclared:
            raise ValueError(f"{name}: {m.cls} declares no {undeclared}")
        if m.encoder_capable != ("latent_action" in declared):
            raise ValueError(
                f"{name}: num_aux_views disagrees with {m.cls}'s latent_action argument"
            )


def _assert_frame_hw_matches_the_view_the_member_renders() -> None:
    """A dataset's declared ``frame_hw`` must equal the view size it renders."""
    bad = []
    for name, spec in _MEMBERS.items():
        if spec.is_bucket or spec.frame_hw is None:
            continue
        view = spec.kwargs.get("view_hw")
        if view is None:
            view = getattr(spec.dataset_class(), "DEFAULT_VIEW_HW", None)
            if view is None:
                mod = importlib.import_module(_DATASETS_PKG + spec.module)
                view = getattr(mod, "DEFAULT_VIEW_HW", None)
        if view is None:
            continue
        if tuple(int(x) for x in view) != tuple(int(x) for x in spec.frame_hw):
            bad.append(
                f"{name}: frame_hw={tuple(spec.frame_hw)} but it renders {tuple(view)}"
            )
    if bad:
        raise ValueError(f"frame_hw disagrees with the rendered view: {bad}")


def _assert_specs_do_not_diverge(exp: dict) -> None:
    """Per-dataset ``latent_action`` dicts may differ from the model's only in dataset-only keys."""
    import dataclasses  # noqa: PLC0415

    from cosmos_framework.model.generator.mot.latent_action_encoder import (  # noqa: PLC0415
        LatentActionEncoderSpec,
    )

    if hasattr(LatentActionEncoderSpec, "__attrs_attrs__"):
        fields = {a.name for a in LatentActionEncoderSpec.__attrs_attrs__}
    else:
        fields = {f.name for f in dataclasses.fields(LatentActionEncoderSpec)}
    base = exp["model"]["config"]["latent_action"]
    bad = [
        (name, f, node["dataset"]["latent_action"][f], base.get(f))
        for name, node in exp["dataloader_train"]["dataloader"]["datasets"].items()
        if node["dataset"].get("latent_action")
        for f in fields & set(node["dataset"]["latent_action"])
        if node["dataset"]["latent_action"][f] != base.get(f)
    ]
    if bad:
        raise ValueError(
            f"per-dataset latent_action diverges from the model's spec: {bad}"
        )


def _assert_action_free_members_are_masked(exp: dict) -> None:
    """Action-free members (such as ``humangen_human``) require ``mask_invalid_action_channels=True``."""
    datasets = exp["dataloader_train"]["dataloader"]["datasets"]
    action_free = [
        name
        for name, m in _MEMBERS.items()
        if not m.is_bucket and m.action_normalization is None and m.domain in datasets
    ]
    if action_free and not exp["model"]["config"]["rectified_flow_training_config"].get(
        "mask_invalid_action_channels", False
    ):
        raise ValueError(
            f"action-free member(s) {action_free} require "
            "rectified_flow_training_config.mask_invalid_action_channels=True"
        )


_install_robocasa_camera_multiset()
_assert_registry_matches_the_layout_tables()
_assert_member_kwargs_are_declared()
_assert_frame_hw_matches_the_view_the_member_renders()

laxe_codec = build_codec_experiment()

cs.store(
    group="experiment",
    package="_global_",
    name="laxe_codec",
    node=laxe_codec,
)
