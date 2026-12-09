# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""HumanGen human videos in the aligned action layout -- 49 channels, all blank and masked.

    [ 0:10]  ABS LEFT    blank
    [10:20]  ABS RIGHT   blank
    [20:27]  REL hand L  blank
    [27:34]  REL hand R  blank
    [34:41]  REL arm  L  blank
    [41:48]  REL arm  R  blank
    [48:49]  native      ``Reserved(n=1)``

HumanGen pairs each generated human video with a robot demonstration, but this reader deliberately
emits zero actions with ``action_valid`` set to all zeros (and ``action_normalization=None``): the
dataset contributes visual diversity to the video stream while contributing zero action loss under
``mask_invalid_action_channels=True``.

Expected layout under ``$HUMANGEN_ROOT`` (``Robbyant-Research/HumanGen``)::

    <root>/icl_configs/ICL_config_<collection>.json
    <root>/human_data/<collection>/<run>/samples/<sample>/generated_video_<generator>.mp4

Per-video frame rates are resolved from the generator token in the video filename
(``wan-local`` / ``kling-v3`` at 24 fps; ``wan2.6-i2v-flash`` / ``wan2.6-i2v`` at 30 fps) and used
for both timestamp decoding and ``conditioning_fps``.
"""

from __future__ import annotations

import hashlib
import json
import math
import posixpath
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from cosmos_framework.data.generator.action.action_normalization import (
    normalizer_stats_dir,
)
from cosmos_framework.data.generator.action.action_spec import (
    ActionSpec,
    build_action_spec,
    Reserved,
)
from cosmos_framework.data.generator.action.datasets.aligned_action import (
    action_valid,
    REL_DIM,
    shared_spec_blocks,
    SHARED_ACTION_DIM,
)
from cosmos_framework.data.generator.action.datasets.base_dataset import (
    ActionBaseDataset,
)
from cosmos_framework.data.generator.action.datasets.robotwin_humangen_aligned_dataset import (
    canonical_robotwin_task,
    validate_exclude_tasks,
)
from cosmos_framework.data.generator.action.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.latent_action_prompt import as_plain_dict
from cosmos_framework.data.generator.action.latent_action_slots import (
    build_encoder_slots,
    choose_present_slots,
    truncate_to_clip,
)
from cosmos_framework.utils import log

HUMANGEN_HUMAN_NAME: str = "humangen_human"
HUMANGEN_HUMAN_DOMAIN: str = "humangen_human_aligned"

HUMANGEN_HUMAN_NATIVE_DIM: int = 1
HUMANGEN_HUMAN_ACTION_DIM: int = SHARED_ACTION_DIM + HUMANGEN_HUMAN_NATIVE_DIM

_ICL_PATH_PREFIX = "icl_raw_data/"
_DEFAULT_FRAMES_PER_VIDEO = 121
_DEFAULT_FPS = 24.0
_GENERATED_VIDEO_PREFIX = "generated_video_"

# Exact generator token -> native video frame rate.
_FPS_BY_GENERATOR: dict[str, float] = {
    "wan-local": 24.0,
    "wan2.6-i2v-flash": 30.0,
    "kling-v3": 24.0,
    "wan2.6-i2v": 30.0,
}

_UNMEASURED_GENERATORS: dict[str, int] = {"wan2.7-i2v": 35}
_UNKNOWN_GENERATOR_POLICIES: tuple[str, ...] = ("skip", "raise")

DEFAULT_VIEW_HW: tuple[int, int] = (288, 384)
_VAE_TILE = 16
_VIDEO_KEY = "observation.images.human_video"
_CAMERA_LABEL = "Primary camera showing the person performing the task"
_CAPTION_FIELDS: tuple[str, ...] = ("human_task_name", "human_dense_caption")
_EPISODE_FILE_RE = re.compile(r"^(episode_\d{6,7})(?:_\d+_\d+)?(\.[^.]+)$")


def humangen_human_aligned_components() -> list[Any]:
    """The 48 shared channels plus one reserved native channel."""
    return [
        *shared_spec_blocks(),
        Reserved(n=HUMANGEN_HUMAN_NATIVE_DIM, label="reserved", prefix="native"),
    ]


def humangen_human_action(n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """``(action [n_rows, 49], action_valid [n_rows, 49])`` -- all zeros."""
    rows = int(n_rows)
    if rows < 1:
        raise ValueError(f"n_rows must be >= 1, got {n_rows}")
    action = np.zeros((rows, HUMANGEN_HUMAN_ACTION_DIM), dtype=np.float32)
    valid = action_valid(
        rel_valid=np.zeros((rows, REL_DIM), dtype=np.float32),
        abs_left=False,
        abs_right=False,
        native_valid=np.zeros((rows, HUMANGEN_HUMAN_NATIVE_DIM), dtype=np.float32),
    )
    return action, valid


def strip_icl_prefix(human_video_path: str) -> str:
    """``icl_raw_data/human_data/...`` -> ``human_data/...``."""
    raw = posixpath.normpath(str(human_video_path).replace("\\", "/"))
    if raw.startswith(_ICL_PATH_PREFIX):
        rel = raw[len(_ICL_PATH_PREFIX) :]
    elif raw.startswith("human_data/"):
        rel = raw
    else:
        raise ValueError(
            f"human_video_path {human_video_path!r} does not start with "
            f"{_ICL_PATH_PREFIX!r} or 'human_data/'."
        )
    if not rel.startswith("human_data/") or ".." in rel.split("/"):
        raise ValueError(
            f"human_video_path {human_video_path!r} resolves outside 'human_data/'."
        )
    return rel


def generator_token(rel: str) -> str:
    """``.../generated_video_kling-v3.mp4`` -> ``kling-v3``."""
    name = rel.rsplit("/", 1)[-1]
    if not name.startswith(_GENERATED_VIDEO_PREFIX) or not name.endswith(".mp4"):
        raise ValueError(
            f"{rel!r} does not end in a {_GENERATED_VIDEO_PREFIX}<token>.mp4 file."
        )
    return name[len(_GENERATED_VIDEO_PREFIX) : -len(".mp4")]


def fps_for_video(rel: str, table: dict[str, float] | None = None) -> float | None:
    """Resolve the clip's frame rate from its generator token, or ``None`` if unmeasured."""
    return (table if table is not None else _FPS_BY_GENERATOR).get(generator_token(rel))


def _robot_episode_key(value: Any) -> str:
    """Normalize a paired RoboTwin robot video path to its task-dir + episode identity."""
    parts = posixpath.normpath(str(value or "").replace("\\", "/")).split("/")
    if ".." in parts or "videos" not in parts:
        raise ValueError(f"Robot video path lacks task/videos provenance: {value!r}")
    video_idx = parts.index("videos")
    if video_idx == 0 or len(parts) <= video_idx + 2:
        raise ValueError(f"Robot video path lacks whole episode identity: {value!r}")
    match = _EPISODE_FILE_RE.fullmatch(parts[-1])
    if match is None:
        raise ValueError(f"Unrecognized RoboTwin episode filename: {parts[-1]!r}")
    parts[-1] = match.group(1) + match.group(2)
    if len(parts) > video_idx + 3 and parts[video_idx + 1].startswith("chunk-"):
        parts = parts[: video_idx + 2] + parts[-1:]
    return "/".join(parts)


def _robotwin_task_of_record(record: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(canonical_task, robot_episode_key)`` for one ``ICL_config_robotwin.json`` record."""
    status = record.get("status_info") or {}
    if not isinstance(status, Mapping):
        raise ValueError("HumanGen status_info must be a mapping")
    raw_path = status.get("video_rel_path") or record.get("robot_video_path")
    if not raw_path:
        raise ValueError(
            "RoboTwin pairing record is missing status_info.video_rel_path / robot_video_path"
        )
    episode = _robot_episode_key(raw_path)
    parts = episode.split("/")
    task = canonical_robotwin_task(parts[parts.index("videos") - 1])
    original = status.get("original_video_rel_path")
    if original:
        orig_parts = _robot_episode_key(original).split("/")
        orig_task = canonical_robotwin_task(orig_parts[orig_parts.index("videos") - 1])
        if orig_task != task:
            raise ValueError(
                f"Paired robot task {task!r} disagrees with original_video_rel_path task {orig_task!r}"
            )
    return task, episode


def _component_key(parts: Sequence[str]) -> str:
    payload = json.dumps(list(parts), separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def heldout_robotwin_human_paths(
    manifest_dir: Path,
    exclude_tasks: Sequence[str],
) -> frozenset[str]:
    """All normalized ``human_data/...`` paths linked to any task in ``exclude_tasks``.

    Requires ``ICL_config_robotwin.json`` whenever ``exclude_tasks`` is non-empty and builds the
    transitive provenance graph across every ``ICL_config_*.json`` manifest under ``manifest_dir``
    (shared robot episodes, human video paths, generation directories, and ``(run, sample*)`` ids)
    so no video sharing provenance with a held-out RoboTwin task can enter training from any
    collection manifest.
    """
    excluded = set(validate_exclude_tasks(exclude_tasks))
    if not excluded:
        return frozenset()
    robotwin_manifest = manifest_dir / "ICL_config_robotwin.json"
    if not robotwin_manifest.is_file():
        raise FileNotFoundError(
            f"{robotwin_manifest} not found; exclude_tasks={sorted(excluded)!r} requires "
            "RoboTwin pairing provenance to exclude held-out tasks."
        )

    manifests = sorted(manifest_dir.glob("ICL_config_*.json"))
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(node: tuple[str, str]) -> tuple[str, str]:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    heldout_nodes: list[tuple[str, str]] = []
    human_paths: set[str] = set()
    for manifest in manifests:
        is_robotwin = manifest.name == "ICL_config_robotwin.json"
        records = json.loads(manifest.read_text(encoding="utf-8"))["samples"]
        for record in records:
            human = strip_icl_prefix(str(record["human_video_path"]))
            human_paths.add(human)
            nodes: list[tuple[str, str]] = [
                ("human_video", human),
                ("generation_directory", human.rsplit("/", 1)[0]),
            ]
            task: str | None = None
            if is_robotwin:
                task, episode = _robotwin_task_of_record(record)
                nodes.append(("robot_episode", episode))
            run = str(record.get("run") or "")
            status = record.get("status_info") or {}
            if run:
                for field, val in (
                    ("sample", record.get("sample")),
                    ("sample_id", record.get("sample_id")),
                    (
                        "status_sample_id",
                        status.get("sample_id") if isinstance(status, Mapping) else None,
                    ),
                ):
                    if val is not None and str(val):
                        nodes.append((field, _component_key((run, str(val)))))
            anchor = find(nodes[0])
            for node in nodes[1:]:
                other = find(node)
                if other != anchor:
                    low, high = sorted((anchor, other))
                    parent[high] = low
                    anchor = low
            if task is not None and task in excluded:
                heldout_nodes.append(nodes[0])

    heldout_roots = {find(node) for node in heldout_nodes}
    return frozenset(
        path for path in human_paths if find(("human_video", path)) in heldout_roots
    )


def _clamp_frame_indices(start: int, n_rows: int, actual_frames: int) -> list[int]:
    """Return ``n_rows`` in-bounds frame indices in ``[0, actual_frames - 1]``."""
    total = int(actual_frames)
    if total < 1:
        raise ValueError(f"actual_frames must be >= 1, got {actual_frames}")
    rows = int(n_rows)
    eff_start = max(0, min(int(start), total - rows))
    last = total - 1
    return [min(eff_start + i, last) for i in range(rows)]


def _probe_video_frame_count(video_path: Path, fps: float) -> int | None:
    """Read the container's frame count without decoding pixels, or ``None`` if unavailable."""
    if not video_path.is_file():
        return None
    try:
        import av  # noqa: PLC0415

        with av.open(str(video_path)) as container:
            if container.streams.video:
                stream = container.streams.video[0]
                if stream.frames and stream.frames > 0:
                    return int(stream.frames)
                if stream.duration is not None and stream.time_base is not None:
                    dur_s = float(stream.duration * stream.time_base)
                    if np.isfinite(dur_s) and dur_s > 0.0:
                        return max(1, int(math.floor(dur_s * fps + 1e-6)))
    except Exception:  # noqa: BLE001 -- probe backend optional or unreadable header
        pass
    try:
        from torchcodec.decoders import VideoDecoder  # noqa: PLC0415

        decoder = VideoDecoder(str(video_path), seek_mode="approximate")
        meta = getattr(decoder, "metadata", None)
        num_frames = getattr(meta, "num_frames", None)
        if num_frames is not None and int(num_frames) > 0:
            return int(num_frames)
        dur = getattr(meta, "duration_seconds", None)
        if dur is not None and np.isfinite(float(dur)) and float(dur) > 0.0:
            return max(1, int(math.floor(float(dur) * fps + 1e-6)))
    except Exception:  # noqa: BLE001 -- torchcodec optional
        pass
    try:
        import cv2  # noqa: PLC0415

        cap = cv2.VideoCapture(str(video_path))
        try:
            n = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            if n > 0:
                return n
        finally:
            cap.release()
    except Exception:  # noqa: BLE001 -- cv2 optional
        pass
    return None


class HumanGenHumanAlignedDataset(ActionBaseDataset):
    """Windows of HumanGen human video with a 49-wide all-blank, all-masked action.

    Does not call ``ActionBaseDataset.__init__`` because HumanGen human videos are indexed via
    ``icl_configs/ICL_config_*.json`` rather than LeRobot metadata tables.
    """

    EMBODIMENT_TYPE: str = HUMANGEN_HUMAN_DOMAIN

    def __init__(
        self,
        root: str,
        icl_dir: str | None = None,
        fps: float = _DEFAULT_FPS,
        chunk_length: int = 16,
        mode: str = "forward_dynamics",
        view_hw: tuple[int, int] = DEFAULT_VIEW_HW,
        sample_stride: int = 1,
        viewpoint: str = "ego_view",
        caption_field: str = "human_task_name",
        collections: tuple[str, ...] | None = None,
        exclude_robotwin_tasks: Sequence[str] | None = None,
        frames_per_video: int = _DEFAULT_FRAMES_PER_VIDEO,
        frame_counts_path: str | None = None,
        skip_missing: bool = True,
        generator_fps: dict[str, float] | None = None,
        on_unknown_generator: str = "skip",
        action_normalization: str | None = None,
        allow_action_free_targets: bool = False,
        latent_action: dict | None = None,
    ) -> None:
        torch.utils.data.Dataset.__init__(self)

        if caption_field not in _CAPTION_FIELDS:
            raise ValueError(
                f"caption_field must be one of {_CAPTION_FIELDS}, got {caption_field!r}"
            )
        if on_unknown_generator not in _UNKNOWN_GENERATOR_POLICIES:
            raise ValueError(
                f"on_unknown_generator must be one of {_UNKNOWN_GENERATOR_POLICIES}, got "
                f"{on_unknown_generator!r}."
            )
        self._on_unknown_generator = on_unknown_generator
        self._generator_fps = self._merge_generator_fps(generator_fps)
        self._check_vae_frame_count(int(chunk_length))
        self._check_action_free_is_safe(mode, allow_action_free_targets)
        if action_normalization is not None:
            raise ValueError(
                f"action_normalization={action_normalization!r} is unsupported for "
                "humangen_human: every channel is blank and masked, so leave "
                "action_normalization=None."
            )

        self._fps = float(fps)
        self._dt = 1.0 / self._fps
        self._chunk_length = int(chunk_length)
        self._sample_stride = max(1, int(sample_stride))
        self._mode = mode
        self._pose_convention = "backward_framewise"
        self._tolerance_s = 1e-3
        self._viewpoint = viewpoint
        self._domain_name = HUMANGEN_HUMAN_DOMAIN
        self._domain_id = get_domain_id(HUMANGEN_HUMAN_DOMAIN)
        self._action_normalization = None
        self._norm_stats: dict[str, torch.Tensor] | None = None

        self._root = Path(root)
        self._video_root = self._root
        self._view_hw = self._check_view_hw(view_hw)
        self._caption_field = caption_field
        self._exclude_robotwin_tasks: tuple[str, ...] = validate_exclude_tasks(
            exclude_robotwin_tasks
        )
        self._latent_action = as_plain_dict(latent_action)
        self._core_key = _VIDEO_KEY
        self._aux_keys: tuple[str, ...] = ()
        self._dp_epoch_hint = 0
        self._emit_action_valid = True

        manifest_dir = Path(icl_dir) if icl_dir else self._root / "icl_configs"
        self._videos, self._captions = self._build_index(manifest_dir, collections)
        counts = self._read_frame_counts(frame_counts_path, int(frames_per_video))
        self._frame_counts: dict[str, int] = dict(counts)
        self._probed_frame_counts: dict[str, int] = {}
        self._build_windows(counts, skip_missing)
        self._patch_decoder_cache()

    # ---- construction helpers ---------------------------------------------

    def _index_cache_fingerprint(
        self,
        extra: str,
        manifest_dir: Path,
        collections: tuple[str, ...] | None = None,
    ) -> str:
        """Scope index caching to ``icl_configs/`` (or ``icl_dir``), hold-outs, and ``human_data/`` presence."""
        from cosmos_framework.data.generator.action import index_cache  # noqa: PLC0415

        hd = self._root / "human_data"
        hd_nested = hd / "human_data"
        try:
            resolved_root = str(self._root.resolve())
        except OSError:
            resolved_root = str(self._root)
        scoped_extra = (
            f"{extra}|dataset_root={resolved_root}"
            f"|exclude_tasks={','.join(self._exclude_robotwin_tasks)}"
            f"|collections={','.join(collections) if collections is not None else '*'}"
            f"|human_data={int(hd.is_dir())}|human_data_nested={int(hd_nested.is_dir())}"
        )
        return index_cache.fingerprint(Path(manifest_dir), extra=scoped_extra)

    def _patch_decoder_cache(self) -> None:
        """Bound lerobot's per-worker video-decoder cache when lerobot is installed."""
        try:
            from cosmos_framework.data.generator.action.datasets.cosmos3_action_lerobot import (  # noqa: PLC0415
                _patch_decoder_cache,
            )

            _patch_decoder_cache()
        except ImportError:
            return

    @staticmethod
    def _merge_generator_fps(overrides: dict[str, float] | None) -> dict[str, float]:
        merged = dict(_FPS_BY_GENERATOR)
        for token, rate in (overrides or {}).items():
            value = float(rate)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"generator_fps[{token!r}] = {rate!r} is not a positive finite rate"
                )
            merged[str(token)] = value
        return merged

    @staticmethod
    def _check_vae_frame_count(chunk_length: int) -> None:
        t = chunk_length + 1
        if t != 1 and (t - 1) % 4 != 0:
            raise ValueError(
                f"chunk_length={chunk_length} gives T={t} frames; the Wan VAE requires "
                "T == 1 or (T - 1) % 4 == 0."
            )

    @staticmethod
    def _check_view_hw(view_hw: tuple[int, int]) -> tuple[int, int]:
        height, width = int(view_hw[0]), int(view_hw[1])
        if height < 1 or width < 1:
            raise ValueError(f"view_hw must be positive, got {view_hw!r}")
        bad = [n for n in (height, width) if n % _VAE_TILE]
        if bad:
            raise ValueError(
                f"view_hw={(height, width)} has {bad} not a multiple of {_VAE_TILE}."
            )
        return height, width

    def _check_action_free_is_safe(self, mode: str, override: bool) -> None:
        if mode != "forward_dynamics" and not override:
            raise ValueError(
                f"HumanGenHumanAlignedDataset got mode={mode!r}. Every action channel is blank "
                "and must be masked via mask_invalid_action_channels=True; pass "
                "allow_action_free_targets=True when using it in a masked training recipe."
            )

    def _build_index(
        self, manifest_dir: Path, collections: tuple[str, ...] | None
    ) -> tuple[list[str], list[str]]:
        """Return ``(paths, captions)`` over distinct human videos, sorted deterministically."""
        if not manifest_dir.is_dir():
            raise FileNotFoundError(
                f"{manifest_dir} not found. It must hold HumanGen's ICL_config_<collection>.json "
                "manifests (from Robbyant-Research/HumanGen icl_configs/)."
            )
        manifests = sorted(manifest_dir.glob("ICL_config_*.json"))
        if not manifests:
            raise FileNotFoundError(
                f"no ICL_config_*.json under {manifest_dir}; HumanGen ships six of them"
            )
        heldout_paths = heldout_robotwin_human_paths(
            manifest_dir, self._exclude_robotwin_tasks
        )
        by_path: dict[str, str] = {}
        pairs = 0
        excluded_pairs = 0
        for manifest in manifests:
            collection = manifest.stem[len("ICL_config_") :]
            if collections is not None and collection not in collections:
                continue
            records = json.loads(manifest.read_text(encoding="utf-8"))["samples"]
            pairs += len(records)
            for record in records:
                rel = strip_icl_prefix(str(record["human_video_path"]))
                if rel in heldout_paths:
                    excluded_pairs += 1
                    continue
                caption = str(record[self._caption_field]).strip()
                by_path.setdefault(rel, caption)
        if not by_path:
            raise ValueError(
                f"{manifest_dir} yielded no videos for collections={collections!r}"
            )
        paths = sorted(by_path)
        log.info(
            f"humangen_human: {len(paths)} distinct human videos from {pairs} pairs across "
            f"{len(manifests)} manifests"
            + (
                f" (excluded {len(heldout_paths)} held-out RoboTwin video(s) / {excluded_pairs} pair(s))"
                if heldout_paths
                else ""
            )
        )
        return paths, [by_path[p] for p in paths]

    def _read_frame_counts(
        self, frame_counts_path: str | None, frames_per_video: int
    ) -> dict[str, int]:
        if frames_per_video < 1:
            raise ValueError(f"frames_per_video must be >= 1, got {frames_per_video}")
        self._frames_per_video = frames_per_video
        if frame_counts_path is None:
            return {}
        raw = json.loads(Path(frame_counts_path).read_text(encoding="utf-8"))
        return {
            (strip_icl_prefix(k) if k.startswith(_ICL_PATH_PREFIX) else k): int(v)
            for k, v in raw.items()
        }

    def _resolve_video_fps(self) -> np.ndarray:
        rates = np.full(len(self._videos), np.nan, dtype=np.float64)
        unknown: dict[str, int] = {}
        for i, rel in enumerate(self._videos):
            rate = fps_for_video(rel, self._generator_fps)
            if rate is None:
                token = generator_token(rel)
                unknown[token] = unknown.get(token, 0) + 1
                continue
            rates[i] = rate
        if unknown:
            self._report_unknown_generators(unknown)
        return rates

    def _report_unknown_generators(self, counts: dict[str, int]) -> None:
        detail = ", ".join(f"{t}={n}" for t, n in sorted(counts.items()))
        total = sum(counts.values())
        if self._on_unknown_generator == "raise":
            raise ValueError(
                f"{total} video(s) carry a generator token with no measured frame rate ({detail}). "
                f"Known rates: {sorted(self._generator_fps)}. Expected for "
                f"{sorted(_UNMEASURED_GENERATORS)}. Pass generator_fps={{'<token>': <rate>}} "
                "or on_unknown_generator='skip'."
            )
        log.warning(
            f"humangen_human: dropping {total} video(s) with an unmeasured generator ({detail})."
        )

    def _resolve_video_root(self) -> tuple[Path, list[bool]]:
        """Check ``<root>/human_data/...`` first; fall back to ``<root>/human_data/human_data/...``."""
        direct = [(self._root / rel).is_file() for rel in self._videos]
        if any(direct):
            return self._root, direct
        nested_root = self._root / "human_data"
        if (nested_root / "human_data").is_dir():
            nested = [(nested_root / rel).is_file() for rel in self._videos]
            if any(nested):
                log.info(
                    f"humangen_human: reading videos from nested extraction root {nested_root}"
                )
                return nested_root, nested
        return self._root, direct

    def _build_windows(self, counts: dict[str, int], skip_missing: bool) -> None:
        """Build the flat window index; a window never spans two videos."""
        need = self._chunk_length + 1
        self._video_fps = self._resolve_video_fps()
        keep: list[int] = []
        n_windows: list[int] = []
        missing = short = no_fps = 0

        if skip_missing and self._videos:
            self._video_root, present = self._resolve_video_root()
        else:
            if (self._root / "human_data" / "human_data").is_dir() and not any(
                (self._root / rel).is_file() for rel in self._videos[:8]
            ):
                self._video_root = self._root / "human_data"
            else:
                self._video_root = self._root
            present = [True] * len(self._videos)

        for i, rel in enumerate(self._videos):
            if not np.isfinite(self._video_fps[i]):
                no_fps += 1
                continue
            if skip_missing and not present[i]:
                missing += 1
                continue
            frames = counts.get(rel, self._frames_per_video)
            if frames < need:
                short += 1
                continue
            keep.append(i)
            n_windows.append((frames - need) // self._sample_stride + 1)

        self._window_video = np.asarray(keep, dtype=np.int64)
        self._cum = np.cumsum(np.asarray(n_windows, dtype=np.int64))
        self._total = int(self._cum[-1]) if len(self._cum) else 0
        if self._total <= 0:
            raise ValueError(
                f"{self._root}: no usable window. {len(self._videos)} videos indexed, {missing} "
                f"absent on disk, {short} shorter than {need} frames (chunk_length="
                f"{self._chunk_length}), {no_fps} with an unmeasured generator. Extract "
                "Robbyant-Research/HumanGen human_data/part-*.tar.zst into $HUMANGEN_ROOT."
            )
        kept_rates = self._video_fps[np.asarray(keep, dtype=np.int64)]
        rate_mix = ", ".join(
            f"{rate:g}fps x{int(count)}"
            for rate, count in zip(*np.unique(kept_rates, return_counts=True))
        )
        log.info(
            f"humangen_human: {len(keep)}/{len(self._videos)} videos usable ({missing} absent, "
            f"{short} too short, {no_fps} unmeasured generator), {self._total} windows, "
            f"chunk_length={self._chunk_length}, width={HUMANGEN_HUMAN_ACTION_DIM}, rates: {rate_mix}"
        )

    # ---- shape / spec ------------------------------------------------------

    @property
    def action_dim(self) -> int:
        return HUMANGEN_HUMAN_ACTION_DIM

    def _action_spec(self) -> ActionSpec:
        return build_action_spec(*humangen_human_aligned_components())

    def _build_action_spec(self) -> ActionSpec:
        return self._action_spec()

    def _compute_idle_frames(self, action: torch.Tensor) -> int:
        return 0

    @classmethod
    def _stats_path(cls) -> Path:
        return normalizer_stats_dir() / f"{HUMANGEN_HUMAN_NAME}_aligned_stats.json"

    def __len__(self) -> int:
        return self._total

    def get_shuffle_blocks(self) -> list[tuple[int, int]]:
        """``(start, length)`` per video for ``ActionIterableShuffleDataset``."""
        blocks, prev = [], 0
        for cum in self._cum.tolist():
            blocks.append((prev, cum - prev))
            prev = cum
        return blocks

    # ---- item --------------------------------------------------------------

    def _encoder_cfg(self) -> dict[str, Any]:
        return {
            **(self._latent_action or {}),
            "num_aux_views": 2 * len(self._aux_keys),
        }

    def _window_at(self, idx: int) -> tuple[int, int]:
        pos = int(np.searchsorted(self._cum, idx, side="right"))
        prev = int(self._cum[pos - 1]) if pos > 0 else 0
        return int(self._window_video[pos]), (int(idx) - prev) * self._sample_stride

    def _window_action(self) -> tuple[torch.Tensor, torch.Tensor]:
        action, valid = humangen_human_action(self._chunk_length + 1)
        return torch.from_numpy(action), torch.from_numpy(valid)

    def action_window(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(action, action_valid)`` for window ``idx`` without decoding video."""
        self._window_at(int(idx))
        return self._window_action()

    def __getitem__(self, idx: int) -> dict[str, Any]:
        video_idx, start = self._window_at(int(idx))
        n_rows = self._chunk_length + 1
        fps = float(self._video_fps[video_idx])
        video = self._load_frames(self._videos[video_idx], start, n_rows, fps)
        action_t, valid_t = self._window_action()

        _t_clip, _views, action_t = truncate_to_clip(
            self._latent_action,
            {_VIDEO_KEY: video},
            action_t,
            video_idx,
            start,
            self._dp_epoch_hint,
        )
        video = _views[_VIDEO_KEY]
        valid_t = valid_t[: int(action_t.shape[0])]

        extras: dict[str, Any] = {}
        if self._latent_action is not None:
            extras["latent_action_present"] = torch.tensor(
                choose_present_slots(
                    self._latent_action, video_idx, start, self._dp_epoch_hint
                ),
                dtype=torch.bool,
            )
            extras.update(
                build_encoder_slots(
                    self._encoder_cfg(),
                    {_VIDEO_KEY: video},
                    core_key=self._core_key,
                    aux_keys=self._aux_keys,
                    camera_labels=[_CAMERA_LABEL],
                    episode_idx=video_idx,
                    start=start,
                    epoch=self._dp_epoch_hint,
                    dataset_name="HumanGenHuman",
                )
            )

        return self._build_result(
            mode=self._choose_mode(),
            video=video,
            action=action_t,
            ai_caption=self._captions[video_idx],
            action_valid=valid_t,
            conditioning_fps=torch.tensor(int(round(fps)), dtype=torch.long),
            **extras,
        )

    # ---- data access -------------------------------------------------------

    def _remember_frame_count(self, rel: str, count: int) -> None:
        cache = getattr(self, "_probed_frame_counts", None)
        if cache is None:
            cache = self._probed_frame_counts = {}
        if len(cache) >= 65536 and rel not in cache:
            cache.pop(next(iter(cache)))
        cache[rel] = int(count)

    def _get_video_frame_count(
        self, rel: str, video_path: Path, fps: float
    ) -> int | None:
        known = getattr(self, "_frame_counts", None) or {}
        if rel in known:
            return int(known[rel])
        probed_cache = getattr(self, "_probed_frame_counts", None) or {}
        if rel in probed_cache:
            return int(probed_cache[rel])
        probed = _probe_video_frame_count(video_path, fps)
        if probed is not None:
            self._remember_frame_count(rel, probed)
        return probed

    def _load_frames(
        self, rel: str, start: int, n_rows: int, fps: float
    ) -> torch.Tensor:
        """Decode ``[T, C, H, W]`` float frames in [0, 1], resized to ``view_hw``."""
        from lerobot.datasets.video_utils import decode_video_frames  # noqa: PLC0415

        if not np.isfinite(fps) or fps <= 0.0:
            raise ValueError(f"{rel}: fps must be positive and finite, got {fps!r}")
        video_path = self._video_root / rel
        actual_frames = self._get_video_frame_count(rel, video_path, fps)
        indices = (
            _clamp_frame_indices(start, n_rows, actual_frames)
            if actual_frames is not None
            else [start + i for i in range(n_rows)]
        )
        timestamps = [idx / fps for idx in indices]
        try:
            frames = decode_video_frames(video_path, timestamps, self._tolerance_s)
        except (ValueError, IndexError, RuntimeError) as exc:
            frames = None
            max_frame = indices[-1]
            for _ in range(4):
                if max_frame < 1:
                    break
                retry_indices = _clamp_frame_indices(start, n_rows, max_frame)
                if retry_indices == indices:
                    break
                indices = retry_indices
                timestamps = [idx / fps for idx in indices]
                try:
                    frames = decode_video_frames(
                        video_path, timestamps, self._tolerance_s
                    )
                    self._remember_frame_count(rel, max_frame)
                    break
                except (ValueError, IndexError, RuntimeError):
                    max_frame = indices[-1]
            if frames is None:
                raise exc
        return self._resize(frames)

    def _resize(self, frames: torch.Tensor) -> torch.Tensor:
        target_h, target_w = self._view_hw
        if int(frames.shape[-2]) == target_h and int(frames.shape[-1]) == target_w:
            return frames
        return F.interpolate(
            frames,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        )


__all__ = [
    "DEFAULT_VIEW_HW",
    "HUMANGEN_HUMAN_ACTION_DIM",
    "HUMANGEN_HUMAN_DOMAIN",
    "HUMANGEN_HUMAN_NAME",
    "HUMANGEN_HUMAN_NATIVE_DIM",
    "HumanGenHumanAlignedDataset",
    "fps_for_video",
    "generator_token",
    "heldout_robotwin_human_paths",
    "humangen_human_action",
    "humangen_human_aligned_components",
    "strip_icl_prefix",
]
