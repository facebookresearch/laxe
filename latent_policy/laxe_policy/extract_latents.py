# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Extract latents over the DROID training split.

For every window of every episode, run the frozen latent action encoder of a jointly trained
codec checkpoint once and store its `[K, 4096]` output keyed by `(episode, start)`.
The latent policy trains on these extracted latents (`laxe_policy.latent_index` reads them).

Output directory (one writer process per shard, shards are disjoint by episode):
    z_full_shard{SSSS}_part{PPPP}.npz        episode/start/flat int64, z float16 [N,K,4096] (last);
                                             with --save-labels, also action/action_valid
    z_full_shard{SSSS}_part{PPPP}.keys.json  [[episode, start], ...] (written after the npz)
    provenance_shard{SSSS}.json              checkpoint/config identity checked before resuming
    stats_shard{SSSS}.json                   the shard manifest

One process per GPU:
    torchrun --nproc-per-node=8 -m laxe_policy.extract_latents \\
        --checkpoint <codec>/checkpoints/iter_000200000 --dataset-root <droid root> \\
        --out <latents dir> --num-shards 92 --shard-offset 0
Then build the latent index once (writes `<latents dir>/latent_index.npz`):
    python -m laxe_policy.latent_index <latents dir>
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import os
import re
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np
from laxe_policy.codec_recipe import (
    _p_single_view_path,
    compose_with_pins as compose,
    dataset_option,
    dataset_root,
    DEFAULT_DATASET_KEY,
)

DEFAULT_EXPERIMENT = "laxe_codec_extract_droid"
DATASET = "droid"
LATENT_DIM = 4096

# Keys of the dataset node that are not prompt-format knobs of `ActionTransformPipeline`.
_NOT_A_PROMPT_KNOB = {"cfg_dropout_rate", "max_action_dim"}

PART_RE = re.compile(r"^z_full_shard(\d{4})_part(\d{4})\.npz$")


def _normalizer_file(domain: str) -> Path | None:
    """The member's fitted normalizer stats (`LAXE_ACTION_STATS_DIR`), e.g. `droid_aligned_stats.json`."""
    from cosmos_framework.data.generator.action.action_normalization import (
        normalizer_stats_dir,
    )

    path = normalizer_stats_dir() / f"{domain}_stats.json"
    return path if path.is_file() else None


def service_metadata(leaf: Any, ds_cfg: Any) -> dict[str, Any]:
    """The member's served identity, read off the built leaf and checked against the recipe."""
    from cosmos_framework.data.generator.action.domain_utils import (
        EMBODIMENT_TO_DOMAIN_ID,
        EMBODIMENT_TO_RAW_ACTION_DIM,
    )

    domain = str(getattr(leaf, "domain_name", ""))
    if not domain:
        raise SystemExit("the leaf declares no domain_name")
    width = int(getattr(leaf, "action_dim", 0))
    if (
        EMBODIMENT_TO_DOMAIN_ID.get(domain) != leaf.domain_id
        or EMBODIMENT_TO_RAW_ACTION_DIM.get(domain) != width
    ):
        raise SystemExit(
            f"{domain}: leaf identity differs from the serving domain/width tables"
        )
    if getattr(leaf, "action_normalization", None) != "block_affine":
        raise SystemExit(
            f"{domain}: the aligned dataset requires block_affine normalization"
        )
    latent_cfg = ds_cfg.get("latent_action") or {}
    if (
        int(latent_cfg.get("num_frames", 0)) != int(ds_cfg["chunk_length"]) + 1
        or int(latent_cfg.get("num_latent_tokens", 0)) <= 0
    ):
        raise SystemExit(
            f"{domain}: decoder chunk and encoder frame/K contract disagree"
        )
    frame_hw = latent_cfg.get("frame_hw")
    if not frame_hw or len(frame_hw) != 2:
        raise SystemExit(
            f"{domain}: dataset latent_action must declare per-view frame_hw"
        )
    frame_hw = [int(v) for v in frame_hw]
    view_hw = [int(v) for v in getattr(leaf, "_view_hw", frame_hw)]
    if frame_hw != view_hw:
        raise SystemExit(
            f"{domain}: encoder frame_hw={frame_hw} differs from leaf views {view_hw}"
        )
    if not domain.endswith("_aligned"):
        raise SystemExit(f"{domain}: not an aligned-layout domain")
    norm = _normalizer_file(domain)
    if norm is not None:
        raw = json.loads(norm.read_text())
        if (
            raw.get("method") != "block_affine"
            or int(raw.get("action_dim", width)) != width
        ):
            raise SystemExit(f"{norm.name}: not a block_affine fit of width {width}")
    return {
        "domain_name": domain,
        "domain_id": int(leaf.domain_id),
        "action_dim": width,
        "action_layout": "aligned",
        "aligned_stats_name": domain,
        "action_normalization": "block_affine",
        "normalizer_sha256": hashlib.sha256(norm.read_bytes()).hexdigest()
        if norm
        else None,
        "view_hw": view_hw,
        "encoder_frame_hw": frame_hw,
        "conditioning_fps": float(leaf.fps),
        "frame_stride": int(getattr(leaf, "_frame_stride", 1)),
        "archive_split": getattr(
            leaf, "_archive_split", dataset_option(ds_cfg, "archive_split")
        ),
        "exclude_tasks": sorted(
            getattr(
                leaf,
                "_exclude_tasks",
                dataset_option(ds_cfg, "exclude_tasks", ()) or (),
            )
        ),
        "num_frames": int(latent_cfg.get("num_frames", 0)),
        "num_latent_tokens": int(latent_cfg.get("num_latent_tokens", 0)),
    }


def install_eval_setup_overrides(use_ema: bool) -> None:
    """Inference setup for a training checkpoint: no guardrail, no torch.compile, EMA branch."""
    from cosmos_framework.inference import args as inference_args

    orig = inference_args.OmniSetupOverrides.build_setup

    def build_setup(self: Any, *a: Any, **kw: Any) -> Any:
        s = orig(self, *a, **kw)
        s.guardrails = False
        s.use_torch_compile = False
        s.use_ema_weights = use_ema
        return s

    inference_args.OmniSetupOverrides.build_setup = build_setup


def build_service(
    a: Any, overrides: list[str], ds_cfg: Any, meta: dict[str, Any]
) -> Any:
    """Load the codec checkpoint through the policy server (DCP `model/`, bf16)."""
    from cosmos_framework.scripts.action_policy_server_robolab import (
        RobolabPolicyService,
        RobolabServerArgs,
    )

    ov = list(overrides)
    if a.vae_path and not any(
        o.startswith("model.config.tokenizer.vae_path=") for o in ov
    ):
        ov.append(f"model.config.tokenizer.vae_path={a.vae_path}")
    hw = meta["encoder_frame_hw"]
    args = RobolabServerArgs(
        checkpoint_path=a.checkpoint,
        experiment=a.experiment,
        experiment_overrides=ov,
        allow_dcp_checkpoint=True,
        host="127.0.0.1",
        port=20086,
        num_steps=4,
        guidance=3.0,
        shift=5.0,
        seed=0,
        resolution=str(ds_cfg.get("resolution", "480")),
        image_height=int(hw[0]),
        image_width=int(hw[1]),
        action_chunk_size=int(ds_cfg["chunk_length"]),
        action_dim=int(meta["action_dim"]),
        conditioning_fps=float(meta["conditioning_fps"]),
        domain_name=str(meta["domain_name"]),
        checkpoint_config=str(a.checkpoint_config) if a.checkpoint_config else None,
        use_state=True,
        history_length=1,
        decode_video=False,
    )
    install_eval_setup_overrides(a.ema)
    return RobolabPolicyService(args)


def build_transform(svc: Any, ds_cfg: Any, latent_cfg: Any) -> Any:
    """The training transform with the text tokenizer and latent-action prompt enabled."""
    from cosmos_framework.data.generator.action.transforms import (
        ActionTransformPipeline,
    )

    def g(key: str, default: Any) -> Any:
        v = ds_cfg.get(key, default)
        return default if v is None else v

    model_max = getattr(getattr(svc.model, "config", None), "max_action_dim", None)
    kwargs: dict[str, Any] = {
        "max_action_dim": int(model_max) if isinstance(model_max, int) else 64,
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
        "latent_action": latent_cfg,
    }
    params = set(inspect.signature(ActionTransformPipeline.__init__).parameters) - {
        "self"
    }
    unforwarded = sorted(
        (set(ds_cfg.keys()) & params) - set(kwargs) - _NOT_A_PROMPT_KNOB
    )
    if unforwarded:
        raise SystemExit(
            f"the recipe sets transform options {unforwarded} that are not forwarded"
        )
    return ActionTransformPipeline(**kwargs)


def find_latent_encoder(model: Any) -> tuple[Any, Any]:
    enc = None
    for name, mod in model.named_modules():
        if name.split(".")[-1] == "latent_encoder":
            enc = mod
            break
    if enc is None:
        raise SystemExit(
            "the loaded model has no `latent_encoder` (model.config.latent_action.enabled?)"
        )
    lm = getattr(enc, "language_model", None)
    if lm is None:
        raise SystemExit("the encoder owns no language_model (its Qwen3-VL tower)")
    return enc, lm


def encoder_inputs(
    model: Any, transform: Any, sample: dict[str, Any], resolution: Any, k: int
) -> Any:
    """Run the transform on one leaf sample and let the model collect its encoder payload."""
    from cosmos_framework.data.generator.action.latent_action_prompt import (
        DECODER_LATENT_MARKER,
        LATENT_PAD,
    )
    from cosmos_framework.scripts.action_policy_server_robolab import (
        _build_data_batch_from_sample,
    )

    transformed = transform(dict(sample), resolution)
    if isinstance(transformed.get("ai_caption"), dict):
        transformed["ai_caption"] = json.dumps(transformed["ai_caption"])
    cap = transformed.get("ai_caption", "")
    if DECODER_LATENT_MARKER not in cap:
        transformed["ai_caption"] = cap + DECODER_LATENT_MARKER + LATENT_PAD * k
    enc_inputs = model._collect_latent_encoder_inputs(
        _build_data_batch_from_sample(transformed), None
    )
    if enc_inputs is None:
        raise SystemExit("the transform emitted no latent-encoder inputs")
    return enc_inputs


def encode_one(enc: Any, lm: Any, enc_inputs: Any, dtype: Any) -> Any:
    """One window -> `[K, 4096]`, packed exactly as the model's own encoder call."""
    import torch

    device = next(enc.parameters()).device
    moved = {
        f.name: getattr(enc_inputs, f.name).to(device)
        for f in dataclasses.fields(enc_inputs)
        if isinstance(getattr(enc_inputs, f.name, None), torch.Tensor)
    }
    if moved:
        enc_inputs = dataclasses.replace(enc_inputs, **moved)
    varlen = None
    if bool(getattr(enc.spec, "packed", False)):
        from cosmos_framework.model.generator.mot.latent_action_encoder import (
            pack_latent_encoder_inputs,
        )

        enc_inputs, varlen = pack_latent_encoder_inputs(enc_inputs)
    z, _kept, _diag = enc(lm, enc_inputs, dtype, varlen)
    if z.dim() != 3 or int(z.shape[0]) != 1:
        raise SystemExit(
            f"the encoder returned {tuple(z.shape)} for one window; expected [1, K, H]"
        )
    return z[0]


def _to_numpy(value: Any) -> np.ndarray:
    import torch

    if isinstance(value, torch.Tensor):
        t = value.detach().cpu()
        return (t.float() if t.is_floating_point() else t).numpy()
    return np.asarray(value)


class LabelAccumulator:
    """The window's own normalized action chunk and validity mask, row-aligned with `z`."""

    def __init__(self, chunk: int, domain_id: int, width: int) -> None:
        self.chunk, self.expect = chunk, (domain_id, width)
        self.rows: int | None = None
        self.width: int | None = None
        self.domain_id: int | None = None
        self._live: np.ndarray | None = None
        self._act: list[np.ndarray] = []
        self._valid: list[np.ndarray] = []

    def check(self, sample: Any, where: str) -> tuple[np.ndarray, np.ndarray]:
        if sample.get("action") is None:
            raise SystemExit(f"{where}: the sample carries no `action`")
        act = np.array(
            _to_numpy(sample["action"]), dtype=np.float32, copy=True, order="C"
        )
        if (
            act.ndim != 2
            or int(act.shape[0]) not in (self.chunk + 1, self.chunk)
            or int(act.shape[1]) <= 0
        ):
            raise SystemExit(f"{where}: `action` has shape {tuple(act.shape)}")
        if not np.isfinite(act).all():
            raise SystemExit(f"{where}: non-finite action labels")
        raw_valid = sample.get("action_valid")
        if raw_valid is None:
            valid = np.ones(act.shape, dtype=np.uint8)
        else:
            valid = np.array(_to_numpy(raw_valid), copy=True, order="C")
            if (
                tuple(valid.shape) != tuple(act.shape)
                or not np.isin(valid, (0, 1)).all()
            ):
                raise SystemExit(
                    f"{where}: `action_valid` is not a 0/1 mask of the action's shape"
                )
            valid = valid.astype(np.uint8, copy=False)
        if sample.get("domain_id") is None:
            raise SystemExit(f"{where}: the sample carries no `domain_id`")
        dom = _to_numpy(sample.get("domain_id")).reshape(-1)
        if dom.size != 1:
            raise SystemExit(f"{where}: `domain_id` is not one integer")
        got = (int(act.shape[0]), int(act.shape[1]), int(dom[0]))
        if self.rows is None:
            if (got[2], got[1]) != self.expect:
                raise SystemExit(
                    f"{where}: (domain_id, width)={(got[2], got[1])}, expected {self.expect}"
                )
            self.rows, self.width, self.domain_id = got
        elif got != (self.rows, self.width, self.domain_id):
            raise SystemExit(
                f"{where}: label shape/domain {got} differs from earlier windows"
            )
        return act, valid

    def append(self, act: np.ndarray, valid: np.ndarray) -> None:
        self._act.append(act)
        self._valid.append(valid)
        live = valid.any(axis=0)
        self._live = live if self._live is None else (self._live | live)

    def take(self) -> dict[str, np.ndarray]:
        if not self._act:
            return {}
        out = {
            "action": np.stack(self._act).astype(np.float32),
            "action_valid": np.stack(self._valid).astype(np.uint8),
        }
        self._act, self._valid = [], []
        return out

    def manifest(self, normalization: str | None) -> dict[str, Any]:
        case = (
            None if self.rows is None else ("B" if self.rows == self.chunk + 1 else "A")
        )
        return {
            "stored": True,
            "rows": self.rows,
            "width": self.width,
            "case": case,
            "action_dtype": "float32",
            "valid_dtype": "uint8",
            "domain_id": self.domain_id,
            "action_normalization": normalization,
            "live_channels": []
            if self._live is None
            else [int(i) for i in np.flatnonzero(self._live)],
        }


def _atomic_write(path: Path, write: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as fh:
        write(fh)
    os.replace(tmp, path)


PROVENANCE_VERSION = 2

PROVENANCE_FIELDS: tuple[str, ...] = (
    "provenance_version",
    "dataset_root_realpath",
    "checkpoint",
    "checkpoint_path",
    "decoder_config_sha256",
    "use_ema_weights",
    "experiment",
    "experiment_overrides",
    "dataset_key",
    "stride",
    "num_shards",
    "save_labels",
)

_MISSING: Any = object()
_UNSET: Any = object()


def _resolve_path_id(path: Any) -> str:
    """Canonical realpath identity for a local path (preserving URIs as-is)."""
    raw = str(path or "")
    if not raw or "://" in raw:
        return raw
    return os.path.realpath(os.path.expanduser(raw))


def _provenance_path(out: Path, shard: int) -> Path:
    return out / f"provenance_shard{shard:04d}.json"


def run_provenance(
    a: Any,
    *,
    num_shards: int,
    decoder_config_sha256: str | None = _UNSET,
    dataset_root_path: str | Path | None = None,
    experiment_overrides: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Versioned identity fields that every resumed part and shard in ``--out`` must agree on."""
    if decoder_config_sha256 is _UNSET:
        cfg_path = getattr(a, "checkpoint_config", None)
        cfg_sha = (
            hashlib.sha256(Path(cfg_path).read_bytes()).hexdigest()
            if cfg_path
            else None
        )
    else:
        cfg_sha = decoder_config_sha256
    raw_root = (
        dataset_root_path
        if dataset_root_path is not None
        else getattr(a, "dataset_root", "")
    )
    ckpt_path = _resolve_path_id(a.checkpoint)
    ckpt_id = str(a.checkpoint_id) if getattr(a, "checkpoint_id", "") else ckpt_path
    raw_overrides = (
        getattr(a, "experiment_overrides", ()) or ()
        if experiment_overrides is None
        else experiment_overrides
    )
    return {
        "provenance_version": PROVENANCE_VERSION,
        "dataset_root_realpath": _resolve_path_id(raw_root),
        "checkpoint": ckpt_id,
        "checkpoint_path": ckpt_path,
        "decoder_config_sha256": cfg_sha,
        "use_ema_weights": bool(a.ema),
        "experiment": str(a.experiment),
        "experiment_overrides": [str(o) for o in raw_overrides],
        "dataset_key": str(a.dataset_key),
        "stride": int(a.stride),
        "num_shards": int(num_shards),
        "save_labels": bool(getattr(a, "labels", False)),
    }


def _provenance_mismatches(
    existing: dict[str, Any], expected: dict[str, Any]
) -> list[str]:
    diffs: list[str] = []
    for key in PROVENANCE_FIELDS:
        old_val = existing.get(key, _MISSING)
        new_val = expected.get(key, _MISSING)
        if old_val is _MISSING:
            diffs.append(f"{key}: missing in existing provenance (current={new_val!r})")
        elif old_val != new_val or type(old_val) is not type(new_val):
            diffs.append(f"{key}: existing={old_val!r} vs current={new_val!r}")
    return diffs


def check_resume_provenance(
    out: Path,
    shard: int,
    expected: dict[str, Any],
    *,
    has_committed_parts: bool,
) -> None:
    """Refuse to resume or mix shards in ``out`` when any extraction provenance field disagrees."""
    stats_path = out / f"stats_shard{shard:04d}.json"
    prov_path = _provenance_path(out, shard)
    own_sources = [p for p in (stats_path, prov_path) if p.is_file()]

    peer_sources: list[Path] = []
    for pattern in ("stats_shard*.json", "provenance_shard*.json"):
        for p in sorted(out.glob(pattern)):
            if p not in own_sources:
                peer_sources.append(p)

    for src in own_sources + peer_sources:
        try:
            rec = json.loads(src.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(
                f"[extract] cannot read existing manifest {src}: {exc}; pass a fresh --out directory."
            ) from exc
        if not isinstance(rec, dict):
            raise SystemExit(
                f"[extract] invalid manifest {src}; pass a fresh --out directory."
            )
        diffs = _provenance_mismatches(rec, expected)
        if diffs:
            raise SystemExit(
                f"[extract] refusing to reuse {out}: {src.name} disagrees with this run "
                f"({'; '.join(diffs)}). Pass a fresh --out directory."
            )

    if has_committed_parts and not own_sources:
        raise SystemExit(
            f"[extract] refusing to resume shard {shard} in {out}: committed part files exist "
            f"without {stats_path.name} or {prov_path.name}, so extraction provenance "
            "cannot be verified. Pass a fresh --out directory."
        )
    if not own_sources and not peer_sources:
        other_committed = any(
            PART_RE.match(p.name) is not None and p.with_suffix(".keys.json").is_file()
            for p in out.glob("z_full_shard*_part*.npz")
        )
        if other_committed:
            raise SystemExit(
                f"[extract] refusing to reuse {out}: committed part files exist without any "
                "provenance or stats manifest, so extraction provenance cannot be verified. "
                "Pass a fresh --out directory."
            )


def write_shard_provenance(out: Path, shard: int, provenance: dict[str, Any]) -> None:
    data = json.dumps(provenance, indent=2).encode()
    _atomic_write(_provenance_path(out, shard), lambda fh: fh.write(data))


def resume_state(out: Path, shard: int) -> tuple[set[tuple[int, int]], int]:
    """Keys already committed by this shard (parts with a sidecar) and the next part number.

    A part without its `.keys.json` sidecar was interrupted between the two writes; it is removed
    and its windows are recomputed.
    """
    done: set[tuple[int, int]] = set()
    next_part = 0
    for p in sorted(out.glob(f"z_full_shard{shard:04d}_part*.npz")):
        m = PART_RE.match(p.name)
        if m is None:
            continue
        side = p.with_suffix(".keys.json")
        if not side.is_file():
            print(
                f"[extract] removing interrupted part {p.name} (no sidecar)", flush=True
            )
            p.unlink()
            continue
        done.update((int(e), int(s)) for e, s in json.loads(side.read_text()))
        next_part = max(next_part, int(m.group(2)) + 1)
    return done, next_part


def resolve_shard(a: Any) -> tuple[int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    num_shards = a.num_shards if a.num_shards is not None else world
    shard = a.shard if a.shard is not None else a.shard_offset + rank
    return shard, num_shards


def _free_local_port() -> int:
    """A TCP port on 127.0.0.1 that is free now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def prepare_environment(a: Any) -> int:
    """Make this process a single-rank job reading DROID from `--dataset-root`; returns the local rank."""
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    os.environ["DROID_ROOT"] = str(a.dataset_root)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    os.environ.pop("TORCHELASTIC_USE_AGENT_STORE", None)
    os.environ.update(
        {
            "WORLD_SIZE": "1",
            "RANK": "0",
            "GROUP_RANK": "0",
            "LOCAL_WORLD_SIZE": "1",
            "LOCAL_RANK": str(local_rank),
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(
                a.master_port_base + local_rank
                if a.master_port_base
                else _free_local_port()
            ),
        }
    )
    return local_rank


def parse_args(argv: list[str] | None = None) -> Any:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--checkpoint",
        required=True,
        help="codec iteration directory holding the DCP `model/`",
    )
    p.add_argument(
        "--dataset-root",
        required=True,
        type=Path,
        help="DROID LeRobot root (exported as DROID_ROOT)",
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--vae-path",
        default="",
        help="local Wan2.2 VAE weights (model.config.tokenizer.vae_path)",
    )
    p.add_argument(
        "--checkpoint-config",
        type=Path,
        help="the codec's saved config.yaml (validated against the served layout and hashed into the manifest)",
    )
    p.add_argument(
        "--checkpoint-id",
        default="",
        help="name recorded as `checkpoint` (default: --checkpoint)",
    )
    p.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    p.add_argument("--experiment-overrides", nargs="*", default=[])
    p.add_argument("--dataset-key", default=DEFAULT_DATASET_KEY)
    p.add_argument("--stride", type=int, default=4, help="spacing of window starts")
    p.add_argument(
        "--shard", type=int, default=None, help="default: --shard-offset + RANK"
    )
    p.add_argument("--shard-offset", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=None, help="default: WORLD_SIZE")
    p.add_argument(
        "--flush-every", type=int, default=4000, help="windows per part file"
    )
    p.add_argument(
        "--limit-episodes",
        type=int,
        default=0,
        help="process only the first N episodes of the shard (a quick test)",
    )
    p.add_argument(
        "--save-labels",
        dest="labels",
        action="store_true",
        default=False,
        help="also store per-window action and action_valid arrays in each part file (off by default)",
    )
    p.add_argument(
        "--no-labels",
        dest="labels",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        "--no-ema", dest="ema", action="store_false", help="use the raw `net` weights"
    )
    p.add_argument(
        "--master-port-base",
        type=int,
        default=0,
        help="port of each process's one-rank process group, plus its local rank (default: a free port)",
    )
    p.add_argument(
        "--commit", default="unpinned", help="code version recorded in the manifest"
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    shard, num_shards = resolve_shard(a)
    if not 0 <= shard < num_shards:
        print(
            f"[extract] shard {shard} is outside --num-shards {num_shards}; nothing to do",
            flush=True,
        )
        return 0
    local_rank = prepare_environment(a)
    a.out.mkdir(parents=True, exist_ok=True)

    import torch
    from hydra.utils import instantiate
    from laxe_policy import window_index as WI

    cfg, ds_cfg, latent_cfg, pins = compose(
        a.experiment, list(a.experiment_overrides), a.dataset_key
    )
    chunk = int(ds_cfg.get("chunk_length", 0))
    WI.check_stride_alignment(
        a.stride, chunk, sample_stride=int(ds_cfg.get("sample_stride", 1) or 1)
    )
    k_expect = int(latent_cfg.get("num_latent_tokens", 0) or 0)
    print(
        f"[extract] experiment={a.experiment} key={a.dataset_key} chunk={chunk} K={k_expect} shard={shard}/{num_shards}",
        flush=True,
    )
    leaf = WI.unwrap_leaf(instantiate(ds_cfg))
    meta = service_metadata(leaf, ds_cfg)
    meta["decoder_config_sha256"] = (
        hashlib.sha256(a.checkpoint_config.read_bytes()).hexdigest()
        if a.checkpoint_config
        else None
    )

    effective_overrides = list(pins) + list(a.experiment_overrides)
    resolved_ds_root = dataset_root(ds_cfg, leaf) or a.dataset_root
    provenance = run_provenance(
        a,
        num_shards=num_shards,
        decoder_config_sha256=meta["decoder_config_sha256"],
        dataset_root_path=resolved_ds_root,
        experiment_overrides=effective_overrides,
    )
    windows, key_convention = WI.plan_windows(
        leaf, shard=shard, num_shards=num_shards, stride=a.stride
    )
    if not windows:
        raise SystemExit(f"shard {shard} of {num_shards} covers no episodes")
    idx = [(w.flat, w.episode, w.start) for w in windows]
    if a.limit_episodes:
        keep = set(sorted({e for _, e, _ in idx})[: a.limit_episodes])
        idx = [t for t in idx if t[1] in keep]
    has_committed_parts = any(
        PART_RE.match(p.name) is not None and p.with_suffix(".keys.json").is_file()
        for p in a.out.glob(f"z_full_shard{shard:04d}_part*.npz")
    )
    check_resume_provenance(
        a.out, shard, provenance, has_committed_parts=has_committed_parts
    )
    done, part = resume_state(a.out, shard)
    planned = len(idx)
    idx = [t for t in idx if (t[1], t[2]) not in done]
    n_prev = planned - len(idx)
    print(
        f"[extract] {planned} windows over {len({w.episode for w in windows})} episodes, {n_prev} already written; key_convention={key_convention}",
        flush=True,
    )
    stats_path = a.out / f"stats_shard{shard:04d}.json"
    if not idx and stats_path.is_file():
        print(f"[extract] shard {shard} already complete", flush=True)
        return 0
    write_shard_provenance(a.out, shard, provenance)

    torch.cuda.set_device(local_rank)
    svc = build_service(a, list(a.experiment_overrides), ds_cfg, meta)
    use_ema = bool(getattr(svc.setup_args, "use_ema_weights", None))
    if use_ema != a.ema:
        raise SystemExit(
            f"the service loaded use_ema_weights={use_ema}, requested {a.ema}"
        )
    model = svc.model
    enc, lm = find_latent_encoder(model)
    transform = build_transform(svc, ds_cfg, ds_cfg.get("latent_action") or latent_cfg)
    resolution = svc.cfg.resolution
    if str(ds_cfg.get("resolution", "")) and str(resolution) != str(
        ds_cfg.get("resolution")
    ):
        raise SystemExit(
            f"the service resolution {resolution!r} differs from the recipe's"
        )
    dtype = torch.bfloat16
    labels = (
        LabelAccumulator(chunk, meta["domain_id"], meta["action_dim"])
        if a.labels
        else None
    )

    eps: list[int] = []
    starts: list[int] = []
    flats: list[int] = []
    zs: list[np.ndarray] = []
    skipped: list[tuple[int, int, str]] = []
    slot_totals: dict[int, int] = {}
    n_slots = -1
    n_written, n_el, s1, s2, amax = 0, 0, 0.0, 0.0, 0.0
    t0 = time.time()

    def flush() -> None:
        nonlocal part, eps, starts, flats, zs
        if not eps:
            return
        z16 = np.stack(zs).astype(np.float16)
        if not np.isfinite(z16).all():
            raise SystemExit(
                f"non-finite latents after the float16 cast in part {part}"
            )
        arrays = {
            "episode": np.asarray(eps, dtype=np.int64),
            "start": np.asarray(starts, dtype=np.int64),
            "flat": np.asarray(flats, dtype=np.int64),
            **(labels.take() if labels is not None else {}),
            "z": z16,  # last: readers size a part by the z member's offset
        }
        path = a.out / f"z_full_shard{shard:04d}_part{part:04d}.npz"
        _atomic_write(path, lambda fh: np.savez(fh, **arrays))
        keys = json.dumps([[int(e), int(s)] for e, s in zip(eps, starts)]).encode()
        _atomic_write(path.with_suffix(".keys.json"), lambda fh: fh.write(keys))
        print(f"[extract] wrote {path.name}  n={len(eps)}", flush=True)
        part += 1
        eps, starts, flats, zs = [], [], [], []

    with torch.inference_mode():
        for i, (flat, ep, start) in enumerate(idx):
            where = f"window (episode {ep}, start {start}, flat {flat})"
            try:
                sample = WI.build_sample(leaf, flat)
            except Exception as exc:  # noqa: BLE001 -- an undecodable window is skipped and recorded
                skipped.append((ep, start, f"{type(exc).__name__}: {exc}"))
                if len(skipped) > max(10, 0.001 * len(idx)):
                    raise SystemExit(
                        f"{len(skipped)} decode failures in {i + 1} windows: {skipped[:3]}"
                    ) from exc
                continue
            sup, tot = WI.supplied_report(sample)
            if sup != tot:
                raise SystemExit(
                    f"{where} supplied {sup} of {tot} encoder slots; every camera must be kept"
                )
            if n_slots < 0:
                n_slots = tot
            elif tot != n_slots:
                raise SystemExit(
                    f"{where} has {tot} encoder slots, earlier windows had {n_slots}"
                )
            slot_totals[tot] = slot_totals.get(tot, 0) + 1
            lab = labels.check(sample, where) if labels is not None else None
            enc_in = encoder_inputs(model, transform, sample, resolution, k_expect)
            z = encode_one(enc, lm, enc_in, dtype)
            if int(z.shape[0]) != k_expect or int(z.shape[1]) != LATENT_DIM:
                raise SystemExit(
                    f"the encoder returned {tuple(z.shape)}, expected ({k_expect}, {LATENT_DIM})"
                )
            zf = z.float().cpu().numpy()
            n_el += zf.size
            s1 += float(zf.sum())
            s2 += float((zf.astype(np.float64) ** 2).sum())
            amax = max(amax, float(np.abs(zf).max()))
            eps.append(ep)
            starts.append(start)
            flats.append(flat)
            zs.append(zf)
            if lab is not None:
                labels.append(*lab)
            n_written += 1
            if len(zs) >= a.flush_every:
                flush()
            if i and i % 500 == 0:
                rate = (i + 1) / (time.time() - t0)
                print(
                    f"[extract] {i + 1}/{len(idx)}  {rate:.2f} win/s  eta {(len(idx) - i - 1) / max(rate, 1e-9) / 60:.1f} min",
                    flush=True,
                )
    flush()

    mean = s1 / max(n_el, 1)
    var = s2 / max(n_el, 1) - mean * mean
    psv_path = _p_single_view_path(ds_cfg)
    num_aux = int((ds_cfg.get("latent_action") or {}).get("num_aux_views", 0) or 0)
    stats = {
        "shard": shard,
        "num_shards": num_shards,
        "windows": n_prev + n_written,
        "resumed": bool(n_prev),
        "resumed_skipped": int(n_prev),
        "windows_planned": planned,
        "skipped": len(skipped),
        "skipped_windows": skipped[:50],
        "K": k_expect,
        "chunk_length": chunk,
        "stride": a.stride,
        "dataset": DATASET,
        "dataset_key": a.dataset_key,
        **meta,
        "dataset_root": dataset_root(ds_cfg, leaf),
        "labels": labels.manifest(meta["action_normalization"])
        if labels is not None
        else {"stored": False},
        "layout": {
            "num_frames": int(latent_cfg.get("num_frames", 0) or 0),
            "num_latent_tokens": int(latent_cfg.get("num_latent_tokens", 0) or 0),
        },
        "key_convention": key_convention,
        "leaf_class": type(leaf).__name__,
        "leaf_len": int(len(leaf)),
        "p_single_view": float(dataset_option(ds_cfg, "p_single_view"))
        if psv_path is not None
        else None,
        "per_view_drop": bool(latent_cfg.get("per_view_drop", False)),
        "per_view_keep_all": bool(latent_cfg.get("per_view_keep_all", False)),
        "view_policy": dataset_option(ds_cfg, "view_policy"),
        "camera_mode": dataset_option(ds_cfg, "camera_mode"),
        "n_cams": 1 + num_aux // 2,
        "num_aux_views": num_aux,
        "slots_per_window": int(n_slots),
        "slot_totals": {str(k): int(v) for k, v in sorted(slot_totals.items())},
        "slot_totals_allowed": [],
        "all_views_verified": bool(n_written > 0 and n_slots > 0),
        "provenance_version": provenance["provenance_version"],
        "dataset_root_realpath": provenance["dataset_root_realpath"],
        "experiment": provenance["experiment"],
        "experiment_overrides": provenance["experiment_overrides"],
        "checkpoint": provenance["checkpoint"],
        "checkpoint_path": provenance["checkpoint_path"],
        "checkpoint_local": a.checkpoint,
        "use_ema_weights": use_ema,
        "weight_branch": "net_ema" if use_ema else "net",
        "save_labels": provenance["save_labels"],
        "pins": provenance["experiment_overrides"],
        "commit": a.commit,
        "elapsed_s": round(time.time() - t0, 1),
        "windows_per_s": round(len(idx) / max(time.time() - t0, 1e-9), 3),
        "z_elem_mean": round(mean, 6),
        "z_elem_std": round(float(max(var, 0.0) ** 0.5), 6),
        "z_elem_absmax": round(amax, 6),
    }
    stats_bytes = json.dumps(stats, indent=2).encode()
    _atomic_write(stats_path, lambda fh: fh.write(stats_bytes))
    print(
        f"[extract] shard {shard} done: {n_written} windows written, {len(skipped)} skipped",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
