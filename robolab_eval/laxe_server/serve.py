# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Policy server for RoboLab: window in, 16-step DROID action chunk out.

Per request (one env, one chunk), with ``frames`` = the 17 observed frames s-16..s:

1. previous latent: on the first chunk after an env reset, none (the policy uses its learned
   placeholder). By default (``--no-use-encoder``), subsequent chunks reuse the policy's own
   previous predicted latent (rounded through float16) and the server frees the 8B encoder tower
   from GPU memory after loading. With ``--use-encoder``, the codec's encoder re-encodes the 17
   frames s-16..s of the chunk just executed instead.
2. the latent policy predicts z(s) from frames s-6, s-4, s-2, s, the instruction and the previous
   latent.
3. the decoder decodes z(s) into 17 normalised action rows conditioned on the current observation
   and row 0 of the current state: ch 19 is the last gripper command the env executed
   (``state["last_gripper_cmd"]``, 0 at reset) and the measured jaw goes to channels 64 / 65. Row 0
   is dropped and the rest is un-normalised: [16, 66].
4. the gripper intent (ch 19) becomes the binary command: close iff >= ``--gripper-threshold``.

The codec checkpoint is refused unless its training ``config.yaml`` records the action layout
served here, including the sha256 of the normaliser stats file in ``--stats-dir``.

Example (``scripts/serve_policy.sh`` sets these from environment variables)::

    python -m laxe_server.serve \\
        --policy-ckpt <run>/epoch=9-step=30000.ckpt --policy-config <run>/config.yaml \\
        --processor-dir <XR-1 processor files> --codec-ckpt <codec run>/checkpoints/iter_000200000 \\
        --stats-dir <fitted normaliser stats dir> --vae-path <Wan2.2_VAE.pth> --port 8001
"""

from __future__ import annotations

import argparse
import os
import socket
import traceback
from typing import Any

import numpy as np
from laxe_server.protocol import (
    GRIPPER_CHANNEL,
    OP_ACT,
    OP_INFO,
    ProtocolError,
    recv_msg,
    send_msg,
    VIEWS,
)

WINDOW_FRAMES = 17


def default_dataset_env_vars() -> tuple[str, ...]:
    """Set placeholder defaults for dataset-root env vars resolved by the codec recipe but never read here."""
    from cosmos_framework.configs.base.experiment.action.posttrain_config.laxe_codec import (
        required_roots,
    )

    names = tuple(sorted(set(required_roots().values())))
    for env_var in names:
        os.environ.setdefault(env_var, "/nonexistent")
    return names


def fp16_round(z: np.ndarray) -> np.ndarray:
    """Round through float16, the precision extracted latents are stored in."""
    z16 = np.asarray(z, dtype=np.float32).astype(np.float16)
    if not np.isfinite(z16).all():
        raise ValueError("previous latent is not representable in float16")
    return z16.astype(np.float32)


class PolicyService:
    def __init__(self, args: argparse.Namespace) -> None:
        os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
        if args.stats_dir:
            os.environ["LAXE_ACTION_STATS_DIR"] = args.stats_dir
        default_dataset_env_vars()

        from laxe_server.decoder import LaxeDecoder
        from laxe_server.droid_actions import executed_gripper
        from laxe_server.policy import LatentPolicy

        self._executed_gripper = executed_gripper
        self.grip_threshold = float(args.gripper_threshold)
        if not 0.0 < self.grip_threshold < 1.0:
            raise SystemExit("--gripper-threshold must be in (0, 1)")
        self.chunk = int(args.action_chunk_size)
        if self.chunk + 1 != WINDOW_FRAMES:
            raise SystemExit(
                "the codec encodes 17-frame windows: --action-chunk-size must be 16"
            )
        self.seed = int(args.seed)
        self.view_hw = (int(args.view_h), int(args.view_w))
        self.use_encoder = bool(args.use_encoder)
        self.decoder = LaxeDecoder(
            args.codec_ckpt,
            args.experiment,
            stats_dir=args.stats_dir,
            checkpoint_config=args.codec_config,
            use_ema=bool(args.use_ema),
            use_encoder=self.use_encoder,
            num_steps=args.num_steps,
            guidance=args.guidance,
            vae_path=args.vae_path,
        )
        print(
            f"[server] layout {self.decoder.layout['members']} (config {self.decoder.layout['config']}); "
            f"normaliser {self.decoder.stats_path} sha256 {self.decoder.normalizer.get('sha256')}; "
            f"use_encoder={self.use_encoder}",
            flush=True,
        )
        self.policy = LatentPolicy(
            args.policy_ckpt,
            args.policy_config,
            args.processor_dir,
            vlm_config=args.vlm_config,
            attn=args.attn,
        )
        self.k = self.policy.n_latent
        self._prev_latent: dict[int, np.ndarray] = {}
        self._seen_envs: set[int] = set()

    def info(self) -> dict[str, Any]:
        return {
            "chunk": self.chunk,
            "action_dim": self.decoder.width,
            "num_latent_tokens": self.k,
            "use_encoder": self.use_encoder,
            "view_hw": list(self.view_hw),
            "gripper_threshold": self.grip_threshold,
            "normalizer": dict(self.decoder.normalizer),
            "checkpoint_config": self.decoder.layout["config"],
        }

    def act(self, req: dict[str, Any]) -> dict[str, Any]:
        frames = {v: np.asarray(req["frames"][v], dtype=np.uint8) for v in VIEWS}
        if any(f.shape[0] != WINDOW_FRAMES for f in frames.values()):
            raise ValueError(f"each view must carry {WINDOW_FRAMES} frames (s-16..s)")
        state = req["state"]
        instruction = str(req.get("instruction", ""))
        env_id = int(req.get("env_id", 0))
        if bool(req.get("reset", False)):
            self._prev_latent.pop(env_id, None)
            self._seen_envs.discard(env_id)

        if self.use_encoder:
            prev = (
                fp16_round(self.decoder.encode(frames, state, instruction, self.k))
                if env_id in self._seen_envs
                else None
            )
        else:
            prev = self._prev_latent.get(env_id)

        z = self.policy.predict(
            frames, instruction, episode=f"env{env_id}", prev_latent=prev
        )

        # The decoder conditions on the CURRENT observation as frame 0; the frame count is kept.
        dec_frames = {}
        for v, arr in frames.items():
            a = arr.copy()
            a[0] = arr[-1]
            dec_frames[v] = a
        actions = self.decoder.decode(
            z, dec_frames, state, instruction, int(req.get("seed", self.seed))
        )[: self.chunk].copy()
        actions[:, GRIPPER_CHANNEL] = self._executed_gripper(
            actions, self.grip_threshold
        )

        if self.use_encoder:
            self._seen_envs.add(env_id)
        else:
            self._prev_latent[env_id] = fp16_round(z)
        return {"actions": actions, "had_prev_latent": prev is not None}


def serve(
    service: PolicyService, host: str, port: int, *, timeout_s: float = 900.0
) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, int(port)))
    srv.listen(4)
    print(f"[server] listening on {host}:{port}", flush=True)
    while True:
        conn, addr = srv.accept()
        try:
            if timeout_s > 0:
                conn.settimeout(float(timeout_s))
            while True:
                try:
                    req = recv_msg(conn)
                except (ProtocolError, OSError) as exc:
                    print(
                        f"[server] closing connection from {addr}: {type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    break
                if req is None:
                    break
                try:
                    op = req.get("op")
                    if op == OP_INFO:
                        rep = service.info()
                    elif op == OP_ACT:
                        rep = service.act(req)
                    else:
                        rep = {"error": f"unknown op {op!r}"}
                except Exception as exc:  # noqa: BLE001  (reported to the client)
                    rep = {
                        "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
                    }
                try:
                    send_msg(conn, rep)
                except (ProtocolError, OSError) as exc:
                    print(
                        f"[server] failed sending reply to {addr}: {type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    break
        finally:
            conn.close()


def _bool(s: str) -> bool:
    return str(s).strip().lower() in ("1", "true", "yes", "on")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument(
        "--conn-timeout-s",
        type=float,
        default=900.0,
        help="Per-connection socket read/write timeout in seconds (<= 0 disables).",
    )
    # Latent policy.
    p.add_argument(
        "--policy-ckpt",
        required=True,
        help="Lightning checkpoint of the latent policy (e.g. step 30000).",
    )
    p.add_argument(
        "--policy-config",
        required=True,
        help="The config.yaml written by the policy's training run.",
    )
    p.add_argument(
        "--processor-dir",
        required=True,
        help="Directory with the XR-1 processor, tokenizer and chat-template files.",
    )
    p.add_argument(
        "--vlm-config",
        default="Qwen/Qwen3-VL-4B-Instruct",
        help="Qwen3-VL-4B-Instruct config (dir or hub id).",
    )
    p.add_argument("--attn", default="flash_attention_2")
    # Codec (decoder, and encoder of the previous latent).
    p.add_argument(
        "--codec-ckpt",
        required=True,
        help="Codec checkpoint iteration dir (DCP, with model/).",
    )
    p.add_argument("--experiment", default="laxe_codec")
    p.add_argument("--use-ema", type=_bool, default=True)
    p.add_argument(
        "--use-encoder",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Re-encode the previous 17-frame window with the 8B encoder for prev_latent. "
        "Default (--no-use-encoder): run encoder-free, feeding the policy's own previous latent.",
    )
    p.add_argument(
        "--vae-path",
        default="",
        help="Wan2.2 VAE weights (overrides model.config.tokenizer.vae_path).",
    )
    p.add_argument(
        "--stats-dir",
        default=os.environ.get("LAXE_ACTION_STATS_DIR", ""),
        help="Directory with the fitted normaliser stats the codec was trained with. "
        "Default: $LAXE_ACTION_STATS_DIR.",
    )
    p.add_argument(
        "--codec-config",
        default="",
        help="The codec run's config.yaml, whose action layout record is checked before the model "
        "loads. Default: <codec-ckpt>/config.yaml or the run directory's.",
    )
    p.add_argument("--num-steps", type=int, default=1)
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Decoder sampling seed, used for every chunk.",
    )
    p.add_argument(
        "--gripper-threshold",
        type=float,
        default=0.5,
        help="The decoded gripper intent (ch 19) closes the gripper iff >= this value.",
    )
    p.add_argument("--action-chunk-size", type=int, default=16)
    p.add_argument("--view-h", type=int, default=288)
    p.add_argument("--view-w", type=int, default=512)
    args = p.parse_args()
    serve(PolicyService(args), args.host, args.port, timeout_s=args.conn_timeout_s)


if __name__ == "__main__":
    main()
