# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Check the LAXE Python environment: package versions, FFmpeg and, on a GPU, Transformer Engine, flash-attn and
attention over packed (variable-length) sequences. Without a visible GPU the GPU checks are skipped."""

import importlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED = [
    "torch",
    "torchvision",
    "torchcodec",
    "transformers",
    "diffusers",
    "lerobot",
    "lightning",
    "mmengine",
    "liger_kernel",
    "hydra",
    "transformer_engine",
    "flash_attn",
    "natten",
]


def check_packages() -> list[str]:
    missing = []
    for name in REQUIRED:
        try:
            module = importlib.import_module(name)
        except ImportError as e:
            print(f"{name:20s} not importable: {e}")
            missing.append(name)
            continue
        print(f"{name:20s} {getattr(module, '__version__', '')}")
    return missing


def driver_lists_gpus() -> bool:
    """Whether nvidia-smi runs and lists a GPU."""
    try:
        listing = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return listing.returncode == 0 and "GPU " in listing.stdout


def check_gpu() -> list[str]:
    import torch

    print(f"GPU: {torch.cuda.get_device_name(0)}, PyTorch CUDA {torch.version.cuda}")
    from transformer_engine.pytorch.optimizers import FusedAdam

    param = torch.nn.Parameter(torch.ones(8, device="cuda"))
    param.grad = torch.ones_like(param)
    FusedAdam([param], lr=1e-3).step()
    print("Transformer Engine FusedAdam: ok")
    from flash_attn import flash_attn_func

    q = torch.randn(1, 64, 4, 64, device="cuda", dtype=torch.bfloat16)
    flash_attn_func(q, q, q)
    print("flash-attn: ok")
    return check_varlen_attention()


def check_varlen_attention() -> list[str]:
    """The codec packs samples into variable-length sequences: an attention backend must run them."""
    import torch

    sys.path.insert(0, os.path.join(ROOT, "cosmos_framework"))
    try:
        from cosmos_framework.model.attention import attention
        from cosmos_framework.model.attention.backends import choose_backend
    except ImportError as e:
        print(f"Cannot import the codec's attention frontend: {e}")
        return ["varlen-attention"]

    # The codec's Qwen3-VL attention: 32 query heads and 8 key/value heads of dimension 128.
    q_shape, kv_shape = torch.Size([1, 1024, 32, 128]), torch.Size([1, 1024, 8, 128])
    chosen = {
        mode: choose_backend(
            query_shape=q_shape,
            key_shape=kv_shape,
            value_shape=kv_shape,
            dtype=torch.bfloat16,
            device=torch.device("cuda"),
            requires_grad=requires_grad,
            is_causal=False,
            causal_type=None,
            is_varlen=True,
            raise_error=False,
        )
        for mode, requires_grad in (("training", True), ("inference", False))
    }
    if None in chosen.values():
        print(
            "No attention backend runs variable-length (packed) sequences on this GPU; install NATTEN "
            "(scripts/setup_env.sh)."
        )
        return ["varlen-attention"]
    # Two packed sequences: forward only (inference), then forward and backward (training).
    seqlens = torch.tensor([384, 640], device="cuda", dtype=torch.int32)
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    try:
        for grad in (False, True):
            q = torch.randn(q_shape, **opts, requires_grad=grad)
            k = torch.randn(kv_shape, **opts, requires_grad=grad)
            v = torch.randn(kv_shape, **opts, requires_grad=grad)
            out = attention(q, k, v, seqlens_Q=seqlens, seqlens_KV=seqlens)
            if grad:
                out.float().sum().backward()
        torch.cuda.synchronize()
    except Exception as e:  # any failure here means the codec cannot run on this GPU
        print(f"Variable-length attention failed: {type(e).__name__}: {e}")
        return ["varlen-attention"]
    training, inference = chosen["training"], chosen["inference"]
    print(f"Variable-length attention: {training} (training), {inference} (inference)")
    return []


def check_ffmpeg() -> list[str]:
    try:
        from torchcodec.decoders import VideoDecoder  # noqa: F401
    except (ImportError, OSError, RuntimeError) as e:
        print(
            f"TorchCodec cannot load FFmpeg ({type(e).__name__}); install FFmpeg 4-8 (see README)."
        )
        return ["ffmpeg"]
    print("TorchCodec and FFmpeg: ok")
    return []


def main() -> int:
    failed = check_packages()
    gpu_skipped = False
    if "torch" not in failed:
        import torch

        if torch.version.cuda is None:
            print(f"PyTorch {torch.__version__} has no CUDA; run scripts/setup_env.sh.")
            failed.append("cuda")
        elif torch.cuda.is_available():
            if not {"transformer_engine", "flash_attn"} & set(failed):
                failed += check_gpu()
        elif "CUDA_VISIBLE_DEVICES" not in os.environ and driver_lists_gpus():
            print(
                f"nvidia-smi lists GPUs, but PyTorch (CUDA {torch.version.cuda}) cannot use them; the NVIDIA "
                "driver must support this CUDA version (README, Installation)."
            )
            failed.append("cuda")
        else:
            gpu_skipped = True
            print(
                "WARNING: no CUDA GPU is visible, so the GPU checks (Transformer Engine, flash-attn, "
                "variable-length attention) were skipped; run `python scripts/check_env.py` on a GPU machine."
            )
    if "torchcodec" not in failed:
        failed += check_ffmpeg()
    if failed:
        print(f"Problems: {', '.join(failed)}")
        return 1
    print(
        "Environment OK (GPU checks skipped: no GPU visible)."
        if gpu_skipped
        else "Environment OK."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
