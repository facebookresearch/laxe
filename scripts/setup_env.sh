#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Install the LAXE Python packages into the active conda environment or virtualenv (Python 3.13).
#   x86_64:  PyTorch 2.10.0 with CUDA 12.8, flash-attn 2.7.4.post1, Transformer Engine 2.12, NATTEN 0.21.6.dev6
#   aarch64: PyTorch 2.10.0 with CUDA 13.0, Transformer Engine 2.12, NATTEN 0.21.6.dev6 (NVIDIA's CUDA 13.0 wheel),
#            flash-attn 2.7.4.post1 built from source (no prebuilt wheel exists for PyTorch 2.10 on aarch64;
#            you may optionally set FLASH_ATTN_CUDA_ARCHS=100 for Blackwell-only builds; this script does not set it)
# flash-attn (x86_64), Transformer Engine and NATTEN are prebuilt wheels from NVIDIA's cosmos-dependencies index.
# NATTEN runs the codec's attention over packed (variable-length) sequences. With LAXE_BUILD_EXTENSIONS=1 the three
# are built from source instead (NATTEN 0.21.7 from PyPI). Source builds need the CUDA toolkit of PyTorch's CUDA
# version (CUDA_HOME, or nvcc on PATH); TORCH_CUDA_ARCH_LIST limits the build to your GPUs, e.g. "9.0" for H100.
# NATTEN takes its architectures from NATTEN_CUDA_ARCH (default: TORCH_CUDA_ARCH_LIST), or else builds for the
# visible GPU, so a source build on a host without a GPU needs one of the two.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python}
PIP=("$PY" -m pip)
COSMOS_INDEX=https://nvidia-cosmos.github.io/cosmos-dependencies/v1.5.0
TORCH_PINS=("torch==2.10.0" "torchvision==0.25.0" "torchcodec==0.10.0")

"$PY" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 13) else "LAXE needs Python 3.13, found " + sys.version.split()[0])'

# Without a target architecture and a visible GPU, the NATTEN build would skip its CUDA kernels.
if [[ "${LAXE_BUILD_EXTENSIONS:-0}" == 1 && -z "${NATTEN_CUDA_ARCH:-}${TORCH_CUDA_ARCH_LIST:-}" ]] \
  && ! nvidia-smi -L 2>/dev/null | grep -c '^GPU ' >/dev/null; then
  echo "setup_env: no GPU is visible to build NATTEN for; set TORCH_CUDA_ARCH_LIST (for example 9.0) or" \
    "NATTEN_CUDA_ARCH" >&2
  exit 1
fi

case "$(uname -m)" in
  x86_64)
    CU=cu128
    "${PIP[@]}" install "${TORCH_PINS[@]}"
    ;;
  aarch64)
    CU=cu130
    "${PIP[@]}" install "${TORCH_PINS[@]}" --index-url "https://download.pytorch.org/whl/${CU}"
    ;;
  *)
    echo "Unsupported CPU architecture: $(uname -m)" >&2
    exit 1
    ;;
esac

"${PIP[@]}" install -r requirements.txt "${TORCH_PINS[@]:0:2}"
# LeRobot's own pins exclude this diffusers and av; the dataset code needs only its dataset modules.
"${PIP[@]}" install --no-deps "lerobot==0.4.4"

if [[ "${LAXE_BUILD_EXTENSIONS:-0}" == 1 || "$CU" == cu130 ]]; then
  "${PIP[@]}" install --no-build-isolation "flash-attn==2.7.4.post1"
else
  "${PIP[@]}" install --extra-index-url "$COSMOS_INDEX" "flash-attn==2.7.4.post1+${CU}.torch210"
fi
if [[ "${LAXE_BUILD_EXTENSIONS:-0}" == 1 ]]; then
  NVTE_FRAMEWORK=pytorch "${PIP[@]}" install --no-build-isolation "transformer_engine[pytorch]==2.12.0"
else
  "${PIP[@]}" install --extra-index-url "$COSMOS_INDEX" "transformer-engine==2.12+${CU}.torch210"
fi
# NATTEN: the codec packs samples into variable-length sequences, which in this Cosmos attention frontend only NATTEN
# (or flash-attn 3 on Hopper, not installed here) runs: flash-attn 2 varlen is disabled, cuDNN varlen is not integrated.
if [[ "${LAXE_BUILD_EXTENSIONS:-0}" == 1 ]]; then
  if [[ -z "${NATTEN_CUDA_ARCH:-}" && -n "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
    # NATTEN wants compute capabilities separated by semicolons, without +PTX or arch suffixes: "9.0;10.0".
    NATTEN_CUDA_ARCH=$(sed -E 's/\+PTX//g; s/([0-9])[a-z]+/\1/g; s/[[:space:],;]+/;/g; s/^;|;$//g' <<<"$TORCH_CUDA_ARCH_LIST")
    export NATTEN_CUDA_ARCH
  fi
  "${PIP[@]}" install --no-build-isolation "natten==0.21.7"
elif [[ "$CU" == cu128 ]]; then
  "${PIP[@]}" install --extra-index-url "$COSMOS_INDEX" "natten==0.21.6.dev6+cu128.torch210"
else
  # NVIDIA's CUDA 13.0 aarch64 wheel (GB200/GB300 Blackwell, SM 10.0/10.3; set LAXE_BUILD_EXTENSIONS=1 for other GPUs).
  "${PIP[@]}" install --extra-index-url "$COSMOS_INDEX" "natten==0.21.6.dev6+cu130.torch210.gb300"
fi

# Run-time library paths, set whenever a conda environment is activated:
# - cuDNN from its pip package: Transformer Engine looks for cuDNN in the system first when a CUDA toolkit is found.
# - FFmpeg from conda for TorchCodec, with conda's libjpeg loaded first: torchvision bundles an older libjpeg with the
#   same soname, which FFmpeg's libtiff cannot use.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  hook="${CONDA_PREFIX}/etc/conda/activate.d/laxe_env.sh"
  mkdir -p "$(dirname "$hook")"
  cudnn_lib=$("$PY" -c 'import importlib.util, pathlib; s = importlib.util.find_spec("nvidia.cudnn"); print(pathlib.Path(next(iter(s.submodule_search_locations))) / "lib" if s else "")')
  {
    if [[ -d "$cudnn_lib" ]]; then
      echo "export LD_LIBRARY_PATH=\"${cudnn_lib}\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}\""
    fi
    if compgen -G "${CONDA_PREFIX}/lib/libavutil.so.*" >/dev/null; then
      # shellcheck disable=SC2016  # written unexpanded, expanded when the hook runs
      echo 'export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"'
      if [[ -e "${CONDA_PREFIX}/lib/libjpeg.so.8" ]]; then
        # shellcheck disable=SC2016
        echo 'export LD_PRELOAD="${CONDA_PREFIX}/lib/libjpeg.so.8${LD_PRELOAD:+:${LD_PRELOAD}}"'
      fi
    fi
  } >"$hook"
  # shellcheck source=/dev/null
  source "$hook"
fi

"$PY" scripts/check_env.py
