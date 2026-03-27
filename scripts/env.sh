#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAB_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_PY="$LAB_ROOT/.venv/bin/python"
CUDA_HOME="$LAB_ROOT/.venv/lib/python3.12/site-packages/nvidia/cu13"
CUDACXX="$CUDA_HOME/bin/nvcc"
NVIDIA_SITE_PACKAGES="$LAB_ROOT/.venv/lib/python3.12/site-packages/nvidia"

export LAB_ROOT
export VENV_PY
export CUDA_HOME
export CUDACXX
export TORCH_CUDA_ARCH_LIST="12.0"
export PATH="$LAB_ROOT/.venv/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$NVIDIA_SITE_PACKAGES/cudnn/lib:$NVIDIA_SITE_PACKAGES/cusparselt/lib:$NVIDIA_SITE_PACKAGES/nccl/lib:$NVIDIA_SITE_PACKAGES/nvshmem/lib:$LAB_ROOT/.venv/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
