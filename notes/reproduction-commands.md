# Reproduction Commands

## Workspace Setup

```bash
mkdir -p /home/ae/turboquant-lab/{notes,artifacts,scripts,outputs,third_party}
git clone --depth 1 https://github.com/amirzandieh/QJL.git /home/ae/turboquant-lab/third_party/QJL
git clone --depth 1 https://github.com/gkamradt/LLMTest_NeedleInAHaystack.git /home/ae/turboquant-lab/third_party/LLMTest_NeedleInAHaystack
uv venv --python 3.12 /home/ae/turboquant-lab/.venv
uv sync --directory /home/ae/turboquant-lab --python /home/ae/turboquant-lab/.venv/bin/python
```

Or, after cloning this repo:

```bash
./scripts/bootstrap_third_party.sh
```

## Dependency Corrections

```bash
uv pip install --python /home/ae/turboquant-lab/.venv/bin/python ninja
uv pip install --python /home/ae/turboquant-lab/.venv/bin/python --index-url https://download.pytorch.org/whl/cu124 --upgrade --force-reinstall torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
uv pip install --python /home/ae/turboquant-lab/.venv/bin/python --upgrade --force-reinstall torch==2.11.0 nvidia-cuda-nvcc
uv pip install --python /home/ae/turboquant-lab/.venv/bin/python --reinstall numpy==1.26.4
uv pip install --python /home/ae/turboquant-lab/.venv/bin/python --reinstall nvidia-cudnn-cu13==9.19.0.56
uv pip install --python /home/ae/turboquant-lab/.venv/bin/python --reinstall nvidia-nccl-cu13==2.28.9
```

## Working Toolchain Variables

```bash
export CUDA_HOME=/home/ae/turboquant-lab/.venv/lib/python3.12/site-packages/nvidia/cu13
export CUDACXX=$CUDA_HOME/bin/nvcc
export TORCH_CUDA_ARCH_LIST=12.0
export PATH=/home/ae/turboquant-lab/.venv/bin:$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:/home/ae/turboquant-lab/.venv/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
```

## Build And Smoke Test

```bash
/home/ae/turboquant-lab/scripts/build_qjl.sh
/home/ae/turboquant-lab/scripts/run_smoke_qjl.sh
/home/ae/turboquant-lab/scripts/run_compare_qjl.sh
```

## Artifact Files

- `/home/ae/turboquant-lab/outputs/smoke_qjl_random.txt`
- `/home/ae/turboquant-lab/outputs/qjl_random_exact_comparison.txt`
- `/home/ae/turboquant-lab/outputs/uv_pip_list.txt`
- `/home/ae/turboquant-lab/outputs/nvcc_version.txt`
