# TurboQuant Lab Log

## Session Goal

Build the closest practical local reproduction of the public `TurboQuant` / `QJL` stack on this machine, using `uv` for Python environment management and documenting the process as we go.

## Current Date

- 2026-03-27

## Machine Snapshot

- OS: Ubuntu 25.10
- GPU: NVIDIA GeForce RTX 5070 Ti Laptop GPU
- VRAM: 12227 MiB
- Driver: 580.126.09
- CUDA compiler: 12.4
- Python available: 3.13.7 and 3.12.12
- `uv`: 0.9.16
- `bun`: 1.3.4
- `ffmpeg`: 7.1.1
- Free disk at `/`: about 436G

## Working Hypothesis

- We have enough public information to build a credible prototype.
- We do not yet have evidence that we can exactly reproduce Google's published numbers.
- Public `QJL` code exists.
- Public `TurboQuant` paper exists.
- `Needle In A Haystack` exists as an evaluation framework, but it is not the quantization method itself.

## Sources In Scope

- Google Research blog post on `TurboQuant`
- `amirzandieh/QJL`
- `arXiv:2504.19874v1`
- `gkamradt/LLMTest_NeedleInAHaystack`

## Process Notes

### 2026-03-27 15:46 local

- Created `/home/ae/turboquant-lab` with `notes`, `artifacts`, `scripts`, `outputs`, and `third_party`.
- Confirmed local prerequisites for an initial attempt:
  - GPU present and CUDA compiler available
  - `uv` installed
  - `bun` installed if JS tooling becomes useful later
- Confirmed the current Python environment does not yet have `torch`, `transformers`, or `flash-attn`.
- Confirmed `python3.12` is available locally, which matters because the public `QJL` requirements target Python 3.12.

### 2026-03-27 15:47-15:49 local

- Cloned:
  - `/home/ae/turboquant-lab/third_party/QJL`
  - `/home/ae/turboquant-lab/third_party/LLMTest_NeedleInAHaystack`
- Created a `uv` virtual environment at `/home/ae/turboquant-lab/.venv`.
- Added a local `pyproject.toml` instead of trusting the raw `QJL` environment export, because the upstream `requirements.txt` mixes Python dependencies with a much larger pinned environment snapshot.
- Ran `uv sync` for a minimal dependency set.
- Important unexpected outcome:
  - `uv sync` resolved `torch 2.11.0+cu130`
  - that build recognized the laptop GPU correctly
  - but the first CUDA extension build failed because local `nvcc` was `12.4`, which did not match `torch.version.cuda == 13.0`

### 2026-03-27 15:50-15:52 local

- Tried the obvious fix: move to `torch 2.6.0+cu124` to match the machine's global CUDA 12.4 compiler.
- Result:
  - extension build was no longer blocked by the same major mismatch
  - but PyTorch warned that this build did not support the GPU's `sm_120` architecture
- Conclusion:
  - matching global CUDA alone was not enough
  - newer GPU support mattered more than using the system toolchain

### 2026-03-27 15:53-16:00 local

- Installed `nvidia-cuda-nvcc` into the `uv` environment.
- Located packaged compiler at:
  - `/home/ae/turboquant-lab/.venv/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc`
- Switched back to `torch 2.11.0+cu130`.
- Forced the QJL extension build to use the packaged CUDA 13.2 compiler instead of the machine's global CUDA 12.4 compiler.
- Clean rebuild was required after the torch switch; otherwise the built `.so` files failed to import with an undefined `torch` symbol.
- After the clean rebuild, the CUDA extension loaded successfully.

### 2026-03-27 16:01 local

- Wrote `scripts/smoke_qjl_random.py` to exercise the core QJL path on random tensors instead of jumping straight to model weights.
- Wrote reusable scripts:
  - `/home/ae/turboquant-lab/scripts/env.sh`
  - `/home/ae/turboquant-lab/scripts/build_qjl.sh`
  - `/home/ae/turboquant-lab/scripts/run_smoke_qjl.sh`
- Successful smoke test result through the scripted path:
  - `torch_version: 2.11.0+cu130`
  - `torch_cuda_version: 13.0`
  - device: `NVIDIA GeForce RTX 5070 Ti Laptop GPU`
  - `build_seconds: 0.084771`
  - `score_seconds: 0.005441`
  - `scores_shape: (1, 4, 1, 64)`
- Saved artifacts:
  - `/home/ae/turboquant-lab/outputs/smoke_qjl_random.txt`
  - `/home/ae/turboquant-lab/outputs/uv_pip_list.txt`
  - `/home/ae/turboquant-lab/outputs/nvcc_version.txt`

### 2026-03-27 16:03-16:06 local

- Added the working dependency intent into `pyproject.toml` and generated `uv.lock`.
- Ran `uv sync --locked` to verify the environment from the lockfile.
- New issue surfaced:
  - `torch` import failed from a clean shell due to missing `libcudnn.so.9`
  - after fixing that, it failed again on missing `libnccl.so.2`
- Root cause:
  - the relevant NVIDIA runtime wheels were present in package metadata, but the actual runtime libraries needed an explicit reinstall
- Recovery steps:
  - reinstalled `nvidia-cudnn-cu13==9.19.0.56`
  - reinstalled `nvidia-nccl-cu13==2.28.9`
  - expanded `scripts/env.sh` to include the packaged NVIDIA library directories on `LD_LIBRARY_PATH`
- Result:
  - the locked, scripted path now works again
  - the final smoke test still passes after these corrections

### 2026-03-27 16:07 local

- Added `scripts/compare_qjl_exact_random.py` and `scripts/run_compare_qjl.sh`.
- Ran a first exact-vs-approximate comparison on random tensors.
- Result on the toy random setup:
  - `mae: 7.056253433227539`
  - `rmse: 8.951176643371582`
  - `max_abs_error: 27.85565948486328`
  - `pearson_corr: 0.7800223231315613`
- Interpretation:
  - good enough to show the QJL path is producing structured, non-random scores
  - not enough to claim paper-level quality from this toy setup
- Saved artifact:
  - `/home/ae/turboquant-lab/outputs/qjl_random_exact_comparison.txt`

## Open Questions

- Is there an official public `TurboQuant` implementation, or do we need to implement from the paper?
- Can this 12 GB laptop GPU handle a meaningful long-context smoke test, or do we need a reduced-scope validation?
- Which subset of the benchmark stack is realistic for a same-day first pass?

## Current Verdict

- We have a working local QJL kernel build and a passing random-tensor smoke test on this machine.
- We also have a first exact-vs-approximate random-score comparison artifact.
- That is enough to say the core low-level path is real locally.
- It is not yet the same as reproducing the paper's model-level or benchmark-level claims.
- The environment recipe is now strong enough to hand to someone else, with the caveat that the NVIDIA runtime wheels were touchier than expected.
