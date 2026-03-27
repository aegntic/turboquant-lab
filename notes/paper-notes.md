# Paper Notes

## Working Title

Practical Reproduction Notes for TurboQuant on Consumer-Grade Hardware

## Intended Contribution

This is not a claim of novel algorithmic invention. It is a reproduction and systems note:

- public artifact traceability
- implementation assumptions
- hardware constraints
- deviations from the reference claims

## Sections

1. Problem framing
2. Source artifacts and provenance
3. Environment and hardware
4. Reproduction method
5. Implementation notes
6. Smoke-test results
7. Limits and threats to validity

## Required Evidence

- Precise environment versions
- Exact commands run
- Model and benchmark scope
- Failure cases
- Clear separation between reproduced facts and inferred behavior

## Reproduction Findings So Far

- A direct `uv` environment build was possible on this machine.
- The first stable low-level success required:
  1. `Python 3.12`
  2. `torch 2.11.0+cu130`
  3. packaged `nvidia-cuda-nvcc`
  4. explicit `CUDA_HOME` / `CUDACXX` pointing into the virtual environment
  5. a clean rebuild of the `QJL` CUDA extension after switching torch versions
- A `torch 2.6.0+cu124` branch matched the global CUDA toolchain better but did not support the laptop GPU architecture.
- Therefore, the successful reproduction path depended on an environment-local CUDA toolchain, not the machine-global compiler.
- After lockfile generation, the runtime still required explicit refreshes of `nvidia-cudnn-cu13` and `nvidia-nccl-cu13` before `torch` imported cleanly in a fresh shell.
- This should be documented as a practical packaging note rather than an algorithmic issue.
- The first quantitative validation artifact is a random exact-vs-approximate attention comparison with correlation around `0.78`; this is a sanity check, not a paper-quality benchmark.
