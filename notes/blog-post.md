# Blog Post Draft

## Working Title

From Paper to Laptop GPU: Trying to Rebuild TurboQuant on a 12 GB RTX 5070 Ti

## Angle

This piece should read like an engineering field report:

- What the public research claims
- What artifacts are actually available
- What happened when we tried to make it real on a non-H100 machine
- What worked, what failed, and what that means

## Key Questions To Answer

- How much of `TurboQuant` is directly reproducible from public material?
- How much leverage does the older `QJL` repo provide?
- What breaks first on a consumer laptop GPU?
- Which headline claims survive contact with local reality?

## Notes

- Start with the gap between the blog headline and the public paper / repo state.
- Keep hard numbers and timestamps in the narrative.
- Capture dead ends, especially dependency and memory issues.
- Strong hook:
  - the machine-level story is not just "install dependencies"
  - the real obstacle was that the PyTorch build that saw the GPU did not match the machine's CUDA compiler, while the build that matched the compiler did not support the GPU architecture
- Good middle section:
  - why the packaged `nvidia-cuda-nvcc` path was the breakthrough
- Good late-act detail:
  - even after locking the environment, `torch` still failed until `cuDNN` and `NCCL` runtime wheels were explicitly refreshed
- Good ending:
  - we got the core QJL quantization path running locally without pretending we reproduced the whole TurboQuant paper
- Include one honest metric block:
  - the random exact-vs-approximate comparison showed a Pearson correlation around `0.78`, which is enough to prove the codepath is not nonsense but not enough to overstate quality
