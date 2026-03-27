import sys
from pathlib import Path
import time

import torch


LAB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = LAB_ROOT / "third_party" / "QJL"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.llama2_utils_qjl import QJLSketch, QJLKeyQuantizer  # noqa: E402


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this smoke test")

    torch.manual_seed(42)
    device = torch.device("cuda")
    dtype = torch.float16

    batch_size = 1
    heads = 4
    seq_len = 64
    dim = 128
    qjl_dim = 128
    outliers_count = 8
    group_size = 16
    buffer_size = 16

    print("torch_version:", torch.__version__)
    print("torch_cuda_version:", torch.version.cuda)
    print("device_name:", torch.cuda.get_device_name(0))
    print("config:", {
        "batch_size": batch_size,
        "heads": heads,
        "seq_len": seq_len,
        "dim": dim,
        "qjl_dim": qjl_dim,
        "outliers_count": outliers_count,
        "group_size": group_size,
        "buffer_size": buffer_size,
        "dtype": str(dtype),
    })

    key_states = torch.randn(
        batch_size, heads, seq_len, dim, device=device, dtype=dtype
    )
    query_states = torch.randn(
        batch_size, heads, 1, dim, device=device, dtype=dtype
    )

    sketch = QJLSketch(dim=(dim, qjl_dim), dim_outlier=outliers_count, device=device)
    quantizer = QJLKeyQuantizer(
        qjl_sketch=sketch,
        outliers_count=outliers_count,
        buffer_size=buffer_size,
        group_size=group_size,
        qjl_dim=qjl_dim,
    )

    torch.cuda.synchronize()
    started = time.perf_counter()
    quantizer.build_sketch(key_states)
    torch.cuda.synchronize()
    build_seconds = time.perf_counter() - started

    torch.cuda.synchronize()
    started = time.perf_counter()
    scores = quantizer.attention_score(query_states)
    torch.cuda.synchronize()
    score_seconds = time.perf_counter() - started

    print("build_seconds:", round(build_seconds, 6))
    print("score_seconds:", round(score_seconds, 6))
    print("scores_shape:", tuple(scores.shape))
    print("scores_dtype:", str(scores.dtype))
    print("scores_mean:", float(scores.float().mean().item()))
    print("scores_std:", float(scores.float().std().item()))
    print("key_states_quant_shape:", tuple(quantizer.key_states_quant.shape))
    print("key_outliers_quant_shape:", tuple(quantizer.key_outliers_quant.shape))
    print("key_states_norm_shape:", tuple(quantizer.key_states_norm.shape))
    print("outlier_indices_shape:", tuple(quantizer.outlier_indices.shape))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
