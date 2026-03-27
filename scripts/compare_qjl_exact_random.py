import sys
from pathlib import Path

import torch


LAB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = LAB_ROOT / "third_party" / "QJL"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from models.llama2_utils_qjl import QJLSketch, QJLKeyQuantizer  # noqa: E402


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this comparison")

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
    quantizer.build_sketch(key_states)

    approx_scores = quantizer.attention_score(query_states).float()
    exact_scores = torch.matmul(query_states.float(), key_states.float().transpose(-1, -2))

    diff = approx_scores - exact_scores
    flat_approx = approx_scores.flatten()
    flat_exact = exact_scores.flatten()
    corr = torch.corrcoef(torch.stack([flat_approx, flat_exact]))[0, 1].item()

    print("approx_shape:", tuple(approx_scores.shape))
    print("exact_shape:", tuple(exact_scores.shape))
    print("mae:", float(diff.abs().mean().item()))
    print("rmse:", float(torch.sqrt((diff ** 2).mean()).item()))
    print("max_abs_error:", float(diff.abs().max().item()))
    print("pearson_corr:", float(corr))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
