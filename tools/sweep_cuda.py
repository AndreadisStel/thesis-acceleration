"""Warps-per-block sweep for the CUDA spatial kernel, forward and backward.

More warps per block pack shared memory differently, so the number of warps that
fit on an SM changes. Usage: sweep_cuda.py [batch size, default 64]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

import cuda_short_attn as csa  # noqa: E402
from attn_bench import make_inputs, time_ms  # noqa: E402

batch = int(sys.argv[1]) if len(sys.argv) > 1 else 64
q, k, v, _, g = make_inputs("spatial", batch, "cuda", layout="model")


def fwd():
    with torch.no_grad():
        csa.cuda_attention(q, k, v, None, 0.25)


def fwd_bwd():
    torch.autograd.grad(csa.cuda_attention(q, k, v, None, 0.25), [q, k, v], g)


print(f"batch {batch}: warps per block, fwd ms, fwd+bwd ms, backward shared memory per block")
for w in (1, 2, 3, 4, 6):   # 6 is the most that fits the default 48 KB per block
    csa.FWD_WARPS = csa.BWD_WARPS = w
    print(f"  {w}  {time_ms(fwd, 5, 30):6.2f}  {time_ms(fwd_bwd, 5, 30):6.2f}  {w * csa._bwd_smem(q.shape[2]):6d} B")
