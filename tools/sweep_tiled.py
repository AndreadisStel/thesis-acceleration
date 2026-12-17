"""Launch-parameter sweep for the tiled attention kernels on the temporal shape.

Times the forward per num_warps, then the backward (fwd+bwd minus fwd) per
num_warps and sequences per program.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

import triton_short_attn as tsa  # noqa: E402
from attn_bench import make_inputs, time_ms  # noqa: E402

q, k, v, bias, g = make_inputs("temporal", 64, "cuda")


def fwd():
    tsa.triton_attention(q, k, v, bias, 0.25)


def fwd_bwd():
    out = tsa.triton_attention(q, k, v, bias, 0.25)
    torch.autograd.grad(out, [q, k, v, bias], g)


print("forward")
for w in (1, 2, 4, 8):
    tsa.TILED_FWD_WARPS = w
    print(f"  warps={w}: {time_ms(fwd, 5, 30):6.2f} ms")

tsa.TILED_FWD_WARPS = 2
base = time_ms(fwd, 5, 30)
print(f"backward (fwd+bwd minus fwd = {base:.2f} ms)")
for w in (1, 2, 4, 8):
    tsa.TILED_BWD_WARPS = w
    for spp in (1, 4, 16, 64):
        tsa.TILED_BWD_SEQ_PER_PROG = spp
        print(f"  warps={w} seq_per_prog={spp:3d}: {time_ms(fwd_bwd, 5, 20) - base:6.2f} ms")
