"""Microbenchmark of one compiled attention layer: qkv projection, attention, output projection.

Compares the separate-tensor kernels (q, k, v views in, [N, H, L, D] out, so
Inductor adds permute copies around them) with the packed kernels (projection
output in, [N, L, H*D] out). Same shapes as one training step at batch 64,
FP32, attention dropout 0.25; forward + backward including the weight gradients.
Packed temporal backward variants: v1 accumulates dq in its own buffer, v2
reads dO and O from per-head contiguous copies, v3 does both.

  cd ~/projects/eeg-mi-thesis-code
  uv run python ~/projects/thesis-acceleration/tools/layer_bench.py
"""
from __future__ import annotations

import argparse
import os
from functools import partial
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attn_bench import H, HD, N_ROWS, T_PRIME, time_ms  # noqa: E402
from cuda_short_attn import cuda_attention, cuda_attention_packed  # noqa: E402
from triton_short_attn import triton_attention, triton_attention_packed  # noqa: E402

E = H * HD


class Layer(torch.nn.Module):
    def __init__(self, attention, packed: bool, dropout: float):
        super().__init__()
        self.qkv, self.proj = torch.nn.Linear(E, 3 * E), torch.nn.Linear(E, E)
        self.attention, self.packed, self.dropout = attention, packed, dropout

    def forward(self, x, bias):
        n, length, _ = x.shape
        if self.packed:
            out = self.attention(self.qkv(x), H, bias, dropout_p=self.dropout)
        else:
            q, k, v = self.qkv(x).reshape(n, length, 3, H, HD).permute(2, 0, 3, 1, 4)
            out = self.attention(q, k, v, bias, dropout_p=self.dropout)
            out = out.permute(0, 2, 1, 3).reshape(n, length, E)
        return self.proj(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--profile", action="store_true",
                    help="also print the top GPU kernels of five forward + backward passes")
    args = ap.parse_args()
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")

    print(f"GPU: {torch.cuda.get_device_name(0)}  torch {torch.__version__}  batch={args.batch}  "
          f"dropout={args.dropout}  compiled  FP32\n")
    cases = {
        "spatial": (args.batch * T_PRIME, N_ROWS, False,
                    {"cuda": (cuda_attention, False), "cuda packed": (cuda_attention_packed, True)}),
        "temporal": (args.batch * N_ROWS, T_PRIME, True,
                     {"triton": (triton_attention, False),
                      **{f"triton packed v{i}": (partial(triton_attention_packed, bwd_variant=i), True)
                         for i in range(4)}}),
    }
    for kind, (n, length, with_bias, impls) in cases.items():
        print(f"== {kind}: {n} sequences x {length} tokens, bias={'yes' if with_bias else 'no'}")
        print(f"{'implementation':<16}{'fwd ms':>9}{'fwd+bwd ms':>12}{'peak MiB':>10}{'max diff':>10}")
        torch.manual_seed(0)
        x = torch.randn(n, length, E, device="cuda", requires_grad=True)
        bias = (0.1 * torch.randn(H, length, length, device="cuda")).requires_grad_() if with_bias else None
        grad = torch.randn(n, length, E, device="cuda")
        ref = None
        for name, (attention, packed) in impls.items():
            torch._dynamo.reset()  # every Layer shares one code object, so start each one with a clean cache
            torch.manual_seed(1)
            layer = Layer(attention, packed, args.dropout).cuda()
            f = torch.compile(layer, fullgraph=True, dynamic=False)
            leaves = [x, *layer.parameters()] + ([bias] if with_bias else [])

            # Same weights for every implementation; without dropout the outputs must agree.
            layer.dropout = 0.0
            out = torch.compile(layer, fullgraph=True, dynamic=False)(x, bias)
            diff = 0.0 if ref is None else (out - ref).abs().max().item()
            ref = out.detach() if ref is None else ref
            layer.dropout = args.dropout

            def fwd():
                with torch.no_grad():
                    return f(x, bias)

            def fwd_bwd():
                torch.autograd.grad(f(x, bias), leaves, grad)

            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            t_f = time_ms(fwd, args.warmup, args.iters)
            t_fb = time_ms(fwd_bwd, args.warmup, args.iters)
            peak = (torch.cuda.max_memory_allocated() - base) / 2**20
            print(f"{name:<16}{t_f:>9.2f}{t_fb:>12.2f}{peak:>10.0f}{diff:>10.1e}")
            if args.profile:
                from torch.profiler import ProfilerActivity, profile
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    for _ in range(5):
                        fwd_bwd()
                    torch.cuda.synchronize()
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12, max_name_column_width=70))
        print()


if __name__ == "__main__":
    main()
