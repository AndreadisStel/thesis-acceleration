"""Microbenchmark of the model's two attentions, forward and forward + backward.

Exact shapes of one training step at batch 64, FP32, attention dropout 0.25:
  spatial   5,504 sequences of 23 tokens, no bias
  temporal  1,472 sequences of 86 tokens, learnable [4, 86, 86] bias

Implementations: sdpa (PyTorch's choice), sdpa:<BACKEND> (forced), math,
math+compile, triton (triton_short_attn.py), cuda (cuda_short_attn.py,
spatial only). Max error is against the math path in float64, dropout off.

  cd ~/projects/eeg-mi-thesis-code
  uv run python ~/projects/thesis-acceleration/tools/attn_bench.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.cuda import nvtx
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attention_patch import math_attention, sdpa_attention  # noqa: E402

H, HD = 4, 16
N_ROWS, T_PRIME = 23, 86   # 22 electrodes + CLS row, time steps after the conv front end


def make_inputs(kind: str, batch: int, device: str, seed: int = 0, layout: str = "contiguous"):
    g = torch.Generator(device=device).manual_seed(seed)
    if kind == "spatial":
        n, length, with_bias = batch * T_PRIME, N_ROWS, False
    else:
        n, length, with_bias = batch * N_ROWS, T_PRIME, True
    if layout == "model":
        # As in the model: q, k, v are strided views of one [n, L, 3, H, Hd] projection.
        qkv = torch.randn(n, length, 3, H, HD, device=device, generator=g).permute(2, 0, 3, 1, 4)
        q, k, v = (t.detach().requires_grad_() for t in qkv)
    else:
        q, k, v = (torch.randn(n, H, length, HD, device=device, generator=g).requires_grad_()
                   for _ in range(3))
    bias = (0.1 * torch.randn(H, length, length, device=device, generator=g)).requires_grad_() \
        if with_bias else None
    grad_out = torch.randn(n, H, length, HD, device=device, generator=g)
    return q, k, v, bias, grad_out


def build_impls():
    impls = {"sdpa": sdpa_attention}
    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"):
        backend = getattr(SDPBackend, name)

        def forced(q, k, v, bias=None, dropout_p=0.0, _b=backend):
            with sdpa_kernel(_b):
                return sdpa_attention(q, k, v, bias, dropout_p)

        impls[f"sdpa:{name.replace('_ATTENTION', '')}"] = forced
    impls["math"] = math_attention
    impls["math+compile"] = torch.compile(math_attention, dynamic=False)
    from triton_short_attn import triton_attention
    impls["triton"] = triton_attention
    from cuda_short_attn import cuda_attention
    impls["cuda"] = cuda_attention
    return impls


def time_ms(fn, warmup: int, iters: int) -> float:
    """Median GPU time of fn() in ms, measured with CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def check_against_math(impl, inputs) -> float:
    """Max abs difference of output and gradients vs math in float64, dropout off."""
    q, k, v, bias, grad_out = inputs
    leaves = [t for t in (q, k, v, bias) if t is not None]

    def run(f, cast):
        xs = [t.detach().to(cast).requires_grad_() for t in leaves]
        b = xs[3] if bias is not None else None
        out = f(xs[0], xs[1], xs[2], b, dropout_p=0.0)
        grads = torch.autograd.grad(out, xs, grad_out.to(cast))
        return [out, *grads]

    ref = run(math_attention, torch.float64)
    got = run(impl, torch.float32)
    return max((a.double() - r).abs().max().item() for a, r in zip(got, ref))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batch", type=int, default=64, help="training batch size (default 64)")
    ap.add_argument("--dropout", type=float, default=0.25, help="attention dropout (default 0.25)")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--only", default="", help="comma list of implementations to run")
    ap.add_argument("--layout", choices=["contiguous", "model"], default="contiguous",
                    help="q, k, v as separate tensors, or as strided views like in the model")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "needs a CUDA GPU"
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU: {name}  sm_{cap[0]}{cap[1]}  torch {torch.__version__}  "
          f"batch={args.batch}  dropout={args.dropout}  layout={args.layout}  FP32\n")

    impls = build_impls()
    if args.only:
        impls = {k: v for k, v in impls.items() if k in args.only.split(",")}

    for kind in ("spatial", "temporal"):
        inputs = make_inputs(kind, args.batch, "cuda", layout=args.layout)
        q, k, v, bias, grad_out = inputs
        n, _, length, _ = q.shape
        attn_mb = n * H * length * length * 4 / 2**20
        print(f"== {kind}: {n} sequences x {length} tokens, bias={'yes' if bias is not None else 'no'}"
              f"  (one L x L attention matrix in FP32 = {attn_mb:.0f} MiB)")
        print(f"{'implementation':<16}{'fwd ms':>9}{'fwd+bwd ms':>12}{'peak MiB':>10}{'max err':>10}")
        leaves = [t for t in (q, k, v, bias) if t is not None]

        for impl_name, impl in impls.items():
            def fwd():
                with torch.no_grad():
                    return impl(q, k, v, bias, dropout_p=args.dropout)

            def fwd_bwd():
                out = impl(q, k, v, bias, dropout_p=args.dropout)
                torch.autograd.grad(out, leaves, grad_out)

            try:
                err = check_against_math(impl, inputs)
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                with nvtx.range(f"{kind} {impl_name} fwd"):
                    t_f = time_ms(fwd, args.warmup, args.iters)
                with nvtx.range(f"{kind} {impl_name} fwd+bwd"):
                    t_fb = time_ms(fwd_bwd, args.warmup, args.iters)
                peak = (torch.cuda.max_memory_allocated() - base) / 2**20
                print(f"{impl_name:<16}{t_f:>9.2f}{t_fb:>12.2f}{peak:>10.0f}{err:>10.1e}")
            except RuntimeError as e:
                reason = str(e).strip().splitlines()[0][:60]
                print(f"{impl_name:<16}{'not supported':>21}   ({reason})")
        print()


if __name__ == "__main__":
    main()
