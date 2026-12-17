"""Triton attention kernel for short sequences (L <= 128, head dim 16, FP32), forward + backward.

One program handles one head for a chunk of sequences. Each sequence's whole
L x L matrix (padded to the next power of two) is kept in registers: no tiling
loop, no online softmax, and the matrix is never written to memory. The
backward recomputes it from q, k and the saved per-row log-sum-exp.

Dropout uses Triton's counter-based RNG, so the backward regenerates the
forward's mask from (seed, position) instead of storing it. The bias gradient
is summed per program in registers and added with one atomic per program.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(
    Q, K, V, B, O, LSE,
    sqn, sqh, sql,          # strides of q (last dim stride assumed 1); k, v use the same
    skn, skh, skl,
    svn, svh, svl,
    son, soh, sol,
    N, L, scale, p_drop, seed,
    HAS_BIAS: tl.constexpr, BLOCK_L: tl.constexpr, D: tl.constexpr,
    SEQ_PER_PROG: tl.constexpr, NH: tl.constexpr,
):
    pid_n = tl.program_id(0)
    h = tl.program_id(1)
    rows = tl.arange(0, BLOCK_L)
    cols = tl.arange(0, BLOCK_L)
    dd = tl.arange(0, D)
    row_ok = rows < L
    col_ok = cols < L
    lmask = row_ok[:, None] & col_ok[None, :]

    if HAS_BIAS:
        bias = tl.load(B + h * L * L + rows[:, None] * L + cols[None, :], mask=lmask, other=0.0)

    for i in range(SEQ_PER_PROG):
        n = pid_n * SEQ_PER_PROG + i
        if n < N:
            q = tl.load(Q + n * sqn + h * sqh + rows[:, None] * sql + dd[None, :], mask=row_ok[:, None], other=0.0)
            k = tl.load(K + n * skn + h * skh + rows[:, None] * skl + dd[None, :], mask=row_ok[:, None], other=0.0)
            v = tl.load(V + n * svn + h * svh + rows[:, None] * svl + dd[None, :], mask=row_ok[:, None], other=0.0)

            s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
            if HAS_BIAS:
                s += bias
            s = tl.where(col_ok[None, :], s, float("-inf"))
            m = tl.max(s, axis=1)
            e = tl.exp(s - m[:, None])
            z = tl.sum(e, axis=1)
            p = e / z[:, None]
            lse = m + tl.log(z)

            if p_drop > 0.0:
                offs = (n * NH + h) * BLOCK_L * BLOCK_L + rows[:, None] * BLOCK_L + cols[None, :]
                keep = tl.rand(seed, offs) >= p_drop
                p = tl.where(keep, p / (1.0 - p_drop), 0.0)

            if BLOCK_L <= 64:
                o = tl.dot(p, v, input_precision="ieee")
                tl.store(O + n * son + h * soh + rows[:, None] * sol + dd[None, :], o, mask=row_ok[:, None])
            else:
                # A [128, 128] FP32 tl.dot operand exceeds sm_75's 64 KB of shared
                # memory: compute P @ V one head-dim column at a time.
                for d in range(D):
                    vd = tl.load(V + n * svn + h * svh + cols * svl + d, mask=col_ok, other=0.0)
                    od = tl.sum(p * vd[None, :], axis=1)
                    tl.store(O + n * son + h * soh + rows * sol + d, od, mask=row_ok)
            tl.store(LSE + (n * NH + h) * BLOCK_L + rows, lse, mask=row_ok)


@triton.jit
def _bwd_kernel(
    Q, K, V, B, DO, O, LSE, DQ, DK, DV, DB,
    sqn, sqh, sql,
    skn, skh, skl,
    svn, svh, svl,
    son, soh, sol,          # strides of o and do (same layout)
    sgn, sgh, sgl,          # strides of dq, dk, dv (contiguous, same layout)
    N, L, scale, p_drop, seed,
    HAS_BIAS: tl.constexpr, BLOCK_L: tl.constexpr, D: tl.constexpr,
    SEQ_PER_PROG: tl.constexpr, NH: tl.constexpr,
):
    pid_n = tl.program_id(0)
    h = tl.program_id(1)
    rows = tl.arange(0, BLOCK_L)
    cols = tl.arange(0, BLOCK_L)
    dd = tl.arange(0, D)
    row_ok = rows < L
    col_ok = cols < L
    lmask = row_ok[:, None] & col_ok[None, :]

    if HAS_BIAS:
        bias = tl.load(B + h * L * L + rows[:, None] * L + cols[None, :], mask=lmask, other=0.0)
    dbias = tl.zeros((BLOCK_L, BLOCK_L), dtype=tl.float32)

    for i in range(SEQ_PER_PROG):
        n = pid_n * SEQ_PER_PROG + i
        if n < N:
            q = tl.load(Q + n * sqn + h * sqh + rows[:, None] * sql + dd[None, :], mask=row_ok[:, None], other=0.0)
            k = tl.load(K + n * skn + h * skh + rows[:, None] * skl + dd[None, :], mask=row_ok[:, None], other=0.0)
            v = tl.load(V + n * svn + h * svh + rows[:, None] * svl + dd[None, :], mask=row_ok[:, None], other=0.0)
            do = tl.load(DO + n * son + h * soh + rows[:, None] * sol + dd[None, :], mask=row_ok[:, None], other=0.0)
            o = tl.load(O + n * son + h * soh + rows[:, None] * sol + dd[None, :], mask=row_ok[:, None], other=0.0)
            lse = tl.load(LSE + (n * NH + h) * BLOCK_L + rows, mask=row_ok, other=0.0)

            # Recompute the probabilities from the saved log-sum-exp.
            s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
            if HAS_BIAS:
                s += bias
            p = tl.exp(s - lse[:, None])
            p = tl.where(lmask, p, 0.0)

            dpd = tl.dot(do, tl.trans(v), input_precision="ieee")      # dL/d(dropped P)
            if p_drop > 0.0:
                offs = (n * NH + h) * BLOCK_L * BLOCK_L + rows[:, None] * BLOCK_L + cols[None, :]
                keep = tl.rand(seed, offs) >= p_drop
                pd = tl.where(keep, p / (1.0 - p_drop), 0.0)
                dp = tl.where(keep, dpd / (1.0 - p_drop), 0.0)
            else:
                pd = p
                dp = dpd

            # softmax backward: dS = P * (dP - rowsum(dP * P)); rowsum(dP*P) = rowsum(dO * O)
            delta = tl.sum(do * o, axis=1)
            ds = p * (dp - delta[:, None])
            dbias += ds
            if BLOCK_L <= 64:
                dv = tl.dot(tl.trans(pd), do, input_precision="ieee")
                dq = tl.dot(ds, k, input_precision="ieee") * scale
                dk = tl.dot(tl.trans(ds), q, input_precision="ieee") * scale
                base = n * sgn + h * sgh + rows[:, None] * sgl + dd[None, :]
                tl.store(DQ + base, dq, mask=row_ok[:, None])
                tl.store(DK + base, dk, mask=row_ok[:, None])
                tl.store(DV + base, dv, mask=row_ok[:, None])
            else:
                # Same shared-memory limit as in the forward.
                for d in range(D):
                    do_d = tl.load(DO + n * son + h * soh + rows * sol + d, mask=row_ok, other=0.0)
                    q_d = tl.load(Q + n * sqn + h * sqh + rows * sql + d, mask=row_ok, other=0.0)
                    k_d = tl.load(K + n * skn + h * skh + cols * skl + d, mask=col_ok, other=0.0)
                    dv_d = tl.sum(pd * do_d[:, None], axis=0)
                    dq_d = tl.sum(ds * k_d[None, :], axis=1) * scale
                    dk_d = tl.sum(ds * q_d[:, None], axis=0) * scale
                    tl.store(DQ + n * sgn + h * sgh + rows * sgl + d, dq_d, mask=row_ok)
                    tl.store(DK + n * sgn + h * sgh + cols * sgl + d, dk_d, mask=col_ok)
                    tl.store(DV + n * sgn + h * sgh + cols * sgl + d, dv_d, mask=col_ok)

    if HAS_BIAS:
        tl.atomic_add(DB + h * L * L + rows[:, None] * L + cols[None, :], dbias, mask=lmask)


def _check(q, k, v):
    assert q.dtype == torch.float32, "FP32 only"
    assert q.shape == k.shape == v.shape and q.dim() == 4
    assert q.shape[-1] == 16, "head dim 16 only"
    assert q.shape[-2] <= 128, "short sequences only (L <= 128)"
    for t in (q, k, v):
        assert t.stride(-1) == 1, "last dim must be contiguous"


class _ShortAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias, dropout_p, seq_per_prog):
        _check(q, k, v)
        N, H, L, D = q.shape
        BLOCK_L = max(16, triton.next_power_of_2(L))
        scale = 1.0 / math.sqrt(D)
        seed = int(torch.randint(0, 2**31 - 1, (1,)).item()) if dropout_p > 0 else 0
        o = torch.empty((N, H, L, D), device=q.device, dtype=q.dtype)
        lse = torch.empty((N, H, BLOCK_L), device=q.device, dtype=torch.float32)
        has_bias = bias is not None
        b = bias.contiguous() if has_bias else q  # dummy pointer when no bias
        if has_bias:
            assert bias.shape == (H, L, L), "bias must be [H, L, L]"
        grid = (triton.cdiv(N, seq_per_prog), H)
        _fwd_kernel[grid](
            q, k, v, b, o, lse,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            N, L, scale, float(dropout_p), seed,
            HAS_BIAS=has_bias, BLOCK_L=BLOCK_L, D=D, SEQ_PER_PROG=seq_per_prog, NH=H,
            num_warps=4 if BLOCK_L <= 32 else 8, num_stages=1,
        )
        ctx.save_for_backward(q, k, v, b, o, lse)
        ctx.meta = (has_bias, float(dropout_p), seed, BLOCK_L, scale, seq_per_prog)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, b, o, lse = ctx.saved_tensors
        has_bias, p_drop, seed, BLOCK_L, scale, seq_per_prog = ctx.meta
        N, H, L, D = q.shape
        do = do.contiguous()
        dq = torch.empty((N, H, L, D), device=q.device, dtype=q.dtype)
        dk = torch.empty_like(dq)
        dv = torch.empty_like(dq)
        db = torch.zeros((H, L, L), device=q.device, dtype=torch.float32) if has_bias else dq
        grid = (triton.cdiv(N, seq_per_prog), H)
        _bwd_kernel[grid](
            q, k, v, b, do, o, lse, dq, dk, dv, db,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            dq.stride(0), dq.stride(1), dq.stride(2),
            N, L, scale, p_drop, seed,
            HAS_BIAS=has_bias, BLOCK_L=BLOCK_L, D=D, SEQ_PER_PROG=seq_per_prog, NH=H,
            num_warps=4 if BLOCK_L <= 32 else 8, num_stages=1,
        )
        return dq, dk, dv, (db if has_bias else None), None, None


# Opaque to torch.compile: each call is a graph break (see results/07_triton_kernel.md).
@torch.compiler.disable
def triton_attention(q, k, v, bias=None, dropout_p: float = 0.0, seq_per_prog: int = 16):
    """Same interface as attention_patch.math_attention."""
    return _ShortAttention.apply(q, k, v, bias, dropout_p, seq_per_prog)


if __name__ == "__main__":
    # Correctness test against math_attention; without a GPU:
    #   TRITON_INTERPRET=1 python tools/triton_short_attn.py
    import os
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from attention_patch import math_attention

    device = "cuda" if torch.cuda.is_available() and not os.environ.get("TRITON_INTERPRET") else "cpu"
    torch.manual_seed(0)
    worst = 0.0
    for L, with_bias in ((23, False), (86, True)):
        N, H, D = 5, 4, 16
        q, k, v = (torch.randn(N, H, L, D, device=device, requires_grad=True) for _ in range(3))
        bias = (0.1 * torch.randn(H, L, L, device=device)).requires_grad_() if with_bias else None
        leaves = [t for t in (q, k, v, bias) if t is not None]
        g = torch.randn(N, H, L, D, device=device)

        out = triton_attention(q, k, v, bias, 0.0, seq_per_prog=2)
        grads = torch.autograd.grad(out, leaves, g)
        ref = math_attention(q, k, v, bias, 0.0)
        ref_grads = torch.autograd.grad(ref, leaves, g)
        errs = [(out - ref).abs().max().item()] + [(a - b).abs().max().item() for a, b in zip(grads, ref_grads)]
        print(f"L={L} bias={with_bias}  max abs err out/dq/dk/dv{'/dbias' if with_bias else ''}:",
              " ".join(f"{e:.1e}" for e in errs))
        worst = max(worst, *errs)

        # Dropout: the backward must reuse the forward's mask; compare with finite differences.
        torch.manual_seed(1)
        x = q.detach().clone().requires_grad_()
        out = triton_attention(x, k, v, bias, 0.25, seq_per_prog=2)
        (dx,) = torch.autograd.grad((out * g).sum(), [x])
        eps, idx = 1e-2, (1, 2, 3, 4)
        xp, xm = x.detach().clone(), x.detach().clone()
        xp[idx] += eps
        xm[idx] -= eps
        torch.manual_seed(1)
        fp = (triton_attention(xp, k, v, bias, 0.25, seq_per_prog=2) * g).sum()
        torch.manual_seed(1)
        fm = (triton_attention(xm, k, v, bias, 0.25, seq_per_prog=2) * g).sum()
        fd = ((fp - fm) / (2 * eps)).item()
        print(f"  dropout grad check: autograd {dx[idx].item():.4f}  finite diff {fd:.4f}")
    print("PASS" if worst < 1e-4 else "FAIL", f"(worst {worst:.1e})")
