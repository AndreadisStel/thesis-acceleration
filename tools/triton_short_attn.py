"""Triton attention kernels for short sequences (head dim 16, FP32), forward + backward.

L <= 64: one program handles one head for a chunk of sequences, and each
sequence's whole L x L matrix (padded to a power of two) stays in registers.

L > 64: the matrix is split into 32 x 32 tiles (86 pads to 96, not 128), so
tl.dot operands fit in sm_75's 64 KB of shared memory. The forward uses an
online softmax across the key tiles. In the backward each program owns one
key tile and loops over the query tiles, so dk and dv need no atomics; dq gets
one atomic add per key tile.

In both, the matrix is never written to memory: the backward recomputes it
from q, k and the saved per-row log-sum-exp.

Dropout uses Triton's counter-based RNG, so the backward regenerates the
forward's mask from (seed, position) instead of storing it. The bias gradient
is summed per program in registers and added with one atomic per program.

All tensors are addressed through strides, so the packed ops read the qkv
projection's output and write the output and the qkv gradient in the layouts
the surrounding linear layers use, with no permute copies.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton


@triton.jit
def _fwd_kernel(
    Q, K, V, B, O, LSE,
    sqn, sqh, sql,          # strides of q (last dim stride assumed 1); k, v use the same
    skn, skh, skl,
    svn, svh, svl,
    son, soh, sol,
    N, L, SEED,
    # Constexpr: compiled graphs would otherwise pass float scalars as FP64.
    scale: tl.constexpr, p_drop: tl.constexpr,
    HAS_BIAS: tl.constexpr, BLOCK_L: tl.constexpr, D: tl.constexpr,
    SEQ_PER_PROG: tl.constexpr, NH: tl.constexpr,
):
    pid_n = tl.program_id(0)
    h = tl.program_id(1)
    seed = tl.load(SEED)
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

            o = tl.dot(p, v, input_precision="ieee")
            tl.store(O + n * son + h * soh + rows[:, None] * sol + dd[None, :], o, mask=row_ok[:, None])
            tl.store(LSE + (n * NH + h) * BLOCK_L + rows, lse, mask=row_ok)


@triton.jit
def _bwd_kernel(
    Q, K, V, B, DO, O, LSE, DQ, DK, DV, DB,
    sqn, sqh, sql,
    skn, skh, skl,
    svn, svh, svl,
    son, soh, sol,          # strides of o and do (same layout)
    sgn, sgh, sgl,          # strides of dq, dk, dv (contiguous, same layout)
    N, L, SEED,
    # Constexpr: compiled graphs would otherwise pass float scalars as FP64.
    scale: tl.constexpr, p_drop: tl.constexpr,
    HAS_BIAS: tl.constexpr, BLOCK_L: tl.constexpr, D: tl.constexpr,
    SEQ_PER_PROG: tl.constexpr, NH: tl.constexpr,
):
    pid_n = tl.program_id(0)
    h = tl.program_id(1)
    seed = tl.load(SEED)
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
            dv = tl.dot(tl.trans(pd), do, input_precision="ieee")
            dq = tl.dot(ds, k, input_precision="ieee") * scale
            dk = tl.dot(tl.trans(ds), q, input_precision="ieee") * scale
            base = n * sgn + h * sgh + rows[:, None] * sgl + dd[None, :]
            tl.store(DQ + base, dq, mask=row_ok[:, None])
            tl.store(DK + base, dk, mask=row_ok[:, None])
            tl.store(DV + base, dv, mask=row_ok[:, None])

    if HAS_BIAS:
        tl.atomic_add(DB + h * L * L + rows[:, None] * L + cols[None, :], dbias, mask=lmask, sem="relaxed")


@triton.jit
def _fwd_tiled_kernel(
    Q, K, V, B, O, LSE,
    sqn, sqh, sql,
    skn, skh, skl,
    svn, svh, svl,
    son, soh, sol,
    L, LP, SEED,
    scale: tl.constexpr, p_drop: tl.constexpr,
    HAS_BIAS: tl.constexpr, BM: tl.constexpr, NB: tl.constexpr, D: tl.constexpr, NH: tl.constexpr,
):
    i = tl.program_id(0)
    n = tl.program_id(1)
    h = tl.program_id(2)
    seed = tl.load(SEED)
    rows = i * BM + tl.arange(0, BM)
    dd = tl.arange(0, D)
    row_ok = rows < L
    q = tl.load(Q + n * sqn + h * sqh + rows[:, None] * sql + dd[None, :], mask=row_ok[:, None], other=0.0)

    m = tl.full((BM,), float("-inf"), dtype=tl.float32)
    z = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)
    for jb in range(NB):
        cols = jb * BM + tl.arange(0, BM)
        col_ok = cols < L
        k = tl.load(K + n * skn + h * skh + cols[:, None] * skl + dd[None, :], mask=col_ok[:, None], other=0.0)
        v = tl.load(V + n * svn + h * svh + cols[:, None] * svl + dd[None, :], mask=col_ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        if HAS_BIAS:
            s += tl.load(B + h * L * L + rows[:, None] * L + cols[None, :],
                         mask=row_ok[:, None] & col_ok[None, :], other=0.0)
        s = tl.where(col_ok[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        alpha = tl.exp(m - m_new)
        e = tl.exp(s - m_new[:, None])
        z = z * alpha + tl.sum(e, axis=1)   # normaliser uses the probabilities before dropout
        if p_drop > 0.0:
            offs = (n * NH + h) * L * L + rows[:, None] * L + cols[None, :]
            keep = tl.rand(seed, offs) >= p_drop
            e = tl.where(keep, e / (1.0 - p_drop), 0.0)
        acc = acc * alpha[:, None] + tl.dot(e, v, input_precision="ieee")
        m = m_new

    o = acc / z[:, None]
    tl.store(O + n * son + h * soh + rows[:, None] * sol + dd[None, :], o, mask=row_ok[:, None])
    tl.store(LSE + (n * NH + h) * LP + rows, m + tl.log(z), mask=row_ok)


@triton.jit
def _bwd_tiled_kernel(
    Q, K, V, B, DO, O, LSE, DQ, DK, DV, DB,
    sqn, sqh, sql,
    skn, skh, skl,
    svn, svh, svl,
    son, soh, sol,
    sgn, sgh, sgl,          # dk, dv
    sdn, sdh, sdl,          # dq
    N, L, LP, SEED,
    scale: tl.constexpr, p_drop: tl.constexpr,
    HAS_BIAS: tl.constexpr, BM: tl.constexpr, NB: tl.constexpr, D: tl.constexpr,
    SEQ_PER_PROG: tl.constexpr, NH: tl.constexpr,
):
    # One program per key tile j and chunk of sequences. dk and dv for tile j are
    # complete after the loop over query tiles; dq gets one atomic add per key tile.
    # The sums are only read after the kernel, so relaxed atomics are enough; the default
    # (acq_rel) adds a memory barrier and an L1 invalidation around every atomic.
    j = tl.program_id(0)
    pid_n = tl.program_id(1)
    h = tl.program_id(2)
    seed = tl.load(SEED)
    cols = j * BM + tl.arange(0, BM)
    dd = tl.arange(0, D)
    col_ok = cols < L
    # One bias-gradient accumulator per query tile (NB <= 3, so L <= 96).
    db0 = tl.zeros((BM, BM), dtype=tl.float32)
    db1 = tl.zeros((BM, BM), dtype=tl.float32)
    db2 = tl.zeros((BM, BM), dtype=tl.float32)

    for s_i in range(SEQ_PER_PROG):
        n = pid_n * SEQ_PER_PROG + s_i
        if n < N:
            k = tl.load(K + n * skn + h * skh + cols[:, None] * skl + dd[None, :], mask=col_ok[:, None], other=0.0)
            v = tl.load(V + n * svn + h * svh + cols[:, None] * svl + dd[None, :], mask=col_ok[:, None], other=0.0)
            dk = tl.zeros((BM, D), dtype=tl.float32)
            dv = tl.zeros((BM, D), dtype=tl.float32)
            for i in tl.static_range(NB):
                rows = i * BM + tl.arange(0, BM)
                row_ok = rows < L
                lmask = row_ok[:, None] & col_ok[None, :]
                q = tl.load(Q + n * sqn + h * sqh + rows[:, None] * sql + dd[None, :], mask=row_ok[:, None], other=0.0)
                do = tl.load(DO + n * son + h * soh + rows[:, None] * sol + dd[None, :], mask=row_ok[:, None], other=0.0)
                o = tl.load(O + n * son + h * soh + rows[:, None] * sol + dd[None, :], mask=row_ok[:, None], other=0.0)
                lse = tl.load(LSE + (n * NH + h) * LP + rows, mask=row_ok, other=0.0)

                s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
                if HAS_BIAS:
                    s += tl.load(B + h * L * L + rows[:, None] * L + cols[None, :], mask=lmask, other=0.0)
                p = tl.where(lmask, tl.exp(s - lse[:, None]), 0.0)

                dpd = tl.dot(do, tl.trans(v), input_precision="ieee")
                if p_drop > 0.0:
                    offs = (n * NH + h) * L * L + rows[:, None] * L + cols[None, :]
                    keep = tl.rand(seed, offs) >= p_drop
                    pd = tl.where(keep, p / (1.0 - p_drop), 0.0)
                    dp = tl.where(keep, dpd / (1.0 - p_drop), 0.0)
                else:
                    pd = p
                    dp = dpd

                delta = tl.sum(do * o, axis=1)
                ds = p * (dp - delta[:, None])
                if i == 0:
                    db0 += ds
                elif i == 1:
                    db1 += ds
                else:
                    db2 += ds
                dv += tl.dot(tl.trans(pd), do, input_precision="ieee")
                dk += tl.dot(tl.trans(ds), q, input_precision="ieee")
                tl.atomic_add(DQ + n * sdn + h * sdh + rows[:, None] * sdl + dd[None, :],
                              tl.dot(ds, k, input_precision="ieee") * scale, mask=row_ok[:, None],
                              sem="relaxed")

            g = n * sgn + h * sgh + cols[:, None] * sgl + dd[None, :]
            tl.store(DK + g, dk * scale, mask=col_ok[:, None])
            tl.store(DV + g, dv, mask=col_ok[:, None])

    if HAS_BIAS:
        for i in tl.static_range(NB):
            rows = i * BM + tl.arange(0, BM)
            lmask = (rows < L)[:, None] & col_ok[None, :]
            db = db0 if i == 0 else (db1 if i == 1 else db2)
            tl.atomic_add(DB + h * L * L + rows[:, None] * L + cols[None, :], db, mask=lmask, sem="relaxed")

def _check(q, k, v):
    assert q.dtype == torch.float32, "FP32 only"
    assert q.shape == k.shape == v.shape and q.dim() == 4
    assert q.shape[-1] == 16, "head dim 16 only"
    for t in (q, k, v):
        assert t.stride(-1) == 1, "last dim must be contiguous"


# The CPU interpreter's kernels cannot be wrapped; launch them directly there.
_wrap = (lambda kernel: kernel) if os.environ.get("TRITON_INTERPRET") else wrap_triton


TILE = 32          # tile size of the tiled path
WHOLE_MAX_L = 64   # longest sequence kept whole in registers
TILED_FWD_WARPS = 2
TILED_BWD_WARPS = 4
TILED_BWD_SEQ_PER_PROG = 1   # measured best; more sequences per program spill registers


def _launch_meta(q):
    block_l = max(16, triton.next_power_of_2(q.shape[-2]))
    return block_l, (4 if block_l <= 32 else 8)


def _strides(*ts):
    return [s for t in ts for s in (t.stride(0), t.stride(1), t.stride(2))]


def _launch_fwd(q, k, v, bias, o, seed, dropout_p, seq_per_prog, wrap=_wrap):
    """q, k, v, o: [N, H, L, D] views with any row/head/sequence strides. Returns lse."""
    N, H, L, D = q.shape
    if bias is not None:
        assert bias.shape == (H, L, L), "bias must be [H, L, L]"
    b = bias.contiguous() if bias is not None else q  # dummy pointer without bias
    if L > WHOLE_MAX_L:
        lp = triton.cdiv(L, TILE) * TILE
        lse = torch.empty((N, H, lp), device=q.device, dtype=torch.float32)
        wrap(_fwd_tiled_kernel)[(lp // TILE, N, H)](
            q, k, v, b, o, lse, *_strides(q, k, v, o),
            L, lp, seed,
            scale=1.0 / math.sqrt(D), p_drop=dropout_p,
            HAS_BIAS=bias is not None, BM=TILE, NB=lp // TILE, D=D, NH=H,
            num_warps=TILED_FWD_WARPS, num_stages=1,
        )
        return lse
    block_l, warps = _launch_meta(q)
    lse = torch.empty((N, H, block_l), device=q.device, dtype=torch.float32)
    grid = (triton.cdiv(N, seq_per_prog), H)
    wrap(_fwd_kernel)[grid](
        q, k, v, b, o, lse,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        N, L, seed,
        scale=1.0 / math.sqrt(D), p_drop=dropout_p,
        HAS_BIAS=bias is not None, BLOCK_L=block_l, D=D, SEQ_PER_PROG=seq_per_prog, NH=H,
        num_warps=warps, num_stages=1,
    )
    return lse


def _launch_bwd(do, q, k, v, bias, o, lse, dq, dk, dv, seed, dropout_p, seq_per_prog, wrap=_wrap):
    """do must share o's layout and dk dv's (and dq too on the whole-matrix path);
    dq must be zero on the tiled path. Returns db."""
    assert do.stride() == o.stride() and dk.stride() == dv.stride()
    N, H, L, D = q.shape
    has_bias = bias is not None
    db = torch.zeros((H, L, L) if has_bias else (0,), device=q.device, dtype=torch.float32)
    b = bias.contiguous() if has_bias else q
    if L > WHOLE_MAX_L:
        nb = triton.cdiv(L, TILE)
        assert nb <= 3, "tiled backward supports L <= 96"
        wrap(_bwd_tiled_kernel)[(nb, triton.cdiv(N, TILED_BWD_SEQ_PER_PROG), H)](
            q, k, v, b, do, o, lse, dq, dk, dv, db, *_strides(q, k, v, o, dk, dq),
            N, L, lse.shape[-1], seed,
            scale=1.0 / math.sqrt(D), p_drop=dropout_p,
            HAS_BIAS=has_bias, BM=TILE, NB=nb, D=D, SEQ_PER_PROG=TILED_BWD_SEQ_PER_PROG, NH=H,
            num_warps=TILED_BWD_WARPS, num_stages=1,
        )
        return db
    assert dq.stride() == dk.stride()
    block_l, warps = _launch_meta(q)
    grid = (triton.cdiv(N, seq_per_prog), H)
    wrap(_bwd_kernel)[grid](
        q, k, v, b, do, o, lse, dq, dk, dv, db,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2),
        N, L, seed,
        scale=1.0 / math.sqrt(D), p_drop=dropout_p,
        HAS_BIAS=has_bias, BLOCK_L=block_l, D=D, SEQ_PER_PROG=seq_per_prog, NH=H,
        num_warps=warps, num_stages=1,
    )
    return db


# Custom ops, so torch.compile traces through them instead of breaking the
# graph. The dropout seed is a device tensor: no host sync.
@triton_op("thesis::short_attn_fwd", mutates_args={})
def short_attn_fwd(q: Tensor, k: Tensor, v: Tensor, bias: Optional[Tensor], seed: Tensor,
                   dropout_p: float, seq_per_prog: int) -> tuple[Tensor, Tensor]:
    _check(q, k, v)
    o = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    lse = _launch_fwd(q, k, v, bias, o, seed, dropout_p, seq_per_prog)
    return o, lse


@triton_op("thesis::short_attn_bwd", mutates_args={})
def short_attn_bwd(do: Tensor, q: Tensor, k: Tensor, v: Tensor, bias: Optional[Tensor],
                   o: Tensor, lse: Tensor, seed: Tensor, dropout_p: float,
                   seq_per_prog: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    do = do.contiguous()  # the kernels read do with o's strides
    tiled = q.shape[-2] > WHOLE_MAX_L  # the tiled path accumulates dq with atomics
    dq = (torch.zeros if tiled else torch.empty)(q.shape, device=q.device, dtype=q.dtype)
    dk = torch.empty_like(dq)
    dv = torch.empty_like(dq)
    db = _launch_bwd(do, q, k, v, bias, o, lse, dq, dk, dv, seed, dropout_p, seq_per_prog)
    return dq, dk, dv, db


def _setup_context(ctx, inputs, output):
    q, k, v, bias, seed, dropout_p, seq_per_prog = inputs
    o, lse = output
    ctx.save_for_backward(q, k, v, bias, o, lse, seed)
    ctx.dropout_p, ctx.seq_per_prog = dropout_p, seq_per_prog


def _backward(ctx, do, _dlse):
    q, k, v, bias, o, lse, seed = ctx.saved_tensors
    dq, dk, dv, db = short_attn_bwd(do, q, k, v, bias, o, lse, seed,
                                    ctx.dropout_p, ctx.seq_per_prog)
    return dq, dk, dv, (db if bias is not None else None), None, None, None


short_attn_fwd.register_autograd(_backward, setup_context=_setup_context)


# Packed: the qkv projection's output [N, L, 3*H*D] in, [N, L, H*D] out, and the
# gradient comes back in the same packed layout, so no permute or copy surrounds the op.
# Opaque custom ops, not triton_op: the kernels write into views of one buffer,
# which Inductor's functionalization would turn into a clone per view.
def _unpack(qkv, H):
    q, k, v = qkv.unflatten(-1, (3, H, 16)).permute(2, 0, 3, 1, 4)
    return q, k, v


def _heads(x, H):
    """[N, L, H*D] -> [N, H, L, D] view."""
    return x.unflatten(-1, (H, 16)).transpose(1, 2)


def _direct(kernel):
    return kernel


@torch.library.custom_op("thesis::short_attn_packed_fwd", mutates_args=())
def short_attn_packed_fwd(qkv: Tensor, bias: Optional[Tensor], seed: Tensor, heads: int,
                          dropout_p: float, seq_per_prog: int,
                          bwd_variant: int) -> tuple[Tensor, Tensor]:
    q, k, v = _unpack(qkv, heads)
    _check(q, k, v)
    N, L = qkv.shape[:2]
    o = torch.empty((N, L, heads * 16), device=qkv.device, dtype=qkv.dtype)
    lse = _launch_fwd(q, k, v, bias, _heads(o, heads), seed, dropout_p, seq_per_prog, wrap=_direct)
    return o, lse


@short_attn_packed_fwd.register_fake
def _(qkv, bias, seed, heads, dropout_p, seq_per_prog, bwd_variant):
    N, L = qkv.shape[:2]
    lp = triton.cdiv(L, TILE) * TILE if L > WHOLE_MAX_L else max(16, triton.next_power_of_2(L))
    return qkv.new_empty((N, L, heads * 16)), qkv.new_empty((N, heads, lp))


@torch.library.custom_op("thesis::short_attn_packed_bwd", mutates_args=())
def short_attn_packed_bwd(do: Tensor, qkv: Tensor, bias: Optional[Tensor], o: Tensor,
                          lse: Tensor, seed: Tensor, heads: int, dropout_p: float,
                          seq_per_prog: int, bwd_variant: int) -> tuple[Tensor, Tensor]:
    # bwd_variant bit 0: accumulate dq in its own [N, H, L, D] buffer, then copy it in;
    #             bit 1: read dO and O from per-head contiguous copies.
    do = _heads(do.contiguous(), heads)
    o = _heads(o, heads)
    if bwd_variant & 2:
        do, o = do.contiguous(), o.contiguous()
    dqkv = torch.empty(qkv.shape, device=qkv.device, dtype=qkv.dtype)
    dq, dk, dv = _unpack(dqkv, heads)
    tiled = qkv.shape[1] > WHOLE_MAX_L
    dq_acc = torch.zeros(dq.shape, device=dq.device, dtype=dq.dtype) if tiled and bwd_variant & 1 else dq
    if tiled and dq_acc is dq:
        dq.zero_()  # the tiled path accumulates dq with atomics
    db = _launch_bwd(do, *_unpack(qkv, heads), bias, o, lse,
                     dq_acc, dk, dv, seed, dropout_p, seq_per_prog, wrap=_direct)
    if dq_acc is not dq:
        dq.copy_(dq_acc)
    return dqkv, db


@short_attn_packed_bwd.register_fake
def _(do, qkv, bias, o, lse, seed, heads, dropout_p, seq_per_prog, bwd_variant):
    L = qkv.shape[1]
    db_shape = (heads, L, L) if bias is not None else (0,)
    return qkv.new_empty(qkv.shape), qkv.new_empty(db_shape)


def _setup_context_packed(ctx, inputs, output):
    qkv, bias, seed, heads, dropout_p, seq_per_prog, bwd_variant = inputs
    o, lse = output
    ctx.save_for_backward(qkv, bias, o, lse, seed)
    ctx.heads, ctx.dropout_p, ctx.seq_per_prog = heads, dropout_p, seq_per_prog
    ctx.bwd_variant = bwd_variant


def _backward_packed(ctx, do, _dlse):
    qkv, bias, o, lse, seed = ctx.saved_tensors
    dqkv, db = short_attn_packed_bwd(do, qkv, bias, o, lse, seed, ctx.heads,
                                     ctx.dropout_p, ctx.seq_per_prog, ctx.bwd_variant)
    return dqkv, (db if bias is not None else None), None, None, None, None, None


short_attn_packed_fwd.register_autograd(_backward_packed, setup_context=_setup_context_packed)


def triton_attention(q, k, v, bias=None, dropout_p: float = 0.0, seq_per_prog: int = 16):
    """Same interface as attention_patch.math_attention."""
    seed = torch.randint(0, 2**31 - 1, (1,), device=q.device, dtype=torch.int32)
    o, _ = short_attn_fwd(q, k, v, bias, seed, float(dropout_p), seq_per_prog)
    return o


def triton_attention_packed(qkv, heads: int, bias=None, dropout_p: float = 0.0,
                            seq_per_prog: int = 16, bwd_variant: int = 0):
    """qkv: [N, L, 3*heads*16] as produced by the qkv projection; returns [N, L, heads*16]."""
    seed = torch.randint(0, 2**31 - 1, (1,), device=qkv.device, dtype=torch.int32)
    o, _ = short_attn_packed_fwd(qkv, bias, seed, heads, float(dropout_p), seq_per_prog,
                                 bwd_variant)
    return o


if __name__ == "__main__":
    # Correctness test against math_attention; without a GPU:
    #   TRITON_INTERPRET=1 python tools/triton_short_attn.py
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from attention_patch import math_attention

    device = "cuda" if torch.cuda.is_available() and not os.environ.get("TRITON_INTERPRET") else "cpu"
    torch.manual_seed(0)
    worst = 0.0
    for L, with_bias in ((23, False), (86, True), (86, False), (40, True)):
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

        # Packed layout: projection output in, [N, L, H*D] out, gradient back in the packed layout.
        qkv = torch.randn(N, L, 3 * H * D, device=device, requires_grad=True)
        leaves = [qkv] + ([bias] if with_bias else [])
        gp = torch.randn(N, L, H * D, device=device)
        ref = math_attention(*_unpack(qkv, H), bias, 0.0).transpose(1, 2).flatten(2)
        ref_grads = torch.autograd.grad(ref, leaves, gp)
        for variant in range(4):
            out = triton_attention_packed(qkv, H, bias, 0.0, seq_per_prog=2, bwd_variant=variant)
            grads = torch.autograd.grad(out, leaves, gp)
            errs = [(out - ref).abs().max().item()] + [(a - b).abs().max().item() for a, b in zip(grads, ref_grads)]
            print(f"  packed (bwd variant {variant}): max abs err out/dqkv{'/dbias' if with_bias else ''}:",
                  " ".join(f"{e:.1e}" for e in errs))
            worst = max(worst, *errs)
    print("PASS" if worst < 1e-4 else "FAIL", f"(worst {worst:.1e})")

    if device == "cuda":
        # fullgraph=True raises on any graph break.
        f = torch.compile(lambda a, b, c, d: triton_attention(a, b, c, d, 0.25), fullgraph=True)
        for L, with_bias in ((23, False), (86, True)):
            q, k, v = (torch.randn(64, 4, L, 16, device=device, requires_grad=True) for _ in range(3))
            bias = torch.zeros(4, L, L, device=device, requires_grad=True) if with_bias else None
            f(q, k, v, bias).sum().backward()
        lin_in, lin_out = torch.nn.Linear(64, 192).cuda(), torch.nn.Linear(64, 64).cuda()
        bias = torch.zeros(4, 86, 86, device=device, requires_grad=True)
        g = torch.compile(lambda x: lin_out(triton_attention_packed(lin_in(x), 4, bias, 0.25)),
                          fullgraph=True)
        g(torch.randn(64, 86, 64, device=device)).sum().backward()
        print("torch.compile fullgraph: OK")
