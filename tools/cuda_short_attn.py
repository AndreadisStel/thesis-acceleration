"""CUDA attention kernel for the spatial attention (L <= 32, head dim 16, FP32, no bias).

One warp per (sequence, head), one thread per query row, so a 23-token
sequence uses 23 of 32 lanes and no 32 x 32 tile is padded. Every tensor is
read and written through strides, so the packed variant takes the qkv
projection's output and returns its gradient in that layout, with no permute
copies around the op. The warp copies the sequence's q, k, v (and in the
backward dO, O) into shared memory together, so global loads and stores stay
coalesced for strided inputs; each thread then keeps its row of scores in
registers. The backward runs two
passes over the same shared-memory data: thread = query row for dq, then
thread = key row for dk and dv, so no cross-thread sums or atomics.

Dropout draws from a counter-based hash of (seed, position), so the backward
regenerates the forward's mask. Compiled at first use with NVRTC
(torch.cuda._compile_kernel): no nvcc needed.
"""
from __future__ import annotations

import math
import os

import torch
from torch import Tensor

D = 16
MAX_L = 32
FWD_WARPS = 4
BWD_WARPS = 4

_SRC = r"""
#define D 16
#define MAX_L 32
#define PAD 17   // row stride in shared memory: one thread per row reads without bank conflicts

__device__ __forceinline__ float uniform01(unsigned seed, unsigned idx) {
    unsigned x = idx * 0x9E3779B9u ^ seed;
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return (x >> 8) * (1.0f / 16777216.0f);
}

// Warp-cooperative copy of an [L, D] tile: neighbouring lanes touch neighbouring
// floats in global memory (two 64-byte rows per instruction), whatever the row stride.
__device__ __forceinline__ void load_rows(float* dst, const float* src, int row_stride, int L, int lane) {
    for (int idx = lane; idx < L * D; idx += 32) {
        const int r = idx / D, d = idx % D;
        dst[r * PAD + d] = src[r * row_stride + d];
    }
}

__device__ __forceinline__ void store_rows(float* dst, int row_stride, const float* src, int L, int lane) {
    for (int idx = lane; idx < L * D; idx += 32) {
        const int r = idx / D, d = idx % D;
        dst[r * row_stride + d] = src[r * PAD + d];
    }
}

extern "C" __global__ void attn_fwd(
    const float* Q, const float* K, const float* V, float* O, float* LSE, const int* SEED,
    int NH, int H, int L,
    int sqn, int sqh, int sql, int skn, int skh, int skl, int svn, int svh, int svl,
    int son, int soh, int sol,
    double scale_d, double p_drop_d)
{
    extern __shared__ float smem[];
    const int lane = threadIdx.x, w = threadIdx.y;
    const int seq = blockIdx.x * blockDim.y + w;
    if (seq >= NH) return;   // whole warp
    const int n = seq / H, h = seq % H;
    const float scale = (float)scale_d, p_drop = (float)p_drop_d;
    float* Qs = smem + w * 3 * L * PAD;   // reused for the output rows
    float* Ks = Qs + L * PAD;
    float* Vs = Ks + L * PAD;

    load_rows(Qs, Q + n * sqn + h * sqh, sql, L, lane);
    load_rows(Ks, K + n * skn + h * skh, skl, L, lane);
    load_rows(Vs, V + n * svn + h * svh, svl, L, lane);
    __syncwarp();

    if (lane < L) {
        float q[D];
        #pragma unroll
        for (int d = 0; d < D; d++) q[d] = Qs[lane * PAD + d] * scale;

        float s[MAX_L];
        float m = __int_as_float(0xff800000);  // -inf
        #pragma unroll
        for (int j = 0; j < MAX_L; j++) {
            if (j < L) {
                float a = 0.f;
                #pragma unroll
                for (int d = 0; d < D; d++) a += q[d] * Ks[j * PAD + d];
                s[j] = a;
                m = fmaxf(m, a);
            }
        }

        const unsigned seed = (unsigned)SEED[0];
        const unsigned base = (unsigned)seq * L * L + lane * L;
        const float inv_keep = 1.f / (1.f - p_drop);
        float z = 0.f, o[D];
        #pragma unroll
        for (int d = 0; d < D; d++) o[d] = 0.f;
        #pragma unroll
        for (int j = 0; j < MAX_L; j++) {
            if (j < L) {
                float e = expf(s[j] - m);
                z += e;  // normaliser uses the probabilities before dropout
                if (p_drop > 0.f) e = uniform01(seed, base + j) >= p_drop ? e * inv_keep : 0.f;
                #pragma unroll
                for (int d = 0; d < D; d++) o[d] += e * Vs[j * PAD + d];
            }
        }
        const float inv_z = 1.f / z;
        #pragma unroll
        for (int d = 0; d < D; d++) Qs[lane * PAD + d] = o[d] * inv_z;   // own row only
        LSE[seq * L + lane] = m + logf(z);
    }
    __syncwarp();
    store_rows(O + n * son + h * soh, sol, Qs, L, lane);
}

extern "C" __global__ void attn_bwd(
    const float* Q, const float* K, const float* V, const float* O, const float* DO,
    const float* LSE, float* DQ, float* DK, float* DV, const int* SEED,
    int NH, int H, int L,
    int sqn, int sqh, int sql, int skn, int skh, int skl, int svn, int svh, int svl,
    int son, int soh, int sol, int sdn, int sdh, int sdl, int sgn, int sgh, int sgl,
    double scale_d, double p_drop_d)
{
    extern __shared__ float smem[];
    const int lane = threadIdx.x, w = threadIdx.y;
    const int seq = blockIdx.x * blockDim.y + w;
    if (seq >= NH) return;   // whole warp
    const int n = seq / H, h = seq % H;
    const float scale = (float)scale_d, p_drop = (float)p_drop_d;
    float* Qs = smem + w * (5 * L * PAD + 2 * L);
    float* Ks = Qs + L * PAD;                        // reused for dk
    float* Vs = Ks + L * PAD;                        // reused for dv
    float* DOs = Vs + L * PAD;
    float* Os = DOs + L * PAD;                       // reused for dq
    float* lse_s = Os + L * PAD;
    float* delta_s = lse_s + L;

    load_rows(Qs, Q + n * sqn + h * sqh, sql, L, lane);
    load_rows(Ks, K + n * skn + h * skh, skl, L, lane);
    load_rows(Vs, V + n * svn + h * svh, svl, L, lane);
    load_rows(DOs, DO + n * sdn + h * sdh, sdl, L, lane);
    load_rows(Os, O + n * son + h * soh, sol, L, lane);
    if (lane < L) lse_s[lane] = LSE[seq * L + lane];
    __syncwarp();
    if (lane < L) {
        float delta = 0.f;
        #pragma unroll
        for (int d = 0; d < D; d++) delta += DOs[lane * PAD + d] * Os[lane * PAD + d];
        delta_s[lane] = delta;
    }
    __syncwarp();

    const unsigned seed = (unsigned)SEED[0];
    const unsigned seq_base = (unsigned)seq * L * L;
    const float inv_keep = 1.f / (1.f - p_drop);

    // Pass 1: thread = query row i -> dq_i = scale * sum_j dS_ij k_j
    if (lane < L) {
        const int i = lane;
        const float lse = lse_s[i], delta = delta_s[i];
        float q[D], dout[D], dq[D];
        #pragma unroll
        for (int d = 0; d < D; d++) { q[d] = Qs[i * PAD + d]; dout[d] = DOs[i * PAD + d]; dq[d] = 0.f; }
        for (int j = 0; j < L; j++) {
            float s = 0.f, dpd = 0.f;
            #pragma unroll
            for (int d = 0; d < D; d++) {
                s += q[d] * Ks[j * PAD + d];
                dpd += dout[d] * Vs[j * PAD + d];
            }
            const float p = expf(s * scale - lse);
            float dp = dpd;
            if (p_drop > 0.f) dp = uniform01(seed, seq_base + i * L + j) >= p_drop ? dpd * inv_keep : 0.f;
            const float ds = p * (dp - delta);
            #pragma unroll
            for (int d = 0; d < D; d++) dq[d] += ds * Ks[j * PAD + d];
        }
        #pragma unroll
        for (int d = 0; d < D; d++) Os[i * PAD + d] = dq[d] * scale;   // own row; Os is no longer read
    }

    // Pass 2: thread = key row j -> dk_j = scale * sum_i dS_ij q_i, dv_j = sum_i Pdrop_ij do_i
    float dk[D], dv[D];
    if (lane < L) {
        const int j = lane;
        float k[D], v[D];
        #pragma unroll
        for (int d = 0; d < D; d++) { k[d] = Ks[j * PAD + d]; v[d] = Vs[j * PAD + d]; dk[d] = 0.f; dv[d] = 0.f; }
        for (int i = 0; i < L; i++) {
            float s = 0.f, dpd = 0.f;
            #pragma unroll
            for (int d = 0; d < D; d++) {
                s += Qs[i * PAD + d] * k[d];
                dpd += DOs[i * PAD + d] * v[d];
            }
            const float p = expf(s * scale - lse_s[i]);
            float pd = p, dp = dpd;
            if (p_drop > 0.f) {
                const bool keep = uniform01(seed, seq_base + i * L + j) >= p_drop;
                pd = keep ? p * inv_keep : 0.f;
                dp = keep ? dpd * inv_keep : 0.f;
            }
            const float ds = p * (dp - delta_s[i]);
            #pragma unroll
            for (int d = 0; d < D; d++) {
                dk[d] += ds * Qs[i * PAD + d];
                dv[d] += pd * DOs[i * PAD + d];
            }
        }
    }
    __syncwarp();   // every thread is done reading Ks and Vs
    if (lane < L) {
        #pragma unroll
        for (int d = 0; d < D; d++) { Ks[lane * PAD + d] = dk[d] * scale; Vs[lane * PAD + d] = dv[d]; }
    }
    __syncwarp();
    const int g = n * sgn + h * sgh;   // dq, dk, dv share one layout
    store_rows(DQ + g, sgl, Os, L, lane);
    store_rows(DK + g, sgl, Ks, L, lane);
    store_rows(DV + g, sgl, Vs, L, lane);
}
"""

def _fwd_smem(L):  # bytes per warp: Q (then O), K, V
    return 3 * L * 17 * 4


def _bwd_smem(L):  # bytes per warp: Q, K, V, dO, O, lse, delta
    return (5 * L * 17 + 2 * L) * 4

_kernels: dict[str, object] = {}


def _kernel(name: str):
    if name not in _kernels:
        import torch.utils.cpp_extension as cpp_ext
        if cpp_ext.CUDA_HOME is None:
            # torch's NVRTC wrapper wants a CUDA_HOME for include paths; these kernels include no headers.
            cpp_ext.CUDA_HOME = os.path.dirname(torch.__file__)
        _kernels[name] = torch.cuda._compile_kernel(_SRC, name)
    return _kernels[name]


def _check(*ts):
    for t in ts:
        assert t.is_cuda and t.dtype == torch.float32, "CUDA FP32 only"
        assert t.shape[-1] == D and t.stride(-1) == 1, "head dim 16, last dim contiguous"


def _strides(*ts):
    return [int(s) for t in ts for s in (t.stride(0), t.stride(1), t.stride(2))]


def _launch_fwd(q, k, v, o, lse, seed, dropout_p):
    """q, k, v, o: [N, H, L, D] views with any row/head/sequence strides."""
    N, H, L, _ = q.shape
    nh = N * H
    _kernel("attn_fwd")(
        grid=(math.ceil(nh / FWD_WARPS), 1, 1), block=(32, FWD_WARPS, 1),
        args=[q, k, v, o, lse, seed, nh, H, L, *_strides(q, k, v, o),
              1.0 / math.sqrt(D), float(dropout_p)],
        shared_mem=FWD_WARPS * _fwd_smem(L),
    )


def _launch_bwd(do, q, k, v, o, lse, dq, dk, dv, seed, dropout_p):
    """dq, dk, dv must share one layout."""
    assert dq.stride() == dk.stride() == dv.stride()
    N, H, L, _ = q.shape
    nh = N * H
    _kernel("attn_bwd")(
        grid=(math.ceil(nh / BWD_WARPS), 1, 1), block=(32, BWD_WARPS, 1),
        args=[q, k, v, o, do, lse, dq, dk, dv, seed, nh, H, L, *_strides(q, k, v, o, do, dq),
              1.0 / math.sqrt(D), float(dropout_p)],
        shared_mem=BWD_WARPS * _bwd_smem(L),
    )


# Separate q, k, v: [N, H, L, D] in, [N, H, L, D] out.
@torch.library.custom_op("thesis::cuda_attn_fwd", mutates_args=())
def cuda_attn_fwd(q: Tensor, k: Tensor, v: Tensor, seed: Tensor,
                  dropout_p: float) -> tuple[Tensor, Tensor]:
    _check(q, k, v)
    N, H, L, _ = q.shape
    o = torch.empty((N, H, L, D), device=q.device, dtype=q.dtype)
    lse = torch.empty((N, H, L), device=q.device, dtype=torch.float32)
    _launch_fwd(q, k, v, o, lse, seed, dropout_p)
    return o, lse


@cuda_attn_fwd.register_fake
def _(q, k, v, seed, dropout_p):
    N, H, L, _ = q.shape
    return q.new_empty((N, H, L, D)), q.new_empty((N, H, L))


@torch.library.custom_op("thesis::cuda_attn_bwd", mutates_args=())
def cuda_attn_bwd(do: Tensor, q: Tensor, k: Tensor, v: Tensor, o: Tensor, lse: Tensor,
                  seed: Tensor, dropout_p: float) -> tuple[Tensor, Tensor, Tensor]:
    if do.stride(-1) != 1:
        do = do.contiguous()
    dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    dk = torch.empty_like(dq)
    dv = torch.empty_like(dq)
    _launch_bwd(do, q, k, v, o, lse, dq, dk, dv, seed, dropout_p)
    return dq, dk, dv


@cuda_attn_bwd.register_fake
def _(do, q, k, v, o, lse, seed, dropout_p):
    return q.new_empty(q.shape), q.new_empty(q.shape), q.new_empty(q.shape)


def _setup_context(ctx, inputs, output):
    q, k, v, seed, dropout_p = inputs
    o, lse = output
    ctx.save_for_backward(q, k, v, o, lse, seed)
    ctx.dropout_p = dropout_p


def _backward(ctx, do, _dlse):
    q, k, v, o, lse, seed = ctx.saved_tensors
    dq, dk, dv = cuda_attn_bwd(do, q, k, v, o, lse, seed, ctx.dropout_p)
    return dq, dk, dv, None, None


cuda_attn_fwd.register_autograd(_backward, setup_context=_setup_context)


# Packed: the qkv projection's output [N, L, 3*H*D] in, [N, L, H*D] out, and the
# gradient comes back in the same packed layout, so no permute or copy surrounds the op.
def _unpack(qkv, H):
    q, k, v = qkv.unflatten(-1, (3, H, D)).permute(2, 0, 3, 1, 4)
    return q, k, v


def _heads(x, H):
    """[N, L, H*D] -> [N, H, L, D] view."""
    return x.unflatten(-1, (H, D)).transpose(1, 2)


@torch.library.custom_op("thesis::cuda_attn_packed_fwd", mutates_args=())
def cuda_attn_packed_fwd(qkv: Tensor, heads: int, seed: Tensor,
                         dropout_p: float) -> tuple[Tensor, Tensor]:
    q, k, v = _unpack(qkv, heads)
    _check(q, k, v)
    N, L = qkv.shape[:2]
    o = torch.empty((N, L, heads * D), device=qkv.device, dtype=qkv.dtype)
    lse = torch.empty((N, heads, L), device=qkv.device, dtype=torch.float32)
    _launch_fwd(q, k, v, _heads(o, heads), lse, seed, dropout_p)
    return o, lse


@cuda_attn_packed_fwd.register_fake
def _(qkv, heads, seed, dropout_p):
    N, L = qkv.shape[:2]
    return qkv.new_empty((N, L, heads * D)), qkv.new_empty((N, heads, L))


@torch.library.custom_op("thesis::cuda_attn_packed_bwd", mutates_args=())
def cuda_attn_packed_bwd(do: Tensor, qkv: Tensor, o: Tensor, lse: Tensor, heads: int,
                         seed: Tensor, dropout_p: float) -> Tensor:
    if do.stride(-1) != 1:
        do = do.contiguous()
    q, k, v = _unpack(qkv, heads)
    dqkv = torch.empty(qkv.shape, device=qkv.device, dtype=qkv.dtype)
    dq, dk, dv = _unpack(dqkv, heads)
    _launch_bwd(_heads(do, heads), q, k, v, _heads(o, heads), lse, dq, dk, dv, seed, dropout_p)
    return dqkv


@cuda_attn_packed_bwd.register_fake
def _(do, qkv, o, lse, heads, seed, dropout_p):
    return qkv.new_empty(qkv.shape)


def _setup_context_packed(ctx, inputs, output):
    qkv, heads, seed, dropout_p = inputs
    o, lse = output
    ctx.save_for_backward(qkv, o, lse, seed)
    ctx.heads, ctx.dropout_p = heads, dropout_p


def _backward_packed(ctx, do, _dlse):
    qkv, o, lse, seed = ctx.saved_tensors
    return cuda_attn_packed_bwd(do, qkv, o, lse, ctx.heads, seed, ctx.dropout_p), None, None, None


cuda_attn_packed_fwd.register_autograd(_backward_packed, setup_context=_setup_context_packed)


def _seed(device):
    return torch.randint(0, 2**31 - 1, (1,), device=device, dtype=torch.int32)


def cuda_attention(q, k, v, bias=None, dropout_p: float = 0.0):
    """Same interface as attention_patch.math_attention; spatial shape only."""
    if bias is not None or q.shape[-2] > MAX_L:
        raise RuntimeError(f"cuda kernel: no bias and L <= {MAX_L} only")
    o, _ = cuda_attn_fwd(q, k, v, _seed(q.device), float(dropout_p))
    return o


def cuda_attention_packed(qkv, heads: int, bias=None, dropout_p: float = 0.0):
    """qkv: [N, L, 3*heads*16] as produced by the qkv projection; returns [N, L, heads*16]."""
    if bias is not None or qkv.shape[1] > MAX_L:
        raise RuntimeError(f"cuda kernel: no bias and L <= {MAX_L} only")
    o, _ = cuda_attn_packed_fwd(qkv, heads, _seed(qkv.device), float(dropout_p))
    return o


if __name__ == "__main__":
    # Correctness test against math_attention (needs a GPU).
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from attention_patch import math_attention

    assert torch.cuda.is_available(), "needs a CUDA GPU"
    torch.manual_seed(0)
    worst = 0.0
    for L in (23, 32, 7):
        N, H = 5, 4
        # Non-contiguous q, k, v, as produced by the model's qkv permute.
        qkv = torch.randn(N, L, 3, H, D, device="cuda").permute(2, 0, 3, 1, 4)
        q, k, v = (t.detach().requires_grad_() for t in qkv)
        g = torch.randn(N, H, L, D, device="cuda")

        out = cuda_attention(q, k, v, None, 0.0)
        grads = torch.autograd.grad(out, [q, k, v], g)
        ref = math_attention(q, k, v, None, 0.0)
        ref_grads = torch.autograd.grad(ref, [q, k, v], g)
        errs = [(out - ref).abs().max().item()] + [(a - b).abs().max().item() for a, b in zip(grads, ref_grads)]
        print(f"L={L}  max abs err out/dq/dk/dv:", " ".join(f"{e:.1e}" for e in errs))
        worst = max(worst, *errs)

        # Dropout: the backward must reuse the forward's mask; compare with finite differences.
        x = q.detach().clone().requires_grad_()
        torch.manual_seed(1)
        out = cuda_attention(x, k, v, None, 0.25)
        (dx,) = torch.autograd.grad((out * g).sum(), [x])
        eps, idx = 1e-2, (1, 2, 3, 4)
        xp, xm = x.detach().clone(), x.detach().clone()
        xp[idx] += eps
        xm[idx] -= eps
        torch.manual_seed(1)
        fp = (cuda_attention(xp, k, v, None, 0.25) * g).sum()
        torch.manual_seed(1)
        fm = (cuda_attention(xm, k, v, None, 0.25) * g).sum()
        print(f"  dropout grad check: autograd {dx[idx].item():.4f}  finite diff {((fp - fm) / (2 * eps)).item():.4f}")

        # Equal scores and v = 1: with dropout the output averages 1 only if the mask keeps 75%.
        zeros = torch.zeros(2000, H, L, D, device="cuda")
        mean = cuda_attention(zeros, zeros, zeros + 1, None, 0.25).mean().item()
        print(f"  dropout output mean (expect ~1.000): {mean:.3f}")

        # Packed layout: projection output in, [N, L, H*D] out, gradient back in the packed layout.
        qkv = torch.randn(N, L, 3 * H * D, device="cuda", requires_grad=True)
        gp = torch.randn(N, L, H * D, device="cuda")
        out = cuda_attention_packed(qkv, H, None, 0.0)
        (dqkv,) = torch.autograd.grad(out, [qkv], gp)
        ref = math_attention(*_unpack(qkv, H), None, 0.0).transpose(1, 2).flatten(2)
        (ref_dqkv,) = torch.autograd.grad(ref, [qkv], gp)
        errs = [(out - ref).abs().max().item(), (dqkv - ref_dqkv).abs().max().item()]
        # Same seed: packed and separate paths must draw the same dropout mask.
        seed = _seed("cuda")
        o_sep, _ = cuda_attn_fwd(*_unpack(qkv.detach(), H), seed, 0.25)
        o_pk, _ = cuda_attn_packed_fwd(qkv.detach(), H, seed, 0.25)
        same = torch.equal(o_sep.transpose(1, 2).flatten(2), o_pk)
        print(f"  packed: max abs err out/dqkv: {errs[0]:.1e} {errs[1]:.1e}  same dropout as separate: {same}")
        worst = max(worst, *errs, 0.0 if same else 1.0)
    print("PASS" if worst < 1e-4 else "FAIL", f"(worst {worst:.1e})")

    f = torch.compile(lambda a, b, c: cuda_attention(a, b, c, None, 0.25), fullgraph=True)
    q, k, v = (torch.randn(64, 4, 23, D, device="cuda", requires_grad=True) for _ in range(3))
    f(q, k, v).sum().backward()
    lin_in, lin_out = torch.nn.Linear(64, 192).cuda(), torch.nn.Linear(64, 64).cuda()
    g = torch.compile(lambda x: lin_out(cuda_attention_packed(lin_in(x), 4, None, 0.25)), fullgraph=True)
    g(torch.randn(64, 23, 64, device="cuda")).sum().backward()
    print("torch.compile fullgraph: OK")
