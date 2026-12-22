"""Swap the attention implementation inside the thesis model at runtime.

Replaces _BiasedMHA.forward (src/models/fst_transformer_v2.py) with a copy
that calls the selected attention function. Modes:

  sdpa            F.scaled_dot_product_attention, as in the thesis code
  math            matmul -> softmax -> dropout -> matmul, written out
  math-spatial    math for the spatial attention, sdpa for the temporal
  triton-spatial  Triton kernel (triton_short_attn.py) for the spatial
                  attention (no bias); temporal attention stays on sdpa
  triton-math     Triton kernel for the spatial attention, math for temporal
  triton          Triton kernels for both (tiled kernel for temporal)
  cuda            CUDA kernel (cuda_short_attn.py) for spatial, tiled Triton for temporal
  packed          as cuda, but the spatial kernel reads the qkv projection's output and
                  writes the attention output and the qkv gradient in the linear
                  layers' layouts, so no permute copies surround it. The temporal
                  attention stays on the separate-tensor path: its tiled backward
                  is slower on the packed layout than the copies it would save.
  packed-math     packed CUDA kernel for spatial, math for temporal

Both compute softmax(q k^T / sqrt(d) + bias), dropout, @ v; only the kernels
and the dropout random numbers differ. The Triton and CUDA kernels are FP32
only: under autocast their inputs are cast to FP32 and the output cast back.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MODES = ("sdpa", "math", "math-spatial", "triton-spatial", "triton-math", "triton", "cuda",
         "packed", "packed-math")


def math_attention(q, k, v, bias=None, dropout_p: float = 0.0):
    """q, k, v: [N, H, L, Hd]; bias: None or broadcastable to [N, H, L, L]."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q * scale, k.transpose(-2, -1))
    if bias is not None:
        scores = scores + bias
    probs = torch.softmax(scores, dim=-1)
    if dropout_p > 0.0:
        probs = F.dropout(probs, p=dropout_p, training=True)
    return torch.matmul(probs, v)


def sdpa_attention(q, k, v, bias=None, dropout_p: float = 0.0):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=dropout_p)


def in_fp32(kernel):
    """Run an FP32-only attention kernel on inputs of any precision."""
    def attention(q, k, v, bias=None, dropout_p: float = 0.0):
        b = None if bias is None else bias.float()
        return kernel(q.float(), k.float(), v.float(), b, dropout_p=dropout_p).to(q.dtype)
    return attention


def install(mode: str) -> None:
    """Patch _BiasedMHA for every instance. Call before the model is built."""
    assert mode in MODES, f"--attn must be one of {MODES}, got {mode!r}"
    if mode == "sdpa":
        return
    from src.models import fst_transformer_v2 as fst

    if mode == "math":
        attention = math_attention
    else:
        from triton_short_attn import triton_attention

        triton_attention = in_fp32(triton_attention)
        temporal = {"math-spatial": sdpa_attention, "triton-spatial": sdpa_attention,
                    "triton-math": math_attention, "triton": triton_attention,
                    "cuda": triton_attention, "packed": triton_attention,
                    "packed-math": math_attention}[mode]
        spatial = math_attention if mode == "math-spatial" else triton_attention
        if mode in ("cuda", "packed", "packed-math"):
            from cuda_short_attn import cuda_attention
            spatial = in_fp32(cuda_attention)

        def attention(q, k, v, bias, dropout_p):
            # Spatial attention is the call without a bias.
            fn = spatial if bias is None else temporal
            return fn(q, k, v, bias, dropout_p=dropout_p)

    packed = mode in ("packed", "packed-math")
    if packed:
        from cuda_short_attn import cuda_attention_packed

    def forward(self, x, bias=None, values=None):
        # Copy of _BiasedMHA.forward; only the attention call differs.
        B, L, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        p = self.attn_dropout if self.training else 0.0

        if packed and values is None and bias is None:
            qkv = self.qkv(x)
            out = cuda_attention_packed(qkv.float(), H, dropout_p=p).to(qkv.dtype)
            return self.proj_drop(self.proj(out))

        qkv = self.qkv(x).reshape(B, L, 3, H, Hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if values is not None:
            v = F.linear(values, self.qkv.weight[2 * D:], self.qkv.bias[2 * D:])
            v = v.reshape(B, L, H, Hd).permute(0, 2, 1, 3)

        out = attention(q, k, v, bias, dropout_p=p)

        out = out.permute(0, 2, 1, 3).reshape(B, L, D)
        return self.proj_drop(self.proj(out))

    fst._BiasedMHA.forward = forward
    print(f"[attn] _BiasedMHA.forward patched: mode={mode}", flush=True)
