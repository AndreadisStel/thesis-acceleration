"""Swap the attention implementation inside the thesis model at runtime.

Replaces _BiasedMHA.forward (src/models/fst_transformer_v2.py) with a copy
that calls the selected attention function. Modes:

  sdpa            F.scaled_dot_product_attention, as in the thesis code
  math            matmul -> softmax -> dropout -> matmul, written out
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

Both compute softmax(q k^T / sqrt(d) + bias), dropout, @ v; only the kernels
and the dropout random numbers differ.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MODES = ("sdpa", "math", "triton-spatial", "triton-math", "triton", "cuda", "packed")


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

        temporal = {"triton-spatial": sdpa_attention, "triton-math": math_attention,
                    "triton": triton_attention, "cuda": triton_attention,
                    "packed": triton_attention}[mode]
        spatial = triton_attention
        if mode in ("cuda", "packed"):
            from cuda_short_attn import cuda_attention as spatial

        def attention(q, k, v, bias, dropout_p):
            # Spatial attention is the call without a bias.
            fn = spatial if bias is None else temporal
            return fn(q, k, v, bias, dropout_p=dropout_p)

    if mode == "packed":
        from cuda_short_attn import cuda_attention_packed

    def forward(self, x, bias=None, values=None):
        # Copy of _BiasedMHA.forward; only the attention call differs.
        B, L, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        p = self.attn_dropout if self.training else 0.0

        if mode == "packed" and values is None and bias is None:
            return self.proj_drop(self.proj(cuda_attention_packed(self.qkv(x), H, dropout_p=p)))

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
