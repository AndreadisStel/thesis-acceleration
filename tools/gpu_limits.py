"""Measured limits of the GPU, to set the model's kernels against.

  read      bandwidth of repeated reads against buffer size: L2, then device memory
  matmul    TFLOPS of one large matmul and of batched products with the shapes of
            the model's attention scores ([L, 16] @ [16, L]), in FP32, TF32 and BF16
  launch    CPU time to launch one small kernel

  cd ~/projects/eeg-mi-thesis-code
  uv run python ~/projects/thesis-acceleration/tools/gpu_limits.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch
import torch.utils.cpp_extension as cpp_ext

sys.path.insert(0, str(Path(__file__).resolve().parent))
from attn_bench import time_ms  # noqa: E402

# All blocks fit on the GPU at once, so each repetition sweeps the whole buffer before
# the next one starts, and the shift keeps an SM from rereading its own part from L1.
_READ = """
extern "C" __global__ void read_loop(const float4* p, int n, int reps, float* out) {
    const int T = gridDim.x * blockDim.x;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    float s = 0.f;
    for (int r = 0; r < reps; r++) {
        const int start = (int)((t + (long long)r * 7 * blockDim.x) % T);
        for (int i = start; i < n; i += T) {
            const float4 v = p[i];
            s += v.x + v.y + v.z + v.w;
        }
    }
    if (s != 0.f) out[0] = s;   // the buffer is zero: keeps the loads, never stores
}
"""


def read_bandwidth() -> None:
    if cpp_ext.CUDA_HOME is None:
        cpp_ext.CUDA_HOME = os.path.dirname(torch.__file__)   # NVRTC wrapper needs one; no headers are used
    kernel = torch.cuda._compile_kernel(_READ, "read_loop")
    out = torch.zeros(1, device="cuda")
    print("== read: buffer size, GB/s")
    blocks = 8 * torch.cuda.get_device_properties(0).multi_processor_count   # 1,024 threads per SM
    for kib in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 262144):
        n = kib * 1024 // 16
        buf = torch.zeros(n * 4, device="cuda")
        reps = 4 * 2**20 // kib   # 4 GiB in total
        ms = time_ms(lambda: kernel(grid=(blocks, 1, 1), block=(128, 1, 1), args=[buf, n, reps, out]), 2, 5)
        print(f"  {kib / 1024:>6.1f} MiB {4 * 2**30 / ms / 1e6:>8.0f}")


def matmul_rate() -> None:
    print("\n== matmul: TFLOPS, and FLOPs per byte read and written")
    print(f"  {'shape':<30}{'FP32':>8}{'TF32':>8}{'BF16':>8}{'FLOP/B FP32':>13}{'BF16':>7}")
    cases = {"4096 x 4096": (1, 4096, 4096), "20,000 x [23,16] @ [16,23]": (20000, 23, 16),
             "5,000 x [86,16] @ [16,86]": (5000, 86, 16)}
    for name, (batch, n, k) in cases.items():
        flops = 2 * batch * n * n * k
        elements = batch * (2 * n * k + n * n)
        row = []
        for dtype, tf32 in ((torch.float32, False), (torch.float32, True), (torch.bfloat16, False)):
            torch.backends.cuda.matmul.allow_tf32 = tf32
            a = torch.randn(batch, n, k, device="cuda", dtype=dtype)
            b = torch.randn(batch, k, n, device="cuda", dtype=dtype)
            row.append(flops / time_ms(lambda: torch.bmm(a, b), 5, 10) / 1e9)
        torch.backends.cuda.matmul.allow_tf32 = False
        print(f"  {name:<30}{row[0]:>8.2f}{row[1]:>8.2f}{row[2]:>8.2f}"
              f"{flops / elements / 4:>13.1f}{flops / elements / 2:>7.1f}")


def launch_time() -> None:
    x = torch.zeros(1, device="cuda")
    for _ in range(100):
        x.add_(1)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(500):   # fewer than the launch queue holds, so the CPU never waits
        x.add_(1)
    print(f"\n== launch: {(time.perf_counter() - start) / 500 * 1e6:.1f} us per kernel (CPU)")


if __name__ == "__main__":
    assert torch.cuda.is_available(), "needs a CUDA GPU"
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}  SMs: {p.multi_processor_count}  memory: {p.total_memory / 2**30:.1f} GiB"
          f"  torch {torch.__version__}\n")
    read_bandwidth()
    matmul_rate()
    launch_time()
