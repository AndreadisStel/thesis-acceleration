"""Measure matrix-multiply speed per number format on this GPU.

Why: the FP16 training run was 1.68x slower than FP32 on the GTX 1660. The
profile showed that FP16 matmuls use Tensor Core kernels (names with
"s884gemm"), and the GTX 1660 has no Tensor Cores. This script checks that
directly, and on an Ampere GPU (A100, RTX A4000) also measures TF32 and BF16,
which only exist there.

TFLOPS = floating-point operations per second / 10^12.
A matmul of two n x n matrices does n multiplications and n additions for
each of the n x n outputs: 2 * n^3 operations in total.

Run:
  ~/projects/eeg-mi-thesis-code/.venv/bin/python ~/projects/thesis-acceleration/tools/matmul_fp16_vs_fp32.py
"""
import time

import torch


def time_matmul(dtype: torch.dtype, n: int = 4096, iters: int = 20) -> float:
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    for _ in range(3):  # warm-up: cuBLAS picks its kernel on the first calls
        a @ b
    torch.cuda.synchronize()  # wait until the GPU is idle before starting the clock
    start = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()  # launches are asynchronous: wait for the GPU to finish
    return (time.perf_counter() - start) / iters


n = 4096
ampere = torch.cuda.get_device_capability(0) >= (8, 0)  # TF32 and fast BF16 need sm_80+
print(f"{torch.cuda.get_device_name(0)}  (compute capability "
      f"{'.'.join(map(str, torch.cuda.get_device_capability(0)))}, torch {torch.__version__})")

cases = [("FP32", torch.float32, False), ("FP16", torch.float16, False)]
if ampere:
    cases += [("TF32", torch.float32, True), ("BF16", torch.bfloat16, False)]

for label, dtype, tf32 in cases:
    torch.backends.cuda.matmul.allow_tf32 = tf32
    seconds = time_matmul(dtype, n)
    tflops = 2 * n**3 / seconds / 1e12
    print(f"{label:5s} {seconds * 1e3:7.2f} ms per matmul   {tflops:6.2f} TFLOPS")
torch.backends.cuda.matmul.allow_tf32 = False
