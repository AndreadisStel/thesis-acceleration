"""Matrix-multiply throughput per number format on the current GPU.

FP32 and FP16 on any GPU; TF32 and BF16 as well on Ampere or newer.
A 4096 x 4096 matmul is 2 * n^3 floating-point operations.

  ~/projects/eeg-mi-thesis-code/.venv/bin/python ~/projects/thesis-acceleration/tools/matmul_fp16_vs_fp32.py
"""
import time

import torch


def time_matmul(dtype: torch.dtype, n: int = 4096, iters: int = 20) -> float:
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    for _ in range(3):  # warm-up
        a @ b
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


n = 4096
ampere = torch.cuda.get_device_capability(0) >= (8, 0)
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
