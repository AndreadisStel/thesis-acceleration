# Results

Each experiment changes one thing and has its own write-up: the prediction written before measuring, the exact command, the result, and what it means for the next step.

| # | Experiment | Write-up |
|---|---|---|
| 1 | FP32 baseline profile (Nsight Systems) | [01_fp32_baseline.md](01_fp32_baseline.md) |
| 2 | FP16 autocast on the GTX 1660 | [02_fp16.md](02_fp16.md) |
| 3 | Number formats on an A100 | [03_a100_precision.md](03_a100_precision.md) |
| 4 | `torch.compile` on the GTX 1660 | [04_compile.md](04_compile.md) |
| 5 | `torch.compile` + BF16 on an A100, full-fold accuracy | [05_a100_compile.md](05_a100_compile.md) |
| 6 | Attention as matmul + softmax for short sequences | [06_attention_math.md](06_attention_math.md) |
| 7 | Custom Triton attention kernel (work in progress) | [07_triton_kernel.md](07_triton_kernel.md) |
| 8 | Triton kernel as a custom op, math path for temporal attention | [08_triton_custom_op.md](08_triton_custom_op.md) |
| 9 | Tiled Triton kernel for the temporal attention | [09_triton_tiled.md](09_triton_tiled.md) |
| 10 | CUDA kernel for the spatial attention | [10_cuda_kernel.md](10_cuda_kernel.md) |
| 11 | Packed QKV layout for the spatial attention kernel | [11_packed_qkv.md](11_packed_qkv.md) |

## Setup used everywhere unless stated

- **Model:** FST transformer (`fst_lap_band_sfirst`, 115K parameters), BCI Competition IV 2a, leave-one-subject-out fold 1 (train 23,040 windows, validation 4,608, test 3,456), seed 0, thesis commit 72bcb99.
- **Desktop GPU:** GeForce GTX 1660 (TU116, sm_75, not the Super), 6 GB GDDR5, 192 GB/s, ~5 TFLOPS FP32, no Tensor Cores. CPU Ryzen 5 3600, 16 GB RAM.
- **Software:** Ubuntu 26.04, driver 620.73.04, PyTorch 2.11.0+cu126, cuDNN 9.10.2, Nsight Systems 2026.6.1.
- **Timing:** epoch 2 or the median of epochs 2+; epoch 1 is excluded as warm-up (cuDNN/cuBLAS algorithm search, allocator growth, compilation).
- **Thesis code is not edited.** `tools/profile_thesis.py` imports the thesis training script, wraps a few functions (monkey-patching) and runs it. All profiling outputs go to `runs/`, never into the thesis results.
