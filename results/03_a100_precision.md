# 3. Number formats on an A100: 5.8x from the GPU, only 1.2-1.4x from precision

## Idea

FP16 failed on the GTX 1660 because it has no Tensor Cores. An A100 has them, plus TF32 and BF16. Same model, same fold, every number format, on one A100-SXM4-40GB of the university SLURM cluster (`cluster/a100_precision.sbatch`).

- **TF32:** FP32 inputs, matmuls on Tensor Cores with a 10-bit mantissa. No code change.
- **BF16:** 16 bits with FP32's exponent range, so no GradScaler needed.
- **FP16:** 16 bits, more mantissa than BF16 but small range, so it needs a GradScaler.

## Prediction (written before measuring)

- Matmul microbenchmark: FP16/BF16 ~10x FP32, TF32 ~5-7x.
- Training: much less, because matmuls are only ~10% of GPU time in the baseline profile. Also, with steps this short, the CPU launching ~400 kernels per step may become the limit. Expected 1.2-1.5x at batch 64 and somewhat more at batch 256.

## Command

```bash
cd ~/thesis-acceleration
sbatch cluster/a100_precision.sbatch
```

Job 2809618, node cn50, driver 580.178.04, PyTorch 2.11.0+cu128.

## Results

Matmul, 4096 × 4096:

| | A100 | % of spec peak | vs A100 FP32 | GTX 1660 |
|---|---|---|---|---|
| FP32 | 14.8 TFLOPS | 76% | 1x | 4.82 |
| TF32 | 123.2 | 79% | 8.3x | - |
| BF16 | 209.3 | 67% | 14x | - |
| FP16 | 268.5 | 86% | 18x | 0.58 |

Training, fold 1, epoch 2 (train + validation + test pass):

| Run | epoch 2 | vs FP32, same batch | peak allocated |
|---|---|---|---|
| b64 FP32 (TF32 off) | 19.7 s | 1x | 2.11 GiB |
| b64 TF32 | 16.7 s | 1.18x | 2.11 GiB |
| b64 BF16 | 16.2 s | 1.22x | 1.46 GiB |
| b64 FP16 + GradScaler | 14.2 s | 1.39x | 1.46 GiB |
| b256 FP32 (PyTorch defaults, as in the thesis) | 18.4 s | 1x | 8.38 GiB |
| b256 BF16 | 12.8 s | 1.44x | 5.77 GiB |

- **A100 vs GTX 1660, FP32, batch 64: 5.8x** (~115 s vs 19.7 s per epoch). A full fold at batch 256 FP32 is ~23 min.
- **Mixed precision gives only 1.2-1.4x in training, although matmuls alone are 14-18x faster.** Matmuls are a small part of the step, so speeding them up cannot move the total much (Amdahl's law). The rest is attention and memory-bound elementwise kernels.
- Peak memory at batch 64 is the same as on the GTX 1660 (2.11 GiB): same activations. Batch 256 FP32 needs 8.38 GiB, which is why it does not fit in 6 GB.
- Accuracy after 2 epochs is not meaningful at batch 256 (still at chance, only 90 steps per epoch); full-fold accuracy is checked in experiment 5.
- Nsight Systems is not available on the cluster, so the split between remaining FP32 work and CPU launch overhead is not measured here.

## Did the prediction hold?

Yes for training: 1.22x (BF16) and 1.39x (FP16) at batch 64, inside 1.2-1.5x. Batch 256 BF16 gave 1.44x, only slightly more than at batch 64. The microbenchmark was faster than predicted (14-18x instead of ~10x).

## Next

Precision is not the lever for this model; the many small memory-bound kernels are. `torch.compile` targets exactly those.
