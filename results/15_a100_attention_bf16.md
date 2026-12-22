# 15. Attention in BF16 on an A100

## Idea

With loader workers (experiment 13) a BF16 step at batch 256 is limited by the GPU, and in the Nsight Systems capture of the sdpa run attention takes ~57% of the kernel time: ~34% in FlashAttention for the spatial attention (23 tokens, head dim padded from 16 to 32) and ~21% in the memory-efficient kernels for the temporal attention. This job tries the other attention paths in BF16.

The Triton and CUDA kernels are FP32 only. Under autocast `tools/attention_patch.py` now casts their inputs to FP32 and the output back, so they can run inside the BF16 model at the cost of the casts and of twice the attention traffic. New modes: `math-spatial` (math for spatial, sdpa for temporal) and `packed-math` (packed CUDA kernel for spatial, math for temporal).

`cluster/a100_attention_bf16.sbatch`, fold 1, batch 256, compiled, 2 loader workers:

- Part A: BF16 with sdpa, math-spatial, math, packed-math and packed; FP32 packed; TF32 matmul with math and packed-math. Epoch 3 of 3.
  BF16 math also at batch 64, 128 and 512.
- Part B: measured limits of the GPU (`tools/gpu_limits.py`: read bandwidth against buffer size, matmul rates, launch cost); warps per block of the CUDA kernel (`tools/sweep_cuda.py`); attention, layer and launch-parameter benchmarks in FP32, and the tiled Triton kernel with acq_rel against relaxed atomics.
- Part C: 2 concurrent runs time-sliced, then 2 and 4 with MPS, BF16 math.
- Part D: Nsight Systems capture of epoch 2, BF16 math and packed-math.

## Prediction (written before measuring)

- BF16 sdpa ~7.7 s, as in experiment 13; math **6.0-6.6 s**; math-spatial in between.
- packed-math is the fastest: **5.0-6.0 s**. The CUDA kernel in FP32 still beats FlashAttention at 23 tokens.
- packed (Triton FP32 temporal) is slower than packed-math, because math uses BF16 tensor cores and Triton does not.
- Relaxed atomics speed up the tiled backward by 1.2-1.7x here (1.69x on the GTX 1660).
- Batched products of the attention's shape reach under 10% of the BF16 peak: one 23 x 23 score matrix does ~7 FLOPs per byte it moves in BF16, and 312 TFLOPS at 1,555 GB/s needs ~200.
- Read bandwidth drops once the buffer no longer fits the L2 cache (40 MB here, 1.5 MB on the GTX 1660).
- The CUDA backward fits ~4 warps per scheduler instead of 2 (registers, not shared memory, become the limit), so warps per block matter less than on the GTX 1660.
- Batch 64 is slower per epoch than 256 (four times the kernel launches); 512 gains under 10%.
- MPS: 2 runs give 1.15-1.4x the throughput of one, against ~1.0-1.1x time-sliced.

## Command

```bash
cd ~/thesis-acceleration
git switch a100-attention && git pull
sbatch cluster/a100_attention_bf16.sbatch
```

## Results

To be filled in after the job.
