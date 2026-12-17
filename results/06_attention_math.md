# 6. Attention as plain matmul + softmax: 1.86x in total, no accuracy cost

## Idea

After `torch.compile`, attention is 60% of GPU time and compile does not touch it. On sm_75, `scaled_dot_product_attention` runs the memory-efficient CUTLASS kernel (Flash attention needs sm_80+). That kernel is built for long sequences: it works on 64 × 64 tiles and never stores the L × L attention matrix. Here the sequences are short:

- spatial: 5,504 sequences of 23 tokens, so a 23 × 23 matrix fills 13% of a tile;
- temporal: 1,472 sequences of 86 tokens with a learnable bias, padded to 2 × 2 tiles, 45% used.

With L ≤ 86 and head dim 16 the full attention matrices are only tens of MB, so writing them out may be cheaper than the padded tiles. The math path does exactly that: `matmul → softmax → dropout → matmul`. Under `torch.compile`, the scale, bias, softmax and dropout fuse into one generated kernel per direction, and the two matmuls go to cuBLAS. (Inductor can rewrite this pattern back into SDPA, but for FP32 on CUDA only when TF32 is allowed, which it is not on this card.)

`tools/attention_patch.py` replaces the model's attention module forward at runtime (`--attn math`); the thesis code is unchanged.

## Prediction (written before measuring)

- Attention forward + backward: spatial ~25 → 5-8 ms, temporal ~40 → 15-25 ms.
- Compiled step: 0.218 → 0.14-0.17 s.
- Memory: about +1 GiB for the stored attention probabilities and dropout masks.

## Commands

```bash
cd ~/projects/eeg-mi-thesis-code
# Attention alone, exact training shapes
uv run python ~/projects/thesis-acceleration/tools/attn_bench.py

# Compiled epoch with the math path, under Nsight
mkdir -p ~/projects/thesis-acceleration/runs
TORCHINDUCTOR_COMPILE_THREADS=4 nsys profile -t cuda,nvtx,osrt,cudnn,cublas --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o ~/projects/thesis-acceleration/runs/compile_math_b64_ep2 \
  uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py --capture-epoch 2 --compile default --attn math -- \
  --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --batch-size 64 --epochs 2 --tracking none

# Accuracy: 20 epochs, compiled, seeds 0-2, for --attn sdpa and --attn math
TORCHINDUCTOR_COMPILE_THREADS=4 uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py --compile default --attn math -- \
  --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --batch-size 64 --epochs 20 --seed 0 --tracking none
```

Raw outputs: [`06_attention_math/`](06_attention_math/) (benchmark output, Nsight CSVs, accuracy per seed).

## Results

Attention only, forward + backward, ms (`attn_bench.txt`):

| | SDPA (memory-efficient) | SDPA forced to MATH | math | math + compile |
|---|---|---|---|---|
| spatial, 23 tokens | 26.4 | 18.2 | 15.8 | **13.9** |
| temporal, 86 tokens + bias | 41.7 | 33.0 | 27.5 | **17.6** |

Flash and cuDNN attention are not available on sm_75. Errors against a float64 reference are ~1e-6 for every implementation.

One training epoch, epoch 2, batch 64:

| | compiled SDPA (exp. 4) | compiled math |
|---|---|---|
| train_epoch 2 (NVTX) | 78.4 s | **57.6 s** |
| per step | 0.218 s | **0.160 s** |
| total GPU kernel time | 80.7 s | 60.1 s |
| attention | 48.8 s | ~26.4 s |
| peak allocated | 1.94 GiB | 2.45 GiB |

The attention time is now two batched cuBLAS matmuls per direction (16.5 s together) plus the fused softmax/dropout kernels (9.9 s).

Against the eager baseline (107.1 s, experiment 1) the chain is **107.1 → 78.4 → 57.6 s, 1.86x in total**. Without compile, the math path alone gives 101.5 s per epoch (~1.13x) at 2.84 GiB.

Accuracy, fold 1, 20 epochs, compiled, 3 seeds (`accuracy_20ep.csv`):

| | best val acc | best val loss | test acc | test kappa |
|---|---|---|---|---|
| SDPA | 0.534 ± 0.026 | 1.176 ± 0.034 | 0.601 ± 0.042 | 0.468 ± 0.056 |
| math | 0.567 ± 0.031 | 1.146 ± 0.025 | 0.584 ± 0.021 | 0.445 ± 0.028 |

Every metric is within one standard deviation; validation is slightly better with math. The maths is the same up to float rounding; only the dropout random numbers differ. Wall time of the 20-epoch run: ~1,280 s vs ~1,710 s.

Batch 128 with compiled math ran out of memory in epoch 2 (4.74 GiB after epoch 1), so batch 64 stays the setting on this card.

## Did the prediction hold?

| | predicted | measured |
|---|---|---|
| spatial fwd+bwd | 5-8 ms | 13.9 ms (too optimistic) |
| temporal fwd+bwd | 15-25 ms | 17.6 ms |
| compiled step | 0.14-0.17 s | 0.160 s |
| extra memory | ~+1 GiB | +0.5 GiB |

The end-to-end prediction held; the spatial estimate did not. At 23 tokens, the batched matmuls with head dim 16 are themselves inefficient, so the math path removes the padding waste but not the small-matmul overhead.

## Next

The remaining 26 s of attention is mostly tiny batched matmuls plus writing the matrices to memory. A kernel that keeps each whole 23 × 23 or 86 × 86 matrix on chip would avoid both.
