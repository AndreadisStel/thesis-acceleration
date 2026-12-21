# 7. A Triton kernel for short attention: 2x faster in isolation, not yet end to end

*First integration of the kernel. Experiments 8 and 9 fix the two problems found here.*

## Idea

After experiment 6, attention still takes ~26 s per epoch: tiny batched matmuls with head dim 16 (16.5 s) and fused softmax/dropout kernels that read and write the full attention matrices (9.9 s). Both come from the matrices going through DRAM between separate kernels.

`tools/triton_short_attn.py` computes the whole attention for one sequence and head in a single kernel:

- one program per head and chunk of sequences;
- the full L × L matrix, padded to the next power of two (23 → 32, 86 → 128), stays in registers, so there is no tiling loop and no online softmax, and only the output and one log-sum-exp per row are written;
- the backward recomputes the matrix from q, k and the log-sum-exp;
- dropout uses Triton's counter-based RNG, so the backward regenerates the mask from (seed, position) instead of storing it;
- the bias gradient is summed per program in registers and added with one atomic per program.

A 23 × 23 matrix padded to 32 × 32 uses 52% of the block, against 13% of a 64 × 64 tile in the memory-efficient SDPA kernel.

## Correctness

`python tools/triton_short_attn.py` compares output and all gradients with the math path, and checks the dropout gradient against finite differences ([`correctness_test.txt`](07_triton_kernel/correctness_test.txt)):

- L = 23, no bias: max error 4.8e-07;
- L = 86, with bias: max error 1.1e-06;
- dropout gradient: autograd −0.0387 vs finite difference −0.0386 (L = 23), 0.1267 vs 0.1268 (L = 86).

For L = 86 the matrix is 128 × 128 FP32. As a `tl.dot` operand it needed ~72 KB of shared memory, and sm_75 allows 64 KB per block. In that case the products with the matrix are computed one head-dim column at a time instead (multiply, then row or column sum).

## Commands

```bash
cd ~/projects/eeg-mi-thesis-code
uv run python ~/projects/thesis-acceleration/tools/triton_short_attn.py
uv run python ~/projects/thesis-acceleration/tools/attn_bench.py --only sdpa,math,math+compile,triton

mkdir -p ~/projects/thesis-acceleration/runs
TORCHINDUCTOR_COMPILE_THREADS=4 nsys profile -t cuda,nvtx,osrt,cudnn,cublas --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o ~/projects/thesis-acceleration/runs/compile_triton_b64_ep2 \
  uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py --capture-epoch 2 --compile default --attn triton-spatial -- \
  --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --batch-size 64 --epochs 2 --tracking none
```

Raw outputs: [`07_triton_kernel/`](07_triton_kernel/).

## Results

Attention only, forward + backward, ms:

| | SDPA | math | math + compile | Triton |
|---|---|---|---|---|
| spatial, 23 tokens | 26.6 | 15.9 | 13.9 | **6.5** |
| temporal, 86 tokens + bias | 41.8 | 27.7 | **17.5** | 67.0 |

For 23 tokens the kernel is 2.1x faster than math + compile and uses 127 MiB instead of 197 MiB. For 86 tokens the column-at-a-time fallback is the slowest option.

So the end-to-end test uses the kernel for the spatial attention only (`--attn triton-spatial`); temporal attention stays on SDPA. Compiled, epoch 2:

| | compiled SDPA (exp. 4) | compiled math (exp. 6) | compiled triton-spatial |
|---|---|---|---|
| train_epoch 2 (NVTX) | 78.4 s | **57.6 s** | 73.3 s |
| per step | 0.218 s | **0.160 s** | 0.204 s |
| attention kernels | 48.8 s | ~26.4 s | 34.8 s |
| peak allocated | 1.94 GiB | 2.45 GiB | 1.97 GiB |

The spatial kernel itself takes 4.9 s per epoch (forward 1.9 s, backward 3.1 s). Two things cancel the gain:

1. **Temporal attention on SDPA:** 29.9 s, against ~17.5 ms per call with math + compile.
2. **Graph breaks:** the kernel is opaque to `torch.compile`, so the model is compiled as at least 8 separate graphs around the attention calls. Elementwise kernels that were fused before now run unfused, ~9.9 s per epoch.

## Status

The kernel is correct and fast for the 23-token case; the way it is integrated loses that gain. At this point `--attn math` remained the best measured setting.

## Next

1. Register the kernel as a PyTorch custom op (`torch.library.triton_op`) so `torch.compile` keeps one graph, and combine Triton for spatial with math + compile for temporal.
2. For 86 tokens, split the matrix into 32-wide blocks (padding to 96 instead of 128), so `tl.dot` fits in shared memory again; this needs an online softmax across the blocks.
