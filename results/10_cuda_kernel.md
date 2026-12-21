# 10. A CUDA kernel for the spatial attention

## Idea

After experiment 9 the spatial attention (23 tokens, no bias) runs on the whole-matrix Triton kernel: 2.2 ms forward, 6.6 ms forward + backward per call. Per score it is less efficient than the library path is for 86 tokens. Triton works on 2D tiles, so the 23 × 23 matrix becomes a 32 × 32 tile (52% used), and `tl.dot` with head dim 16 is a very small matrix product.

`tools/cuda_short_attn.py` writes the same computation in CUDA C with a layout that fits 23 tokens:

- one warp (32 threads) per sequence and head, one thread per query row: 23 of 32 threads busy, no padded tile;
- K and V of the sequence in shared memory; each thread computes its 23 scores, softmax and output row in registers, with plain fused multiply-adds (no matrix instructions on this GPU anyway);
- backward in two passes over the same shared memory: thread = query row for dq, then thread = key row for dk and dv. Each thread owns its output row, so no atomics or cross-thread sums;
- dropout from a counter-based hash of (seed, position), regenerated in the backward;
- compiled at first use with NVRTC through `torch.cuda._compile_kernel` (no CUDA toolkit needed) and registered with `torch.library.custom_op`, so `torch.compile` keeps one graph.

`--attn cuda` uses it for the spatial attention and the tiled Triton kernel from experiment 9 for the temporal attention.

## Prediction (written before measuring)

- Microbenchmark, spatial: forward **1.0-2.0 ms** (Triton 2.2), forward + backward **3.5-6 ms** (Triton 6.6). The forward is close to the cost of reading q, k, v once; the backward reads five and writes three [N, H, 23, 16] tensors. Shared memory per warp (6.4 KB in the backward) limits how many warps fit on an SM, which may cost latency hiding.
- Epoch 2: **47.5-48.5 s** (experiment 9: 49.2 s). The spatial attention is ~4.9 s per epoch, so even a 2x faster kernel saves only ~2.5 s.
- Peak memory unchanged (~1.66 GiB). Accuracy within noise.

## Commands

```bash
cd ~/projects/eeg-mi-thesis-code
R=~/projects/thesis-acceleration/results/10_cuda_kernel
mkdir -p $R
# Correctness against math (L = 23, 32, 7; non-contiguous q, k, v), dropout checks, fullgraph compile check
uv run python ~/projects/thesis-acceleration/tools/cuda_short_attn.py > $R/correctness_test.txt
uv run python ~/projects/thesis-acceleration/tools/attn_bench.py --only math+compile,triton,cuda > $R/attn_bench.txt
# Second version (cooperative copies): contiguous q, k, v, and strided views of one qkv tensor as in the model
uv run python ~/projects/thesis-acceleration/tools/attn_bench.py --only triton,cuda --layout contiguous > $R/attn_bench_coalesced.txt
uv run python ~/projects/thesis-acceleration/tools/attn_bench.py --only triton,cuda --layout model > $R/attn_bench_coalesced_model_layout.txt

# Compiled epoch under Nsight
TORCHINDUCTOR_COMPILE_THREADS=4 nsys profile -t cuda,nvtx,osrt,cudnn,cublas --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o ~/projects/thesis-acceleration/runs/compile_cuda_b64_ep2_coalesced \
  uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py --capture-epoch 2 --compile default --attn cuda -- \
  --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --batch-size 64 --epochs 2 --tracking none

# Accuracy: 20 epochs, compiled, seeds 0-2
for s in 0 1 2; do TORCHINDUCTOR_COMPILE_THREADS=4 uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py --compile default --attn cuda -- \
  --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --batch-size 64 --epochs 20 --seed $s --tracking none; done
```

Raw outputs: [`10_cuda_kernel/`](10_cuda_kernel/).

## Results

**First version: faster in isolation, not in the model.** Each thread loaded its own q, k, v rows straight from global memory. With contiguous inputs the microbenchmark beat Triton (forward + backward 5.05 against 6.35 ms), but one compiled epoch took 48.9 s against 49.2 s: in the model the backward took 4.0 ms per call instead of ~2.9 ms. In the model q, k and v are strided views of one projection output, so a head's consecutive rows are 768 bytes apart, and 23 lanes reading 23 different rows touch 23 memory segments per load instruction. Benchmarking with that layout (`--layout model`) reproduced it: CUDA 5.04 → 6.07 ms, Triton, which already loads tiles cooperatively, 6.27 → 6.34 ms.

**Second version: cooperative copies.** The warp copies each [L, 16] tile through shared memory, lane *i* taking element *i* of the flattened tile, so one instruction reads two whole 64-byte rows whatever the row stride; results are written back the same way. Spatial attention, forward / forward + backward (first version `attn_bench.txt`; second `attn_bench_coalesced.txt`, `attn_bench_coalesced_model_layout.txt`):

| | contiguous | model layout |
|---|---|---|
| Triton whole-matrix | 2.17 / 6.30 ms | 2.18 / 6.37 ms |
| CUDA, first version | 1.95 / 5.05 ms | – / 6.07 ms |
| **CUDA, cooperative** | 2.22 / **4.91** ms | 2.28 / **4.98** ms |

The layout no longer matters, and forward + backward is 22% faster than Triton in the model's layout. The prediction (4.0-4.5 ms) was optimistic; the forward is slightly slower than the first version because it now stages q in shared memory as well.

One training epoch, epoch 2, batch 64, compiled (Nsight CSVs of the second version in the raw folder):

| | triton (exp. 9) | cuda, first version | **cuda, cooperative** |
|---|---|---|---|
| train_epoch 2 (NVTX) | 49.2 s | 48.9 s | **48.4 s** |
| total GPU kernel time | 50.6 s | 50.6 s | 50.0 s |
| spatial attention (fwd + bwd kernels) | ~4.9 s | 4.6 s | 3.7 s |
| `attn_fwd` / `attn_bwd` per call | – | 2.00 / 4.00 ms | 1.85 / 2.99 ms |
| peak allocated | 1.66 GiB | 1.66 GiB | 1.66 GiB |

In the model the backward now matches the microbenchmark. **107.1 → 48.4 s is 2.21x** against the eager FP32 baseline. The epoch gain is small because the spatial attention was already under 10% of a step; the tiled temporal backward (`_bwd_tiled_kernel`, 10.4 s) is now the largest single kernel.

Per call the cooperative backward moves ~259 MB (reads q, k, v, dO, O; writes dq, dk, dv) at ~87 GB/s, 45% of the card's 192 GB/s, and runs ~2.6 GFLOP at ~0.9 TFLOPS: below both the memory and the compute limit. Shared memory allows 8 resident warps per SM in the backward, so latency is the likely limit; this is unverified (needs Nsight Compute).

Accuracy, fold 1, 20 epochs, compiled, 3 seeds (`accuracy_20ep.csv`; other rows from experiments 6, 8 and 9):

| | best val acc | best val loss | test acc | test kappa |
|---|---|---|---|---|
| SDPA | 0.534 ± 0.026 | 1.175 ± 0.033 | 0.601 ± 0.042 | 0.468 ± 0.056 |
| math | 0.567 ± 0.031 | 1.146 ± 0.024 | 0.584 ± 0.021 | 0.445 ± 0.028 |
| triton-math | 0.557 ± 0.028 | 1.149 ± 0.025 | 0.591 ± 0.027 | 0.455 ± 0.036 |
| triton | 0.554 ± 0.036 | 1.155 ± 0.046 | 0.617 ± 0.028 | 0.490 ± 0.037 |
| cuda | 0.546 ± 0.021 | 1.168 ± 0.017 | 0.584 ± 0.011 | 0.445 ± 0.015 |

All within one standard deviation of each other: no accuracy cost. Wall time of the 20-epoch run: ~1,080 s.

## Status

At this point `--attn cuda` (CUDA spatial, tiled Triton temporal) was the best measured setting on the GTX 1660: 48.4 s per epoch, 2.21x faster than eager FP32, 1.66 GiB peak.

## Next

The tiled temporal kernel also slows down with the model's layout (bench 18.5 → 20.2 ms forward + backward, almost all in the backward); copying q, k, v to contiguous tensors first, or emitting the projection in that layout, would likely recover most of it. Larger lever: fuse the QKV projection, attention and output projection per sequence, leaving the weight-gradient sums to cuBLAS.
