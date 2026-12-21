# 9. Tiled Triton kernel for the temporal attention

## Idea

After experiment 8 the temporal attention (86 tokens, learnable bias) is the largest attention cost, ~23 ms of a ~140 ms step plus its matmuls. It runs on the math path, which writes the 86 × 86 matrix to memory and reads it back for the softmax, dropout, backward and bias gradient. The whole-matrix kernel from experiment 7 could not keep it on chip: padded to 128 × 128, a `tl.dot` operand needs more than sm_75's 64 KB of shared memory.

`tools/triton_short_attn.py` now has a tiled path for L > 64:

- 32 × 32 tiles, so 86 pads to 96 instead of 128 (80% of the padded matrix is used, against 45%);
- forward: one program per query tile, sequence and head, looping over the key tiles with an online softmax (running max and normaliser, as in FlashAttention); dropout scales the probabilities after the normaliser is computed, so the result equals softmax → dropout;
- backward: one program per (query tile, key tile) pair for a chunk of sequences. dq, dk and dv get one contribution per tile, added with atomics; the bias gradient is summed per program in registers, as before;
- the same counter-based dropout, so the backward regenerates the mask.

`--attn triton` uses the whole-matrix kernel for the spatial attention and the tiled kernel for the temporal attention.

## Prediction (written before measuring)

- Microbenchmark, temporal fwd + bwd: **10-15 ms** (math + compile: 17.5 ms). Padded, the temporal matrix has ~2.4x the elements of the spatial one, which the whole-matrix kernel handles in 6.5 ms; the atomics and online softmax add some cost.
- Epoch 2: **47-50 s** (experiment 8: 51.0 s).
- Peak memory ~1.95-2.05 GiB: no attention matrix is stored for either attention.
- Accuracy within noise (3 seeds, only if the epoch is faster).

## Commands

```bash
cd ~/projects/eeg-mi-thesis-code
R=~/projects/thesis-acceleration/results/09_triton_tiled
# Correctness against math (L = 23, 40, 86, with and without bias), dropout gradient check, fullgraph compile check
uv run python ~/projects/thesis-acceleration/tools/triton_short_attn.py > $R/correctness_test.txt
uv run python ~/projects/thesis-acceleration/tools/attn_bench.py --only math+compile,triton > $R/attn_bench.txt
# num_warps and sequences per program for the tiled kernels
uv run python ~/projects/thesis-acceleration/tools/sweep_tiled.py > $R/sweep_tiled.txt

# Compiled epoch under Nsight
TORCHINDUCTOR_COMPILE_THREADS=4 nsys profile -t cuda,nvtx,osrt,cudnn,cublas --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o ~/projects/thesis-acceleration/runs/compile_triton_b64_ep2_tiled \
  uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py --capture-epoch 2 --compile default --attn triton -- \
  --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --batch-size 64 --epochs 2 --tracking none
cd ~/projects/thesis-acceleration/runs
nsys stats -r nvtx_sum,cuda_gpu_kern_sum,cuda_api_sum -f csv -o compile_triton_b64_ep2_tiled compile_triton_b64_ep2_tiled.nsys-rep

# Accuracy: 20 epochs, compiled, seeds 0-2
cd ~/projects/eeg-mi-thesis-code
for s in 0 1 2; do TORCHINDUCTOR_COMPILE_THREADS=4 uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py --compile default --attn triton -- \
  --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --batch-size 64 --epochs 20 --seed $s --tracking none; done
```

Raw outputs: [`09_triton_tiled/`](09_triton_tiled/).

## Results

**First design: slower.** With one backward program per (query tile, key tile) pair, the temporal attention took 21.5 ms forward + backward against 18.4 ms for math + compile. The forward tied (6.0 vs 5.9 ms); the backward lost, because every row of dq, dk and dv received three atomic adds and every program reloaded q, k, v, dO and O. Tuning `num_warps` and sequences per program brought it to ~20 ms: launch settings were not the problem.

**Second design.** Each backward program owns one key tile and loops over the three query tiles, so dk and dv add up in registers and are stored once; only dq uses atomics. The bias gradient keeps one accumulator per query tile, which limits this path to L ≤ 96. Swept again (`sweep_tiled.txt`): forward best at 2 warps (5.7 ms), backward at 4 warps and one sequence per program (12.7 ms). With fewer warps or more sequences per program the three accumulators spill out of registers and the backward takes 33-60 ms. In isolation this is **parity** with math + compile: 18.4 against 17.5 ms forward + backward (`attn_bench.txt`), with 128 MiB peak memory against 637 MiB. Its error against float64 is 1.7e-05, higher than the other implementations (~3e-06) but well inside the 1e-4 test tolerance.

One training epoch, epoch 2, batch 64, compiled:

| | triton-math (exp. 8) | **triton** (spatial whole-matrix, temporal tiled) |
|---|---|---|
| train_epoch 2 (NVTX) | 51.0 s | **49.2 s** |
| per step | 0.142 s | **0.137 s** |
| total GPU kernel time | 52.7 s | 50.6 s |
| temporal attention | ~8.3 s softmax/dropout kernels + matmuls | 15.1 s (`_fwd_tiled_kernel` 5.0 s, `_bwd_tiled_kernel` 10.1 s) |
| cuBLAS matmuls | 19.2 s | 11.3 s |
| peak allocated | 2.37 GiB | **1.66 GiB** |

In the model the tiled kernel wins where the microbenchmark showed parity: the math path also pays for the bias-gradient reduction and for writing and reading the 86 × 86 matrices while other kernels share the memory bus. The epoch is inside the predicted 47-50 s, and **107.1 → 49.2 s is 2.18x** against the eager FP32 baseline. Peak memory drops 30%, because neither attention stores its matrix any more.

Per score, the library path is the more efficient one at this length: math + compile handles the 43.5M temporal scores at ~0.42 ns each, the whole-matrix kernel the 11.6M spatial scores at ~0.55 ns each. At 86 tokens cuBLAS and Inductor's fused softmax are already close to the memory limit; at 23 tokens they waste most of their work, which is where a custom kernel paid off most.

Accuracy, fold 1, 20 epochs, compiled, 3 seeds (`accuracy_20ep.csv`; the other rows from experiments 6 and 8):

| | best val acc | best val loss | test acc | test kappa |
|---|---|---|---|---|
| SDPA | 0.534 ± 0.026 | 1.175 ± 0.033 | 0.601 ± 0.042 | 0.468 ± 0.056 |
| math | 0.567 ± 0.031 | 1.146 ± 0.024 | 0.584 ± 0.021 | 0.445 ± 0.028 |
| triton-math | 0.557 ± 0.028 | 1.149 ± 0.025 | 0.591 ± 0.027 | 0.455 ± 0.036 |
| triton | 0.554 ± 0.036 | 1.155 ± 0.046 | 0.617 ± 0.028 | 0.490 ± 0.037 |

All within one standard deviation: no accuracy cost. Wall time of the 20-epoch run: ~1,100 s (triton-math ~1,140 s, SDPA ~1,710 s).

## Status

At this point `--attn triton` was the best measured setting on the GTX 1660: 2.18x faster per epoch than eager FP32 and 30% less memory than experiment 8.

## Next

The attention kernels now take ~20 s of the ~51 s of GPU time per epoch. The spatial kernel is the less efficient one per score; a CUDA kernel with one warp per sequence and one thread per query row avoids the 32 × 32 tile padding. Beyond attention, the QKV and output projections and the permutes around them could be fused into one kernel per sequence, leaving the weight-gradient sums to cuBLAS.
