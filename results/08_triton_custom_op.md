# 8. Triton kernel as a custom op, combined with the math path

## Idea

Experiment 7 showed the Triton kernel is 2.1x faster than math + compile for the 23-token spatial attention, but end to end it lost: temporal attention stayed on SDPA, and the kernel was opaque to `torch.compile`, which split the model into at least 8 graphs and lost fusion around attention.

Two changes:

1. The kernel's forward and backward are registered with `torch.library.triton_op`, with the autograd formula attached via `register_autograd`. `torch.compile` now traces through the op, so the model stays one graph. The dropout seed is drawn as a device tensor instead of a Python int, so drawing it needs no host sync inside the graph.
2. `--attn triton-math`: Triton for the spatial attention, math + compile for the temporal attention, the best measured option for each.

## Prediction (written before measuring)

- One compiled training graph (no graph breaks), and the unfused elementwise time from experiment 7 (~9.9 s) gone.
- Spatial attention kernels ~5 s per epoch, as in experiment 7; temporal attention as in experiment 6.
- Epoch 2: **52-56 s** (math: 57.6 s), step ~0.145-0.155 s. The ceiling from the microbenchmark is ~15 ms per step.
- Peak memory between the triton-spatial and math runs, ~2.2-2.3 GiB: spatial no longer stores the attention matrix.
- Accuracy over 3 seeds within noise of experiment 6.

## Commands

```bash
cd ~/projects/eeg-mi-thesis-code
# Correctness against math, dropout gradient check, and a fullgraph compile check
uv run python ~/projects/thesis-acceleration/tools/triton_short_attn.py

# Compiled epoch under Nsight
mkdir -p ~/projects/thesis-acceleration/runs
TORCHINDUCTOR_COMPILE_THREADS=4 nsys profile -t cuda,nvtx,osrt,cudnn,cublas --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o ~/projects/thesis-acceleration/runs/compile_triton_math_b64_ep2 \
  uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py --capture-epoch 2 --compile default --attn triton-math -- \
  --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --batch-size 64 --epochs 2 --tracking none
cd ~/projects/thesis-acceleration/runs
nsys stats -r nvtx_sum,cuda_gpu_kern_sum,cuda_api_sum -f csv -o compile_triton_math_b64_ep2 compile_triton_math_b64_ep2.nsys-rep

# Accuracy: 20 epochs, compiled, seeds 0-2
cd ~/projects/eeg-mi-thesis-code
for s in 0 1 2; do TORCHINDUCTOR_COMPILE_THREADS=4 uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py --compile default --attn triton-math -- \
  --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --batch-size 64 --epochs 20 --seed $s --tracking none; done
```

Raw outputs: [`08_triton_custom_op/`](08_triton_custom_op/) (correctness test, Nsight CSVs, accuracy per seed).

## Results

The kernel matches the math path to 7.2e-07 with and without the bias, the dropout gradients agree with finite differences, and `torch.compile(fullgraph=True)` traces through it (`correctness_test.txt`).

One training epoch, epoch 2, batch 64, compiled:

| | compiled math (exp. 6) | triton-spatial (exp. 7) | **triton-math** |
|---|---|---|---|
| train_epoch 2 (NVTX) | 57.6 s | 73.3 s | **51.0 s** |
| per step | 0.160 s | 0.204 s | **0.142 s** |
| total GPU kernel time | 60.1 s | 74.6 s | 52.7 s |
| cuBLAS matmuls | 28.3 s | 41.4 s | 19.2 s |
| spatial attention kernels | in the matmuls + softmax | 4.9 s | 4.9 s |
| peak allocated | 2.45 GiB | 1.97 GiB | 2.37 GiB |

The epoch is faster than predicted (51.0 s against 52-56 s), and **107.1 → 51.0 s is 2.10x** against the eager FP32 baseline. The saving comes from the spatial attention leaving cuBLAS (matmuls 28.3 → 19.2 s) while the fused kernels around it stay fused, so the model is one graph again. Peak memory is a little above the prediction: the temporal math path still stores its 86 × 86 matrices.

Per step on the GPU (~140 ms, ~275 kernels): matmuls ~53 ms, fused pointwise ~31 ms, temporal softmax/dropout ~23 ms, reductions (LayerNorm, bias and weight gradients) ~21 ms, the spatial Triton kernels ~14 ms, convolutions ~4 ms. The GPU stays busy; the CPU waits in `cudaStreamSynchronize` for 98% of its CUDA API time.

Accuracy, fold 1, 20 epochs, compiled, 3 seeds (`accuracy_20ep.csv`; SDPA and math from experiment 6):

| | best val acc | best val loss | test acc | test kappa |
|---|---|---|---|---|
| SDPA | 0.534 ± 0.026 | 1.175 ± 0.033 | 0.601 ± 0.042 | 0.468 ± 0.056 |
| math | 0.567 ± 0.031 | 1.146 ± 0.024 | 0.584 ± 0.021 | 0.445 ± 0.028 |
| triton-math | 0.557 ± 0.028 | 1.149 ± 0.025 | 0.591 ± 0.027 | 0.455 ± 0.036 |

All within one standard deviation: no accuracy cost. Wall time of the 20-epoch run: ~1,140 s (math ~1,280 s, SDPA ~1,710 s).

## Status

At this point `--attn triton-math` was the best measured setting on the GTX 1660.

## Next

The temporal attention is now the largest attention cost (~23 ms per step, plus its matmuls), and it is memory-bound: the math path writes the 86 × 86 matrix to memory and reads it back several times. A tiled Triton kernel (32-wide blocks, 86 padded to 96, online softmax) would keep it on chip. Expected gain ~10-12% per epoch; the learnable bias gradient needs a sum across all sequences.
