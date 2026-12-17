# 4. torch.compile on the GTX 1660: 1.37x

## Idea

In the baseline, ~37% of GPU time went to small memory-bound kernels: adds, LayerNorm, GELU, dropout, layout copies. Each one reads its inputs from GPU memory and writes its output back, doing very little arithmetic in between. `torch.compile` captures the model as a graph and **fuses** chains of such operations into one generated Triton kernel that reads once and writes once: the same arithmetic with fewer bytes moved and fewer kernel launches.

Only `model.forward` is compiled (the backward graph is derived from it), with `mode="default"` and `dynamic=False`: every batch at batch size 64 is full, so there is one graph for training and one for evaluation. The thesis code and checkpoint format stay unchanged.

## Prediction (written before measuring)

Compile fuses the elementwise chain but calls the same attention kernels and cuBLAS GEMMs.

- Elementwise / LayerNorm / dropout / copies, ~110 ms per step: ~2x faster, saves 50-60 ms.
- Attention (~130 ms) and GEMMs (~30 ms): unchanged.
- Step: ~297 ms → ~235-250 ms, **about 1.2-1.25x**. Kernel launches per step from ~405 to ~150-250.
- Epoch 1 longer by the compile time. Peak memory similar or slightly lower.

## Command

```bash
mkdir -p ~/projects/thesis-acceleration/runs
cd ~/projects/eeg-mi-thesis-code
TORCHINDUCTOR_COMPILE_THREADS=4 nsys profile -t cuda,nvtx,osrt,cudnn,cublas --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o ~/projects/thesis-acceleration/runs/compile_b64_ep2 \
  uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py --capture-epoch 2 --compile default -- \
  --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --batch-size 64 --epochs 2 --tracking none
cd ~/projects/thesis-acceleration/runs
nsys stats -r nvtx_sum,cuda_gpu_kern_sum,cuda_api_sum -f csv -o compile_b64_ep2 compile_b64_ep2.nsys-rep
```

`TORCHINDUCTOR_COMPILE_THREADS=4` limits the number of parallel kernel-compile workers. With the default (one per CPU thread), compilation filled the 16 GB of host RAM. It changes compile time and memory only, not the generated kernels.

CSV summaries: [`04_compile/`](04_compile/).

## Results

| | eager FP32 | compiled FP32 | change |
|---|---|---|---|
| train_epoch 2 (NVTX) | 107.1 s | 78.4 s | **1.37x** |
| per step (360 steps) | 0.298 s | 0.218 s | |
| validation | 4.86 s | 3.46 s | 1.41x |
| total GPU kernel time | 110.8 s | 80.7 s | −30.1 s |
| kernel launches | 145,872 | 91,944 | −37% |
| attention forward + backward | 48.8 s (44%) | 48.8 s (60%) | **unchanged** |
| everything else | 62.0 s | 31.9 s | **1.94x** |
| peak allocated | 2.11 GiB | 1.94 GiB | |

- The whole gain comes from the non-attention kernels. Elementwise, LayerNorm, copies and fills are fused into generated kernels such as `triton_poi_fused_gelu_gelu_backward_native_dropout_backward_view_6`. That part became ~2x faster.
- Attention is untouched: Inductor calls the same memory-efficient attention kernels as eager mode. It is now **60%** of GPU time, the backward alone 46.5%.
- Still GPU-bound: 99% of CPU-side CUDA API time is spent waiting for the GPU.
- Compilation: ~54 s extra in epoch 1. No graph breaks. One expected recompile at the first validation batch, because validation runs under `torch.no_grad`.
- Dropout random numbers come from Inductor's generator, so results are not bit-identical to eager. Accuracy is checked on a full fold in experiment 5.

## Did the prediction hold?

Better than predicted: 1.37x against 1.2-1.25x. The step time (0.218 s) and the split (non-attention ~2x faster, attention unchanged) matched; the fused kernels saved more than the ~50-60 ms estimated.

## Next

Amdahl's law: with attention at 60%, even making every other kernel free would give at most 1 / 0.6 ≈ 1.67x more. The next gain has to come from attention, and mostly from its backward. The baseline profile already pointed at a cause: the spatial attention runs on 23-token sequences inside 64 × 64 tiles.
