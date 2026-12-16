# 1. FP32 baseline: where does the training time go?

## Starting point

Epoch time does not depend on batch size, and batch 256 (the thesis protocol default) does not fit in 6 GB:

| Batch | s/epoch (median, epochs 2+) | windows/s | Notes |
|---|---|---|---|
| 32 | 115.0 | ~200 | GPU-Util 99%, ~80 W of 130 W |
| 64 | 114.2 | ~202 | peak allocated 2.11 GiB |
| 128 | 115.6 | ~199 | 5,188 MiB in nvidia-smi |
| 256 | - | - | CUDA out of memory |

Epoch times include validation and were read from the MLflow store with `tools/epoch_times.py`. A full fold (75 epochs) takes ~2.4 h on this card.

Same work per epoch, GPU always busy: the limit looks like the GPU itself, not per-batch overhead (Python, kernel launches, data loading). The profile below checks this.

## Prediction (written before measuring)

Shapes per training step at batch 64:

- Front end: Conv1d (32 filters of length 63) on [64·22, 1, 750], then BatchNorm/ELU/pool, giving 86 time steps.
- Tokens: (22 electrodes + 1 CLS row) × 86 time steps, d_model = 64, 4 heads of 16 dims, 2 blocks.
- Spatial attention: 64·86 = 5,504 sequences of 23 tokens, no bias.
- Temporal attention: 64·23 = 1,472 sequences of 86 tokens, with a learnable float bias [4, 86, 86] as `attn_mask` and attention dropout 0.25.

Expected:

1. Attention (SDPA) on top, using the memory-efficient CUTLASS kernels: Flash attention needs sm_80+ and does not take a float mask.
2. Elementwise and normalisation kernels (LayerNorm, GELU, dropout, residual adds, layout copies) at 30-50%. With d_model = 64 they move bytes and do little arithmetic, so they are memory-bound.
3. GEMMs for the Linear layers: many but thin (K = 64 or 128).
4. Convolution front end under 15%, optimizer and loss under 2%.
5. Small gaps between kernels: the CPU should not leave the GPU idle.

## Command

```bash
mkdir -p ~/projects/thesis-acceleration/runs
cd ~/projects/eeg-mi-thesis-code
nsys profile -t cuda,nvtx,osrt,cudnn,cublas --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o ~/projects/thesis-acceleration/runs/fp32_b64_ep2 \
  uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py --capture-epoch 2 -- \
  --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --batch-size 64 --epochs 2 --tracking none
cd ~/projects/thesis-acceleration/runs
nsys stats -r nvtx_sum,cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum -f csv \
  -o fp32_b64_ep2 fp32_b64_ep2.nsys-rep
```

`--capture-epoch 2` records only epoch 2 (training + validation), so warm-up is excluded. Training inside the capture took 107.1 s against ~106 s without the profiler, so tracing overhead is small. The CSV summaries are in [`01_fp32_baseline/`](01_fp32_baseline/).

## Results

**The GPU is the bottleneck.** It is busy 99.0% of the 112 s capture (median gap between kernels 0.5 µs). The CPU spends 99% of its CUDA API time in `cudaStreamSynchronize`, waiting for the GPU. It needs ~14 ms to launch a step that the GPU needs ~297 ms to run, so the per-step `.item()` syncs cost almost nothing.

NVTX ranges, epoch 2:

| Range | Total | Per call |
|---|---|---|
| train_epoch (360 steps) | 107.1 s | 297 ms per step |
| validation (72 batches) | 4.9 s | |
| forward (CPU side, launch only) | 1.3 s | 3.7 ms |
| backward (CPU side, launch only) | 3.2 s | 8.8 ms |
| optimizer_step (CPU side) | 0.38 s | 1.0 ms |

GPU kernel time by family (110.8 s, 145,872 launches):

| Family | Share | Notes |
|---|---|---|
| Attention backward (CUTLASS memory-efficient, FP32, dropout) | 33.9% | temporal 21.2%, spatial 12.7% |
| Attention forward | 10.2% | temporal 5.6%, spatial 4.6% |
| Elementwise, copies, LayerNorm, dropout, reductions | ~37% | adds 8.7%, layout copies 4.4%, LayerNorm 6.6%, dropout ~3% |
| GEMM (cuBLAS sgemm) | ~10% | thin matrices |
| Convolution / pooling front end | ~3% | |

Memory at batch 64: peak allocated 2.11 GiB, reserved 2.72 GiB, ~33 MB per sample. Batch 256 would need ~8.4 GiB, which explains the OOM. Activations dominate; the parameters with AdamW state are ~2 MB.

## Did the prediction hold?

- Attention on top with the memory-efficient kernels: **yes**, but the backward is larger than expected, a third of all GPU time.
- Elementwise/LayerNorm/copies at 30-50%: **yes**, ~37%.
- Thin GEMMs, small convolution and optimizer shares, no gaps: **yes**.
- **Surprise:** spatial attention over only 23 tokens costs 17% of GPU time. The kernel works on 64 × 64 tiles, so a 23 × 23 attention matrix fills ~13% of each tile; most of the work is padding.

## Next

1. FP16 autocast: half the bytes for the memory-bound kernels, and FP16 attention kernels exist for sm_75.
2. `torch.compile`: fuse the elementwise chain (~37%).
3. Attention for short sequences: plain matmul + softmax against the tiled kernel.
4. Removing `.item()` syncs: skipped, worth at most ~1%.
