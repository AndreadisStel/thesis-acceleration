# thesis-acceleration

Speeding up the training of my diploma-thesis model ([eeg-mi-thesis-code](https://github.com/AndreadisStel/eeg-mi-thesis-code)), a spatial-temporal transformer for EEG motor-imagery decoding, one measured change at a time. Every step has a prediction written before measuring, an Nsight Systems profile, and an accuracy check, so a speedup never costs results.

**GTX 1660 (6 GB, no Tensor Cores): 107.1 s → 46.6 s per epoch, 2.30x faster, 21% less memory, accuracy unchanged.**
On an A100: BF16 + `torch.compile` trains a full fold in ~11.5 min instead of ~23. For scale, the optimised GTX 1660 epoch (~49 s with validation) is 2.5x the A100's with the original code (19.7 s).

## The problem

The model (115K parameters) alternates attention across 23 EEG channels ("spatial", 5,504 sequences of 23 tokens per batch) and across 86 time steps ("temporal", 1,472 sequences of 86 tokens with a learnable position bias). Leave-one-subject-out evaluation means many full trainings, and one fold took ~144 min on the desktop GPU.

The first profile showed a GPU busy 99% of the time, with 44% of it in attention and ~37% in small memory-bound kernels. The library attention kernels work on 64 × 64 tiles, so a 23 × 23 attention matrix uses ~13% of each tile.

## Results

GTX 1660, fold 1, batch 64, FP32, epoch 2 measured with Nsight Systems:

| # | Change | Epoch 2 | vs eager | Peak memory | Write-up |
|---|---|---|---|---|---|
| 1 | Baseline, eager PyTorch (SDPA attention) | 107.1 s | 1x | 2.11 GiB | [01](results/01_fp32_baseline.md) |
| 2 | FP16 autocast | 180.1 s | **0.59x** | 1.46 GiB | [02](results/02_fp16.md) |
| 4 | `torch.compile` | 78.4 s | 1.37x | 1.94 GiB | [04](results/04_compile.md) |
| 6 | Attention as matmul + softmax, compiled | 57.6 s | 1.86x | 2.45 GiB | [06](results/06_attention_math.md) |
| 7 | Triton kernel for spatial attention, as a plain function | 73.3 s | 1.46x | 1.97 GiB | [07](results/07_triton_kernel.md) |
| 8 | Same kernel as a custom op (one compiled graph) | 51.0 s | 2.10x | 2.37 GiB | [08](results/08_triton_custom_op.md) |
| 9 | Tiled Triton kernel for temporal attention | 49.2 s | 2.18x | 1.66 GiB | [09](results/09_triton_tiled.md) |
| 10 | CUDA kernel for spatial attention, coalesced loads | 48.4 s | 2.21x | 1.66 GiB | [10](results/10_cuda_kernel.md) |
| 11 | Spatial kernel reads and writes the projections' packed layout | **46.6 s** | **2.30x** | 1.66 GiB | [11](results/11_packed_qkv.md) |

A100-SXM4-40GB, fold 1, epoch 2:

| # | Change | Result | Write-up |
|---|---|---|---|
| 3 | Number formats | TF32 1.18x, BF16 1.22x, FP16 1.39x at batch 64; matmuls alone 8-18x | [03](results/03_a100_precision.md) |
| 5 | `torch.compile` + BF16, full 75-epoch fold | 1.99x per epoch at batch 256, test accuracy 0.597 vs 0.609 (one seed) | [05](results/05_a100_compile.md) |

Accuracy, fold 1, 20 epochs, 3 seeds (test accuracy): SDPA 0.601 ± 0.042, math 0.584 ± 0.021, Triton custom op (8) 0.591 ± 0.027, tiled Triton (9) 0.617 ± 0.028, CUDA (10) 0.584 ± 0.011. The packed path (11) gives bit-identical results to 10. All within one standard deviation of each other.

## What made the difference

- **Fusion before kernels.** `torch.compile` halved the time outside attention by fusing elementwise, LayerNorm and copy kernels. That made attention 60% of the step and the obvious next target.
- **Short sequences need their own kernels.** Writing attention as plain matmuls let the compiler fuse softmax and dropout, beating the library kernel that pads 23 tokens to 64. A Triton kernel that keeps each 23 × 23 matrix in registers, then a CUDA kernel with one warp per sequence and one thread per row, went further.
- **Integration matters as much as the kernel.** The first Triton kernel was 2x faster on its own but made the epoch slower: the compiler could not see through it and split the model into 8 graphs. Registering it as a custom op fixed that.
- **Never store the attention matrix.** The tiled temporal kernel recomputes it in the backward from a saved log-sum-exp, which cut peak memory by 30%.

## What did not work, and why

- **FP16 on the GTX 1660 was 1.68x slower.** cuBLAS picked Tensor Core instructions that this GPU does not have (FP16 matmul 0.58 vs FP32 4.82 TFLOPS).
- **The first CUDA kernel was faster in the benchmark but not in the model.** In the model q, k and v are strided views of one projection, so per-thread row loads were not coalesced. A benchmark with the model's layout reproduced it, and warp-cooperative loads fixed it.
- **A tiled backward with atomics on every tile pair** lost to the compiled math path; restructuring it so each program owns a key tile reached parity.
- **The packed layout for the temporal attention** removed the copies but made its backward slower than the copies cost (half-used cache lines). It stays on separate tensors.

## Reproduce

The tools wrap the thesis training code without editing it: they import its training script, patch the attention at runtime, and add NVTX ranges. With the thesis code in `~/projects/eeg-mi-thesis-code` (set `THESIS_DIR` otherwise):

```bash
make test       # kernel correctness against a float64 reference, gradients, dropout, compile check
make bench      # attention and attention-layer microbenchmarks
make profile    # Nsight Systems capture of epoch 2, CSV summaries in runs/
make accuracy   # 20 epochs x 3 seeds
```

`ATTN` selects the attention path (`sdpa`, `math`, `triton-math`, `triton`, `cuda`, `packed`; default `packed`). Requirements: an NVIDIA GPU, PyTorch 2.11 with Triton, Nsight Systems for `make profile`. The CUDA kernel compiles at first use through NVRTC, so no CUDA toolkit is needed. The A100 experiments run with the SLURM scripts in `cluster/`.

## Layout

- `tools/`: profiling wrapper (`profile_thesis.py`), attention patch, Triton and CUDA kernels, benchmarks
- `cluster/`: SLURM jobs for the A100 experiments
- `results/`: one write-up per experiment with prediction, commands, results and raw Nsight CSVs

## Next

- The tiled temporal backward is now the largest kernel (~10 s per epoch) and is sensitive to memory layout; staging each query tile once in shared memory would address both.
- On the A100: the attention paths in BF16, CUDA graphs, and several folds per GPU, since a 115K-parameter model cannot fill 108 SMs.
- Hardware-aware model changes (sequence lengths and head sizes that fit warps and tiles), validated on the full leave-one-subject-out protocol.
