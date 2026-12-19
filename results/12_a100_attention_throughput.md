# 12. Attention paths, CUDA graphs and concurrent runs on an A100

## Idea

Experiments 6-11 were tuned for the GTX 1660, where every step is GPU-bound and the attention kernels dominate. An A100 changes three things:

1. **Attention.** sm_80 has memory-efficient SDPA kernels built for it and, in BF16, FlashAttention for the spatial attention (no bias). The temporal attention, with its learnable float bias, cannot use PyTorch's Flash backend. The math path and the Triton and CUDA kernels may help much less here, or not at all.
2. **Launch overhead.** At batch 256 a compiled BF16 epoch takes ~9 s, ~0.1 s per step for a 115K-parameter model. The CPU launching a few hundred kernels per step may now limit the step. CUDA graphs (`torch.compile(mode="reduce-overhead")`) record the step once and replay it with a single launch.
3. **Throughput of the whole study.** The thesis trains many folds × seeds. If one run leaves the GPU partly idle, running several at once on the same GPU raises the total number of epochs per hour, even if each run gets slower.

`cluster/a100_attention_throughput.sbatch`, batch 256, fold 1, all on one node:

- Part A: compiled FP32 with `--attn sdpa / math / triton-math / triton / cuda / packed`, and compiled BF16 with `sdpa / math` (the Triton and CUDA kernels are FP32 only).
- Part B: BF16 + `--compile reduce-overhead` (CUDA graphs), sdpa.
- Part C: 1, 2 and 4 runs of BF16 + compile at the same time on the same GPU (seeds 0-3, 5 epochs), with `nvidia-smi dmon` utilisation.

## Prediction (written before measuring)

Epoch 2 including validation, as in experiment 5 (compiled FP32 sdpa 13.1 s, BF16 + compile 9.3 s):

- FP32: math, triton-math, triton, cuda and packed within **±10%** of sdpa. Much less gain than on the 1660, because the A100's SDPA kernels fit better and attention is a smaller share of the step.
- BF16: math **no faster** than sdpa (Flash for the spatial attention).
- CUDA graphs: **7.5-9 s** if the step is launch-bound; no change if it is GPU-bound.
- Concurrent runs: each run slower, total throughput **1.3-1.7x** with 2 runs and **1.5-2.5x** with 4, against one run alone.

## Command

```bash
cd ~/thesis-acceleration
git switch a100-attention && git pull
sbatch cluster/a100_attention_throughput.sbatch
```

## Results

To be filled in after the job.
