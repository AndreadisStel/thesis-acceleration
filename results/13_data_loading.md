# 13. Data loading on an A100

## Idea

An Nsight Systems capture of epoch 2 on the A100 (BF16 sdpa, batch 256, compiled) shows a training step of about 108 ms in which the GPU works for about 72 ms. After the CPU has queued forward, backward and the optimizer step, it waits in `cudaStreamSynchronize` for the GPU (the per-step `.item()` calls) and only then prepares the next batch: for about 35 ms the GPU has no work. On the GTX 1660 the same CPU time was hidden behind ~300 ms of GPU work per step.

The trainer builds its DataLoaders with `num_workers=0`, so the main process indexes, slices and stacks 256 windows of 22 × 750 samples after every step. With worker processes the next batches are prepared while the GPU runs.

`tools/profile_thesis.py --loader-workers N` replaces the trainer's DataLoader with one that uses N workers (kept alive across epochs, 4 batches prefetched per worker) and adds an NVTX range `data` around every batch fetch. The shuffle order with workers differs from the order with `num_workers=0` (the workers' seeds are drawn from the same random generator), so the runs are not bit-identical; each epoch still uses every window once.

`cluster/a100_data_loading.sbatch`, fold 1, batch 256, compiled, 16 CPU cores:

- Part A: BF16 sdpa with 0, 2, 4 and 8 workers, FP32 packed with 0 and 4 workers; epoch 3 of 3.
- Part B: Nsight Systems capture of epoch 2, BF16 sdpa, 0 and 4 workers.

## Prediction (written before measuring)

- With 0 workers, the `data` range takes most of the ~35 ms gap between steps.
- BF16 sdpa epoch: **6.5-7.5 s** with 4 workers, against ~9.5 s with 0 (1.25-1.45x). 2 workers get most of the gain; 8 no more than 4.
- FP32 packed gains less in proportion (~1.15-1.3x), because its GPU part of the step is longer.
- If the gap is not data loading, the epoch time changes by less than 5%.

## Command

```bash
cd ~/thesis-acceleration
git switch a100-attention && git pull
sbatch cluster/a100_data_loading.sbatch
```

## Results

To be filled in after the job.
