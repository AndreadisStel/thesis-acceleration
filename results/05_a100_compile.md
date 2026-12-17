# 5. torch.compile + BF16 on an A100: 2x, same accuracy on a full fold

## Idea

Two open questions after experiments 3 and 4:

1. Does compile help on a much faster GPU, or was the 1.37x on the GTX 1660 mostly fewer kernel launches?
2. Do compile and BF16 stack, and does the fastest setting still reach the thesis accuracy over a full 75-epoch fold?

## Prediction (written before measuring)

- b64 FP32, compile: 1.3-1.6x.
- b256 thesis setting, compile: 1.2-1.3x.
- b256 BF16 + compile vs eager thesis setting: 1.5-1.8x.
- Full-fold test accuracy within ±2 points.

## Command

```bash
cd ~/thesis-acceleration
sbatch cluster/a100_compile.sbatch
```

Job 2809869, one A100-SXM4-40GB, PyTorch 2.11.0+cu128, all runs on the same node.

## Results

Speed, epoch 2 (train + validation + test pass):

| Run | eager | compile | compile gain | vs eager FP32, same batch |
|---|---|---|---|---|
| b64 FP32 (TF32 off) | 20.8 s | 14.1 s | **1.48x** | 1.48x |
| b64 BF16 | 13.9 s | 9.9 s | **1.40x** | **2.10x** |
| b256 thesis setting (PyTorch defaults) | 18.5 s | 13.1 s | **1.41x** | 1.41x |
| b256 BF16 | 12.8 s (experiment 3) | 9.3 s | ~1.38x | **1.99x** |

Peak memory at b256: 8.38 GiB eager FP32, 7.69 GiB compiled, 4.63 GiB BF16 + compile.

Full fold 1, 75 epochs, batch 256:

| | eager, thesis setting | BF16 + compile |
|---|---|---|
| last epoch | 18.2 s | 8.7 s (**2.09x**) |
| wall time, incl. data loading and compile | ~23 min | ~11.5 min (**~2x**) |
| best validation acc / kappa (epoch) | 0.673 / 0.564 (29) | 0.694 / 0.592 (38) |
| **test acc / kappa** | **0.609 / 0.479** | **0.597 / 0.463** |

- Compile gives ~1.4x on the A100 as well, at both batch sizes. The gain is the same as on the GTX 1660, so it comes from fusing memory-bound kernels, not only from fewer launches.
- Compile and BF16 stack: ~2x in total with about half the memory.
- Accuracy: test −1.2 points (7 of 576 trials), validation +2.1 points. On one fold this is within run-to-run noise from different dropout random numbers. A full leave-one-subject-out sweep would be needed to claim no loss.

## Did the prediction hold?

| | predicted | measured |
|---|---|---|
| b64 FP32 compile | 1.3-1.6x | 1.48x |
| b256 thesis setting compile | 1.2-1.3x | 1.41x (better) |
| b256 BF16 + compile vs eager | 1.5-1.8x | 1.99x (better) |
| full-fold accuracy | within ±2 points | −1.2 test, +2.1 validation |

## Next

Back on the GTX 1660: attention is 60% of the compiled step and untouched by compile.
