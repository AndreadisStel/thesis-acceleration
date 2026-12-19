# 11. Packed QKV: no layout copies around the attention kernels

## Idea

In `_BiasedMHA` the qkv projection writes one `[N, L, 3·H·16]` tensor. The model splits it into q, k, v with `reshape` + `permute`, the attention returns `[N, H, L, 16]`, and a second `permute` + `reshape` turns that back into `[N, L, H·16]` for the output projection. The views are free, but the reshapes after the attention are not: in the profile of experiment 10, Inductor spends ~1.0 s per epoch on `clone_permute` copies, and ~2.5 s on `select_backward` kernels that assemble dq, dk and dv into one qkv gradient for the projection's backward. The attention backward also copies dO to a contiguous tensor first.

Both kernels already address every tensor through strides. The packed ops (`cuda_attention_packed`, `triton_attention_packed`) take the projection's output directly, write the attention output straight in `[N, L, H·16]`, and write dq, dk and dv into one `[N, L, 3·H·16]` gradient: the layouts the two linear layers use, so nothing has to be copied around them. The kernels themselves are unchanged. The plan for `--attn packed` was the packed CUDA kernel for the spatial attention and the packed tiled Triton kernel for the temporal attention; see Results for what it uses.

The same reasoning would justify moving the projections into the kernel as well. That was not done: the projections are large GEMMs that cuBLAS already runs near the card's peak, and the backward must write the full qkv gradient anyway for the weight gradient (xᵀ · dqkv).

`tools/layer_bench.py` times one compiled layer (qkv projection, attention, output projection, forward + backward with weight gradients) with the separate and the packed kernels.

## Prediction (written before measuring)

- Both attentions move the same amount of data per layer (5,504 × 23 = 1,472 × 86 = 126,592 rows). Per layer the packed path avoids writing and reading the output copy (~32 MB each way), the dO copy (~32 MB) and the assembly of the qkv gradient (~100 MB written, ~100 MB read): roughly 1-1.5 ms per layer on the GTX 1660, for spatial and temporal alike.
- Epoch 2: **46-47.5 s** (experiment 10: 48.4 s). The best case, all ~3.5 s of layout kernels gone, is ~45 s; some of those kernels also carry fused dropout and residual work that stays.
- Peak memory slightly lower (no copies), accuracy unchanged: the kernels and their dropout masks are the same as in experiment 10.

## Commands

```bash
cd ~/projects/eeg-mi-thesis-code
R=~/projects/thesis-acceleration/results/11_packed_qkv
mkdir -p $R
# Correctness (separate and packed layouts, dropout checks, fullgraph compile)
uv run python ~/projects/thesis-acceleration/tools/cuda_short_attn.py > $R/correctness_cuda.txt
uv run python ~/projects/thesis-acceleration/tools/triton_short_attn.py > $R/correctness_triton.txt
# One compiled layer, separate vs packed
TORCHINDUCTOR_COMPILE_THREADS=4 uv run python ~/projects/thesis-acceleration/tools/layer_bench.py > $R/layer_bench.txt

# Compiled epoch under Nsight
TORCHINDUCTOR_COMPILE_THREADS=4 nsys profile -t cuda,nvtx,osrt,cudnn,cublas --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o ~/projects/thesis-acceleration/runs/compile_packed_b64_ep2 \
  uv run python ~/projects/thesis-acceleration/tools/profile_thesis.py --capture-epoch 2 --compile default --attn packed -- \
  --config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --batch-size 64 --epochs 2 --tracking none
cd ~/projects/thesis-acceleration/runs
nsys stats -r nvtx_sum,cuda_gpu_kern_sum,cuda_api_sum -f csv -o compile_packed_b64_ep2 compile_packed_b64_ep2.nsys-rep
```

## Results

**Spatial attention: faster.** One compiled layer (qkv projection, attention, output projection), forward + backward with weight gradients (`layer_bench.txt`): separate CUDA kernel 12.6-14.3 ms across four runs, packed **10.7 ms** in all four; the forward drops from 4.4-5.2 to 3.8 ms. Outputs are bit-identical (max diff 0), dropout masks included.

**Temporal attention: slower, so not used.** The packed tiled Triton op removes the layout kernels (~2.6 ms per layer), but its own backward gets slower on the packed layout: 19.6 ms per call against 14.2 ms on separate tensors. Four variants were measured: fully packed; dq accumulated in its own buffer and copied in; dO and O copied to per-head contiguous tensors first; both. Forward + backward, against 27.7 ms for the separate path:

| packed variant | fwd + bwd | peak |
|---|---|---|
| fully packed | 31.2 ms | 280 MiB |
| dq in own buffer | 30.9 ms | 311 MiB |
| contiguous dO, O | 29.9 ms | 342 MiB |
| both | 29.2 ms | 373 MiB |

No variant wins: the copies that fix the backward cost about what the packed layout saves. In the packed layout each 64-byte head row sits in a 256- or 768-byte row, so every 128-byte cache line the kernel touches is half used, and the tiled backward reads the same query-tile rows once per key tile. The same effect explains the slowdown of this kernel with the model's strided q, k, v in experiment 10 (18.5 → 20.2 ms). `--attn packed` therefore uses the packed CUDA kernel for the spatial attention and the separate-tensor tiled Triton kernel for the temporal attention.

Two practical notes. The first packed Triton version was a `triton_op`, which `torch.compile` traces into; its kernels write dq, dk and dv into views of one buffer, and functionalization turned that into a full copy of the buffer per view (+310 MiB, ~3.6 ms per layer). The packed ops are opaque `custom_op`s instead. And Inductor's on-disk cache kept serving the old compiled graph, because the graph calling the op looked the same; measurements after changing an op's implementation need `rm -rf /tmp/torchinductor_$USER`.

One training epoch, epoch 2, batch 64, compiled (`nvtx_sum.csv`, `cuda_gpu_kern_sum.csv`):

| | cuda (exp. 10) | **packed** |
|---|---|---|
| train_epoch 2 (NVTX) | 48.4 s | **46.6 s** |
| total GPU kernel time | 50.0 s | 48.3 s |
| kernel launches | 94,392 | 92,448 |
| `select_backward` + `permute` kernels | 2.5 s | 1.7 s |
| `clone_permute` copies | 1.0 s | 0.6 s |
| `attn_fwd` / `attn_bwd` per call | 1.85 / 2.99 ms | 1.84 / 2.96 ms |

The attention kernels take the same time; the 1.8 s comes from the layout kernels around the spatial attention. The remaining layout kernels belong to the temporal attention. **107.1 → 46.6 s is 2.30x** against the eager FP32 baseline, inside the predicted 46-47.5 s.

Accuracy was not re-run: the spatial kernel, its dropout masks and its outputs are bit-identical to experiment 10 (max diff 0 in `layer_bench.txt`, same-mask check in `correctness_cuda.txt`); only where the results are written changed.

## Status

`--attn packed` is the best measured setting on the GTX 1660: 46.6 s per epoch, 2.30x faster than eager FP32.

## Next

The temporal backward is now the largest single kernel (~10.4 s per epoch) and is sensitive to layout. A version that stages each query tile's q, dO and O once in shared memory, instead of re-reading them per key tile, would address both its own cost and its layout sensitivity.
