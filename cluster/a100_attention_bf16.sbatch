#!/bin/bash
#SBATCH --job-name=attn-bf16-a100
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=attn_bf16_a100_%j.out
#SBATCH --error=attn_bf16_a100_%j.err

# Attention paths in BF16, kernel benchmarks and MPS on one A100.
#   Part A: compiled epochs, batch 256, 2 loader workers, 3 epochs each:
#           BF16 (sdpa, math-spatial, math, packed-math, packed) and
#           FP32 with TF32 matmul (math, packed-math) or without (packed).
#           BF16 math again at batch 64, 128 and 512.
#   Part B: measured hardware limits; attention, layer and launch-parameter benchmarks (FP32), and the
#           attention benchmark with the acq_rel atomics of commit 2617a2a.
#   Part C: 2 runs at once without MPS, then 2 and 4 with MPS (BF16 math).
#   Part D: Nsight Systems capture of epoch 2, BF16 math and packed-math.
#
#   cd ~/thesis-acceleration
#   sbatch cluster/a100_attention_bf16.sbatch     # ~1 h
set -uo pipefail   # no -e: one failed run should not cancel the others

THESIS_DIR=${THESIS_DIR:-$HOME/eeg-mi-thesis}
REPO_DIR=${REPO_DIR:-$HOME/thesis-acceleration}
OUT=$REPO_DIR/runs/a100_attn_bf16_${SLURM_JOB_ID:-manual}
mkdir -p "$OUT"

module load intel-oneapi-compilers/2024.1.0-kv3sjd5
module load python/3.11.7
cd "$THESIS_DIR"
source .venv/bin/activate

export TORCHINDUCTOR_COMPILE_THREADS=4
export TORCHINDUCTOR_CACHE_DIR=$OUT/inductor_cache

TOOLS=$REPO_DIR/tools
WRAP=$TOOLS/profile_thesis.py
COMMON="--config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --tracking none --batch-size 256"
BF16="--amp bf16 --compile default --loader-workers 2"
FP32="--compile default --loader-workers 2"

echo "node: $(hostname)   job: ${SLURM_JOB_ID:-}   started: $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

run() {   # name | wrapper options | extra trainer options
    echo "=== $1 ($(date +%T))"
    python "$WRAP" $2 -- $COMMON --epochs 3 ${3:-} > "$OUT/$1.log" 2>&1
    echo "exit=$?"
}

bench() {   # name | script and arguments
    echo "=== $1 ($(date +%T))"
    python $2 > "$OUT/$1.txt" 2>&1
    echo "exit=$?"
}

# Part A: attention implementations
run bf16_sdpa             "$BF16 --attn sdpa"
run bf16_math_spatial     "$BF16 --attn math-spatial"
run bf16_math             "$BF16 --attn math"
run bf16_packed_math      "$BF16 --attn packed-math"
run bf16_packed           "$BF16 --attn packed"
run fp32_packed           "$FP32 --attn packed"
run tf32_math             "$FP32 --tf32 on --attn math"
run tf32_packed_math      "$FP32 --tf32 on --attn packed-math"
for b in 64 128 512; do
    run bf16_math_b$b     "$BF16 --attn math" "--batch-size $b"
done

# Part B: benchmarks
bench gpu_limits          "$TOOLS/gpu_limits.py"
bench correctness_triton  "$TOOLS/triton_short_attn.py"
bench correctness_cuda    "$TOOLS/cuda_short_attn.py"
bench attn_bench          "$TOOLS/attn_bench.py --batch 256 --layout model"
bench layer_bench         "$TOOLS/layer_bench.py --batch 256"
bench sweep_tiled         "$TOOLS/sweep_tiled.py"
bench sweep_cuda          "$TOOLS/sweep_cuda.py 256"
mkdir -p "$OUT/tools_acq_rel"
cp "$TOOLS"/*.py "$TOOLS"/*.cu "$OUT/tools_acq_rel/"
git -C "$REPO_DIR" show 2617a2a:tools/triton_short_attn.py > "$OUT/tools_acq_rel/triton_short_attn.py"
bench attn_bench_acq_rel  "$OUT/tools_acq_rel/attn_bench.py --batch 256 --layout model --only triton"

# Part C: concurrent runs, time-sliced and with MPS
export TORCHINDUCTOR_COMPILE_THREADS=2
concurrent() {   # name | number of runs
    local name=$1 n=$2 s pids=()
    echo "=== $name ($(date +%T))"
    for s in $(seq 0 $((n - 1))); do
        python "$WRAP" $BF16 --attn math -- $COMMON --epochs 5 --seed "$s" > "$OUT/${name}_s$s.log" 2>&1 &
        pids+=($!)
    done
    wait "${pids[@]}"
    echo "exit=$?"
}
concurrent timesliced_x2 2
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_${SLURM_JOB_ID:-manual}   # short path: it holds Unix sockets
export CUDA_MPS_LOG_DIRECTORY=$OUT/mps_log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then
    concurrent mps_x2 2
    concurrent mps_x4 4
    echo quit | nvidia-cuda-mps-control
else
    echo "MPS did not start"
fi
rm -rf "$CUDA_MPS_PIPE_DIRECTORY"
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
export TORCHINDUCTOR_COMPILE_THREADS=4

# Part D: Nsight Systems
for attn in math packed-math; do
    name=nsys_bf16_$attn
    echo "=== $name ($(date +%T))"
    nsys profile -t cuda,nvtx,osrt,cudnn,cublas --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        -o "$OUT/$name" --force-overwrite true \
        python "$WRAP" --capture-epoch 2 $BF16 --attn "$attn" -- $COMMON --epochs 2 > "$OUT/$name.log" 2>&1
    echo "exit=$?"
    nsys stats -r nvtx_sum,cuda_gpu_kern_sum -f csv -o "$OUT/$name" "$OUT/$name.nsys-rep" > /dev/null 2>&1
done

rm -rf "$OUT/inductor_cache"
for f in "$OUT"/*.log; do
    echo "--- $(basename "$f" .log)"
    grep -E "^\[profile\] (GPU|end)|ep +[0-9]+/|Error|error" "$f"
done > "$OUT/summary.txt"
for f in "$OUT"/*.txt; do
    [ "$f" = "$OUT/summary.txt" ] || { echo "--- $(basename "$f" .txt)"; cat "$f"; } >> "$OUT/summary.txt"
done
echo "finished: $(date)"
