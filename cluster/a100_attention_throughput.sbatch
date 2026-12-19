#!/bin/bash
#SBATCH --job-name=attn-tput-a100
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=attn_tput_a100_%j.out
#SBATCH --error=attn_tput_a100_%j.err

# Attention paths, CUDA graphs and concurrent runs on one A100.
#   Part A: attention implementation, compiled, batch 256: FP32 (sdpa, math,
#           triton-math, triton, cuda, packed) and BF16 (sdpa, math). 2 epochs each.
#   Part B: CUDA graphs (--compile reduce-overhead), b256 BF16, sdpa.
#   Part C: 1, 2 and 4 training runs at once on the same GPU (b256 BF16 +
#           compile, different seeds, 5 epochs); total throughput from the
#           last epoch of each run, GPU utilisation from nvidia-smi dmon.
#
#   cd ~/thesis-acceleration
#   sbatch cluster/a100_attention_throughput.sbatch     # ~1h
set -uo pipefail   # no -e: one failed run should not cancel the others

THESIS_DIR=${THESIS_DIR:-$HOME/eeg-mi-thesis}
REPO_DIR=${REPO_DIR:-$HOME/thesis-acceleration}
OUT=$REPO_DIR/runs/a100_attn_tput_${SLURM_JOB_ID:-manual}
mkdir -p "$OUT"

module load intel-oneapi-compilers/2024.1.0-kv3sjd5
module load python/3.11.7
cd "$THESIS_DIR"
source .venv/bin/activate

export TORCHINDUCTOR_COMPILE_THREADS=4
export TORCHINDUCTOR_CACHE_DIR=$OUT/inductor_cache

WRAP=$REPO_DIR/tools/profile_thesis.py
COMMON="--config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --tracking none --batch-size 256"

echo "node: $(hostname)   job: ${SLURM_JOB_ID:-}   started: $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)"

run() {   # name | wrapper options | epochs
    local name=$1 opts=$2 epochs=$3
    echo "=== $name ($(date +%T))"
    python "$WRAP" $opts -- $COMMON --epochs "$epochs" > "$OUT/$name.log" 2>&1
    echo "exit=$?"
}

# Part A: attention implementations
run fp32_sdpa         "--compile default --attn sdpa"                   2
run fp32_math         "--compile default --attn math"                   2
run fp32_triton_math  "--compile default --attn triton-math"            2
run fp32_triton       "--compile default --attn triton"                 2
run fp32_cuda         "--compile default --attn cuda"                   2
run fp32_packed       "--compile default --attn packed"                 2
run bf16_sdpa         "--amp bf16 --compile default --attn sdpa"        2
run bf16_math         "--amp bf16 --compile default --attn math"        2

# Part B: CUDA graphs
run bf16_sdpa_cudagraphs "--amp bf16 --compile reduce-overhead --attn sdpa" 2

# Part C: concurrent runs on one GPU
export TORCHINDUCTOR_COMPILE_THREADS=2
for n in 1 2 4; do
    echo "=== concurrent x$n ($(date +%T))"
    nvidia-smi dmon -s um -d 1 > "$OUT/dmon_x$n.txt" &
    dmon=$!
    pids=()
    for s in $(seq 0 $((n - 1))); do
        python "$WRAP" --amp bf16 --compile default --attn sdpa -- $COMMON --epochs 5 --seed "$s" \
            > "$OUT/concurrent_x${n}_s$s.log" 2>&1 &
        pids+=($!)
    done
    wait "${pids[@]}"
    kill "$dmon"
done

for f in "$OUT"/*.log; do
    echo "--- $(basename "$f" .log)"
    grep -E "^\[profile\]|ep +[0-9]+/|PRIMARY|Error|error" "$f"
done | tee "$OUT/summary.txt"
echo "finished: $(date)"
