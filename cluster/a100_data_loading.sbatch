#!/bin/bash
#SBATCH --job-name=loader-a100
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=loader_a100_%j.out
#SBATCH --error=loader_a100_%j.err

# DataLoader worker processes on one A100, batch 256, compiled.
#   Part A: BF16 sdpa with 0, 2, 4 and 8 workers; FP32 packed with 0 and 4. 3 epochs each.
#   Part B: Nsight Systems capture of epoch 2, BF16 sdpa, 0 and 4 workers.
#
#   cd ~/thesis-acceleration
#   sbatch cluster/a100_data_loading.sbatch     # ~30 min
set -uo pipefail

THESIS_DIR=${THESIS_DIR:-$HOME/eeg-mi-thesis}
REPO_DIR=${REPO_DIR:-$HOME/thesis-acceleration}
OUT=$REPO_DIR/runs/a100_loader_${SLURM_JOB_ID:-manual}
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
nvidia-smi --query-gpu=name,driver_version --format=csv
nproc

run() {   # name | wrapper options
    local name=$1 opts=$2
    echo "=== $name ($(date +%T))"
    python "$WRAP" $opts -- $COMMON --epochs 3 > "$OUT/$name.log" 2>&1
    echo "exit=$?"
}

profile() {   # name | wrapper options
    local name=$1 opts=$2
    echo "=== $name ($(date +%T))"
    nsys profile -t cuda,nvtx,osrt,cudnn,cublas --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        -o "$OUT/$name" --force-overwrite true \
        python "$WRAP" --capture-epoch 2 $opts -- $COMMON --epochs 2 > "$OUT/$name.log" 2>&1
    echo "exit=$?"
    nsys stats -r nvtx_sum,cuda_gpu_kern_sum -f csv -o "$OUT/$name" "$OUT/$name.nsys-rep" > /dev/null 2>&1
}

# Part A: worker sweep
for w in 0 2 4 8; do
    run bf16_sdpa_w$w "--amp bf16 --compile default --attn sdpa --loader-workers $w"
done
run fp32_packed_w0 "--compile default --attn packed --loader-workers 0"
run fp32_packed_w4 "--compile default --attn packed --loader-workers 4"

# Part B: where the step time goes
profile nsys_bf16_sdpa_w0 "--amp bf16 --compile default --attn sdpa --loader-workers 0"
profile nsys_bf16_sdpa_w4 "--amp bf16 --compile default --attn sdpa --loader-workers 4"

rm -rf "$OUT/inductor_cache"
for f in "$OUT"/*.log; do
    echo "--- $(basename "$f" .log)"
    grep -E "^\[profile\] GPU|ep +[0-9]+/|Error|error" "$f"
done | tee "$OUT/summary.txt"
echo "finished: $(date)"
