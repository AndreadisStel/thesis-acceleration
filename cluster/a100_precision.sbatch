#!/bin/bash
#SBATCH --job-name=precision-a100
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=precision_a100_%j.out
#SBATCH --error=precision_a100_%j.err

# Same model, fold and settings as the GTX 1660 runs, on one A100, in each
# number format:
#   1. matmul microbenchmark: FP32, FP16, TF32, BF16
#   2. fold 1, batch 64, 2 epochs: FP32 (TF32 off) | TF32 | BF16 | FP16 + GradScaler
#   3. the thesis batch size (256): FP32 (PyTorch defaults) and BF16
#
# Submit from this repo, so the .out/.err files land here and not in the
# thesis repo:
#   cd ~/thesis-acceleration
#   sbatch cluster/a100_precision.sbatch
# Other locations, without editing this file:
#   sbatch --export=ALL,THESIS_DIR=/path/to/eeg-mi-thesis,REPO_DIR=/path/to/thesis-acceleration cluster/a100_precision.sbatch
#
# Expected wall time: ~20 min (6 short trainings, each with ~30 s of data loading).
set -uo pipefail   # no -e: one failed run should not cancel the others

THESIS_DIR=${THESIS_DIR:-$HOME/eeg-mi-thesis}
REPO_DIR=${REPO_DIR:-$HOME/thesis-acceleration}
OUT=$REPO_DIR/runs/a100_precision_${SLURM_JOB_ID:-manual}
mkdir -p "$OUT"

# Same environment as the thesis training jobs.
module load intel-oneapi-compilers/2024.1.0-kv3sjd5
module load python/3.11.7
cd "$THESIS_DIR"
source .venv/bin/activate

WRAP=$REPO_DIR/tools/profile_thesis.py
COMMON="--config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --epochs 2 --tracking none"

echo "node: $(hostname)   job: ${SLURM_JOB_ID:-}   started: $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.memory --format=csv

# 1. Microbenchmark
python "$REPO_DIR/tools/matmul_fp16_vs_fp32.py" 2>&1 | tee "$OUT/matmul.txt"

# 2. + 3. Training runs: name | wrapper options | batch size
run() {
    local name=$1 opts=$2 batch=$3
    echo "=== $name ($(date +%T))"
    python "$WRAP" $opts -- $COMMON --batch-size "$batch" > "$OUT/$name.log" 2>&1
    echo "exit=$?"
}
run b64_fp32          "--tf32 off"            64
run b64_tf32          "--tf32 on"             64
run b64_bf16          "--tf32 off --amp bf16" 64
run b64_fp16          "--tf32 off --amp fp16" 64
run b256_fp32_default ""                      256   # PyTorch defaults, as in the thesis runs
run b256_bf16         "--amp bf16"            256

# Summary: GPU, precision settings, peak memory, scaler, epoch-2 time and metrics per run.
for f in "$OUT"/*.log; do
    echo "--- $(basename "$f" .log)"
    grep -E "^\[profile\]|ep +2/2|PRIMARY|Error|error" "$f"
done | tee "$OUT/summary.txt"
echo "finished: $(date)"
