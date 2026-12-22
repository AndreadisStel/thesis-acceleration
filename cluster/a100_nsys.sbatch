#!/bin/bash
#SBATCH --job-name=nsys-a100
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:45:00
#SBATCH --output=nsys_a100_%j.out
#SBATCH --error=nsys_a100_%j.err

# Nsight Systems capture of epoch 2 on an A100, batch 256, compiled:
# BF16 sdpa (fastest library path) and FP32 packed (fastest custom-kernel path).
#
#   cd ~/thesis-acceleration
#   sbatch cluster/a100_nsys.sbatch
set -uo pipefail

THESIS_DIR=${THESIS_DIR:-$HOME/eeg-mi-thesis}
REPO_DIR=${REPO_DIR:-$HOME/thesis-acceleration}
OUT=$REPO_DIR/runs/a100_nsys_${SLURM_JOB_ID:-manual}
mkdir -p "$OUT"

module load intel-oneapi-compilers/2024.1.0-kv3sjd5
module load python/3.11.7
cd "$THESIS_DIR"
source .venv/bin/activate

export TORCHINDUCTOR_COMPILE_THREADS=4
export TORCHINDUCTOR_CACHE_DIR=$OUT/inductor_cache

WRAP=$REPO_DIR/tools/profile_thesis.py
COMMON="--config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --tracking none --batch-size 256 --epochs 2"

echo "node: $(hostname)   job: ${SLURM_JOB_ID:-}   started: $(date)"
nvidia-smi --query-gpu=name,driver_version --format=csv
nsys --version

profile() {   # name | wrapper options
    local name=$1 opts=$2
    echo "=== $name ($(date +%T))"
    nsys profile -t cuda,nvtx,osrt,cudnn,cublas --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop \
        -o "$OUT/$name" --force-overwrite true \
        python "$WRAP" --capture-epoch 2 $opts -- $COMMON > "$OUT/$name.log" 2>&1
    echo "exit=$?"
    nsys stats -r nvtx_sum,cuda_gpu_kern_sum,cuda_api_sum -f csv -o "$OUT/$name" "$OUT/$name.nsys-rep" > /dev/null 2>&1
}

profile bf16_sdpa_b256_ep2   "--amp bf16 --compile default --attn sdpa"
profile fp32_packed_b256_ep2 "--compile default --attn packed"

ls -la "$OUT"
echo "finished: $(date)"
