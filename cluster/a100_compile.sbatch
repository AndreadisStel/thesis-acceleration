#!/bin/bash
#SBATCH --job-name=compile-a100
#SBATCH --partition=ampere
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=compile_a100_%j.out
#SBATCH --error=compile_a100_%j.err

# torch.compile on one A100, alone and combined with BF16.
#   Part A, speed: 2 epochs per run, eager and compiled on the same node.
#   Part B, accuracy (RUN_ACCURACY=1, default): full 75-epoch fold 1,
#   thesis setting (b256 eager) vs the fastest setting (b256 BF16 + compile).
#
#   cd ~/thesis-acceleration
#   sbatch cluster/a100_compile.sbatch                              # A + B, ~1h15
#   sbatch --export=ALL,RUN_ACCURACY=0 cluster/a100_compile.sbatch  # A only, ~20 min
set -uo pipefail   # no -e: one failed run should not cancel the others

THESIS_DIR=${THESIS_DIR:-$HOME/eeg-mi-thesis}
REPO_DIR=${REPO_DIR:-$HOME/thesis-acceleration}
RUN_ACCURACY=${RUN_ACCURACY:-1}
OUT=$REPO_DIR/runs/a100_compile_${SLURM_JOB_ID:-manual}
mkdir -p "$OUT"

module load intel-oneapi-compilers/2024.1.0-kv3sjd5
module load python/3.11.7
cd "$THESIS_DIR"
source .venv/bin/activate

# Match compile workers to the allocated CPUs; a per-job cache keeps every
# run's compile cold and comparable.
export TORCHINDUCTOR_COMPILE_THREADS=4
export TORCHINDUCTOR_CACHE_DIR=$OUT/inductor_cache

WRAP=$REPO_DIR/tools/profile_thesis.py
COMMON="--config configs/loso/fst_lap_band_sfirst.yaml --loso-fold 1 --tracking none"

echo "node: $(hostname)   job: ${SLURM_JOB_ID:-}   started: $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "C compiler: $(command -v gcc || echo 'gcc NOT FOUND')  $(gcc --version 2>/dev/null | head -1)"
python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)"

run() {   # name | wrapper options | batch size | epochs
    local name=$1 opts=$2 batch=$3 epochs=$4
    echo "=== $name ($(date +%T))"
    python "$WRAP" $opts -- $COMMON --batch-size "$batch" --epochs "$epochs" > "$OUT/$name.log" 2>&1
    echo "exit=$?"
}

# Part A: speed
run b64_fp32_eager       "--tf32 off"                              64  2
run b64_fp32_compile     "--tf32 off --compile default"            64  2
run b64_bf16_eager       "--tf32 off --amp bf16"                   64  2
run b64_bf16_compile     "--tf32 off --amp bf16 --compile default" 64  2
run b256_default_eager   ""                                        256 2
run b256_default_compile "--compile default"                       256 2
run b256_bf16_compile    "--amp bf16 --compile default"            256 2

# Part B: accuracy over a full fold
if [ "$RUN_ACCURACY" = "1" ]; then
    run full_b256_default_eager ""                             256 75
    run full_b256_bf16_compile  "--amp bf16 --compile default" 256 75
fi

for f in "$OUT"/*.log; do
    echo "--- $(basename "$f" .log)"
    grep -E "^\[profile\]|ep +[12]/|PRIMARY|Error|error" "$f"
    grep -E "ep +[0-9]+/" "$f" | tail -1
done | tee "$OUT/summary.txt"
echo "finished: $(date)"
