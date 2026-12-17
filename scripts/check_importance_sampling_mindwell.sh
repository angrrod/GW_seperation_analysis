#!/bin/bash
#SBATCH --job-name=importance_check
#SBATCH --account=lp_biolearning
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=HPC_output_logs/%x_%j.out
#SBATCH --error=HPC_output_logs/%x_%j.err

# Submit from the checkout root after creating HPC_output_logs.
# An optional first argument gives the checkpoint's path on VSC.
set -eo pipefail
module --force purge
source "$VSC_DATA/miniconda3/etc/profile.d/conda.sh"
conda activate "${GW_CONDA_ENV:-$VSC_DATA/GW_separation/GW_env}"

export GW_INP_DIR="${GW_INP_DIR:-$VSC_DATA/GW_separation}"
export GW_DATA_DIR="${GW_DATA_DIR:-/gpfs1/scratch/371/vsc37106/GW_separation/data}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD:$PWD/External/dingo:$PWD/External/jointRB:$PWD/vector_copula_vi_v2${PYTHONPATH:+:$PYTHONPATH}"

checkpoint="$GW_DATA_DIR/training_full/job_12007969/model_latest.pt"
if [[ $# -gt 0 ]]; then
    checkpoint="$1"
    shift
elif [[ ! -r "$checkpoint" ]]; then
    checkpoint="$GW_INP_DIR/Output/HPC_diagnostics/job_12007969/model_latest.pt"
fi
if [[ ! -f "$checkpoint" || ! -r "$checkpoint" ]]; then
    echo "Cannot read checkpoint $checkpoint. Pass its VSC path as the first script argument." >&2
    exit 1
fi

output_dir="$GW_INP_DIR/Output/postProcessing/calibration"
mkdir -p "$output_dir"
output="$output_dir/importance_check_${SLURM_JOB_ID}.csv"
echo "Checkpoint: $checkpoint"
echo "Results: $output"

# Slurm can increase the CPU allocation to satisfy --mem.
unset SLURM_TRES_PER_TASK
srun python -u -m scripts.check_importance_sampling \
    --checkpoint "$checkpoint" \
    --model-type full \
    --scenario-id test_correlation_lower \
    --device cpu \
    --num-samples 65536 \
    --output "$output" \
    "$@"
