#!/bin/bash
#SBATCH --job-name=Calibration_test
#SBATCH --account=lp_biolearning
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=HPC_output_logs/%x_%j.out
#SBATCH --error=HPC_output_logs/%x_%j.err

set -eo pipefail
module --force purge
source "$VSC_DATA/miniconda3/etc/profile.d/conda.sh"
conda activate "${GW_CONDA_ENV:-$VSC_DATA/GW_separation/GW_env}"

export GW_INP_DIR="${GW_INP_DIR:-$VSC_DATA/GW_separation}"
export GW_DATA_DIR="${GW_DATA_DIR:-/gpfs1/scratch/371/vsc37106/GW_separation/data}"
export MPLBACKEND=Agg
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD:$PWD/External/dingo:${PYTHONPATH:-}"
# Slurm can increase the CPU allocation to satisfy --mem.
unset SLURM_TRES_PER_TASK
srun python -u -m scripts.Calibration_test "$@"
