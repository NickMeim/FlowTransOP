#!/bin/bash
#SBATCH -p pi_lauffen
#SBATCH --mail-user=meimetis@mit.edu
#SBATCH --mail-type=FAIL
#SBATCH -c 16
#SBATCH -n 1
#SBATCH --nodes=1
#SBATCH --mem=120G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=10:00:00
#SBATCH -J FlowTransOP_wave_b
#SBATCH --array=0
#SBATCH -o logs/slurm_%x_%A_%a.out
#SBATCH -e logs/slurm_%x_%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
test -f ./run_revision_wave_a.py || { echo "Submit from the learning folder" >&2; exit 2; }
module load miniforge/24.3.0-0
mamba activate nikos
set -u
MODE=${MODE:-smoke}
case "$MODE" in smoke|train) ;; *) echo "MODE must be smoke or train" >&2; exit 2;; esac
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg
exec python3 -u ./run_revision_wave_a.py --wave b --mode "$MODE" --index "$SLURM_ARRAY_TASK_ID"
