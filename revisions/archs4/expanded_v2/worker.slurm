#!/bin/bash
#SBATCH --partition=pi_lauffen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH --time=48:00:00
#SBATCH --mail-user=meimetis@mit.edu
#SBATCH --mail-type=BEGIN,END,FAIL

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
sha256sum --check SHA256SUMS
module load miniforge/24.3.0-0
mamba activate nikos
set -u
export PYTHONPATH="$PWD/learning${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
stage=$1
run=$2
args=()
if [[ "$stage" == evaluate ]]; then
  args+=(--fold "${SLURM_ARRAY_TASK_ID}")
fi
exec python3 -u expanded.py "$stage" --run "$run" "${args[@]}"
