#!/bin/bash
#SBATCH --partition=pi_lauffen
#SBATCH --job-name=mash_interventions
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=72G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=12:00:00
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
sha256sum --check SHA256SUMS
module load miniforge/24.3.0-0
mamba activate nikos
set -u
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
root=${ARCHS4_ROOT:-/home/meimetis/meimetis/FlowTransOP/archs4}
result=$(mktemp -d "$PWD/job_${SLURM_JOB_ID}.XXXXXX")
python -u run.py --device cuda --data_dir "$root" --out_dir "$result"
