#!/bin/bash
#SBATCH --job-name=archs4_fold0_pilot
#SBATCH --partition=pi_lauffen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=06:00:00
#SBATCH --output=archs4_fold0_%j.log

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the extracted archs4_fold0_pilot_v1 directory}"
sha256sum --check SHA256SUMS
module load miniforge/24.3.0-0
mamba activate nikos
set -u

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONDONTWRITEBYTECODE=1
project=/home/meimetis/meimetis/FlowTransOP
export PYTHONPATH="$PWD/learning${PYTHONPATH:+:$PYTHONPATH}"
run_dir="$PWD/runs/job_${SLURM_JOB_ID}_attempt_${SLURM_RESTART_COUNT:-0}"

python3 -u learning/test_archs4_centering.py
exec python3 -u learning/run_fold0_pilot.py \
  --root "$project/archs4" \
  --archived-map "$PWD/reference/orthologue_gene_map.csv" \
  --out "$run_dir"
