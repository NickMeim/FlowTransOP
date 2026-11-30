#!/bin/bash
#SBATCH --job-name=archs4_metadata
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=archs4_metadata_%j.log

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the extracted package directory}"
sha256sum --check SHA256SUMS
module load miniforge/24.3.0-0
mamba activate nikos
set -u
exec python3 -u audit_reference_metadata.py \
  --root /home/meimetis/meimetis/FlowTransOP/archs4 \
  --out "$PWD/runs/job_${SLURM_JOB_ID}_attempt_${SLURM_RESTART_COUNT:-0}"
