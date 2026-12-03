#!/bin/bash
#SBATCH --job-name=archs4_liver_replication
#SBATCH --partition=pi_lauffen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=72G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=48:00:00
#SBATCH --mail-user=meimetis@mit.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=archs4_liver_replication_%j.log

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the extracted package directory}"
printf 'Job %s started on %s at %s\nWorking directory: %s\n' \
  "${SLURM_JOB_ID}" "$(hostname)" "$(date -Is)" "$PWD"
sha256sum --check SHA256SUMS
module load miniforge/24.3.0-0
mamba activate nikos
set -u
export PYTHONPATH="$PWD/learning${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
exec python3 -u replicate.py --root /home/meimetis/meimetis/FlowTransOP/archs4 --archived-map reference/orthologue_gene_map.csv \
  --audit /orcd/pool/005/meimetis/FlowTransOP/archs4_reference_metadata_v1/runs/job_31075480_attempt_0 \
  --links /orcd/pool/005/meimetis/FlowTransOP/archs4_reference_candidates_v2.FVPWXJ/archs4_reference_candidates_v2/runs/job_31174337_attempt_0/linked_series.csv \
  --out "$PWD/runs/job_${SLURM_JOB_ID}_attempt_${SLURM_RESTART_COUNT:-0}"
