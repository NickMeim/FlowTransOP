#!/bin/bash
#SBATCH --job-name=archs4_reference_candidates
#SBATCH --partition=pi_lauffen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=72G
#SBATCH --time=48:00:00
#SBATCH --mail-user=meimetis@mit.edu
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=archs4_reference_candidates_%j.log

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the extracted package directory}"
printf 'Job %s started on %s at %s\nWorking directory: %s\n' \
  "${SLURM_JOB_ID}" "$(hostname)" "$(date -Is)" "$PWD"
sha256sum --check SHA256SUMS
module load miniforge/24.3.0-0
mamba activate nikos
set -u
audit="${1:?Pass the completed reference metadata audit run directory}"
if [[ -r "$audit/fields.csv" && -s "$audit/human_specimens.csv.gz" && -s "$audit/mouse_specimens.csv.gz" ]]; then
  exec python3 -u shortlist_reference_studies.py --audit "$audit" \
    --out "$PWD/runs/job_${SLURM_JOB_ID}_attempt_${SLURM_RESTART_COUNT:-0}"
fi
echo "Missing completed audit or specimen tables in $audit" >&2
exit 2
