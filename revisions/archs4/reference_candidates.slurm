#!/bin/bash
#SBATCH --job-name=archs4_reference_candidates
#SBATCH --partition=mit_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=archs4_reference_candidates_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the extracted package directory}"
sha256sum --check SHA256SUMS
audit="${1:?Pass the completed reference metadata audit run directory}"
if [[ -r "$audit/fields.csv" && -s "$audit/human_specimens.csv.gz" && -s "$audit/mouse_specimens.csv.gz" ]]; then
  exec python3 -u shortlist_reference_studies.py --audit "$audit" \
    --out "$PWD/runs/job_${SLURM_JOB_ID}_attempt_${SLURM_RESTART_COUNT:-0}"
fi
echo "Missing completed audit or specimen tables in $audit" >&2
exit 2
