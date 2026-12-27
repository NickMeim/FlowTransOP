#!/bin/bash
#SBATCH -p pi_lauffen
#SBATCH -J zenodo_archs4
#SBATCH -o zenodo_upload_%j.out
#SBATCH -e zenodo_upload_%j.err
#SBATCH --time=48:00:00
#SBATCH -c 16
#SBATCH -n 1
#SBATCH --nodes=1
#SBATCH --mem=16G
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module load miniforge/24.3.0-0
set +u
mamba activate nikos
set -u
exec python -u scripts/upload_archs4.py "$@"
