#!/bin/bash
#SBATCH -p pi_lauffen
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=02:00:00
#SBATCH -J figure3d_decoder
#SBATCH --array=1-29%4
#SBATCH -o logs/slurm_%x_%A_%a.out
#SBATCH -e logs/slurm_%x_%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load miniforge/24.3.0-0
mamba activate nikos
set -u
LANDMARKS_CSV="${LANDMARKS_CSV:-../preprocessing/preprocessed_data/CellPairs/drug_landmarks.csv}"
if [[ ! -r "$LANDMARKS_CSV" ]]; then
  echo "Cannot read the 978-gene expression file: $LANDMARKS_CSV" >&2
  exit 2
fi
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
exec python3 -u ../revisions/run_low_pair_consensus.py --index "$SLURM_ARRAY_TASK_ID" \
  --expression "$LANDMARKS_CSV" --ratios-root ../preprocessing/figure3d_ratio_folds
