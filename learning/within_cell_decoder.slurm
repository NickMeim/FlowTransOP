#!/bin/bash
#SBATCH -p pi_lauffen
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=06:00:00
#SBATCH -J within_cell_decoder
#SBATCH --array=0-79%4
#SBATCH -o logs/slurm_%x_%A_%a.out
#SBATCH -e logs/slurm_%x_%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
module load miniforge/24.3.0-0
mamba activate nikos
set -u
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
args=(--index "$SLURM_ARRAY_TASK_ID")
case "${MODE:-train}" in
  smoke) args+=(--smoke) ;;
  pilot|train) ;;
  *) echo "MODE must be smoke, pilot or train" >&2; exit 2 ;;
esac
if [[ "${MODE:-train}" == "pilot" ]]; then
  : "${PILOT_TASK:?Set PILOT_TASK to a task in this cell-fold group}"
  args+=(--task "$PILOT_TASK")
fi
exec python3 -u ../revisions/run_within_cell_decoder.py "${args[@]}"
