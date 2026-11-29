#!/bin/bash
#SBATCH -p pi_lauffen
#SBATCH --mail-user=meimetis@mit.edu
#SBATCH --mail-type=ALL
#SBATCH -c 8
#SBATCH -n 1
#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=48:00:00
#SBATCH -J FlowTransOP_revision_start
#SBATCH --array=0
#SBATCH -o logs/slurm_%x_%A_%a.out
#SBATCH -e logs/slurm_%x_%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR}"
test -f ./run_revision_wave_a.py || { echo "Submit from the learning folder" >&2; exit 2; }
module load miniforge/24.3.0-0
mamba activate nikos
set -u
MODE=${MODE:-smoke}
case "$MODE" in smoke|train) ;; *) echo "MODE must be smoke or train" >&2; exit 2;; esac
if [[ "$SLURM_ARRAY_TASK_ID" != "0" ]]; then
    echo "Only array 0 is released in the first-stage package" >&2
    exit 2
fi
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg

rc=0
for index in 0 1; do
    python3 -u ./run_revision_wave_a.py --mode "$MODE" --index "$index" || rc=1
done
exit "$rc"
