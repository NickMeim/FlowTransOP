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
#SBATCH --signal=B:USR1@300
#SBATCH -J transact_controls
#SBATCH -o logs/slurm_%x_%j.out
#SBATCH -e logs/slurm_%x_%j.err

set -eo pipefail

module load miniforge/24.3.0-0
mamba activate nikos

OUT_DIR=${OUT_DIR:-../results/TRANSACT_random_baselines}
CELL_LINES=${CELL_LINES:-PC3 HT29 MCF7 A549 NPC HEPG2 A375 YAPC U2OS MCF10A HA1E HCC515 ASC VCAP HUVEC HELA}
BASELINES=${BASELINES:-transact_only shuffled_x random_x}
EPOCHS=${EPOCHS:-1000}
N_PERMUTATIONS=${N_PERMUTATIONS:-10}
CONTROL_REPEATS=${CONTROL_REPEATS:-1}
CONDITIONAL_FLOW_LAMBDA=${CONDITIONAL_FLOW_LAMBDA:-0.001}

read -r -a CELL_ARGS <<< "${CELL_LINES}"
read -r -a BASELINE_ARGS <<< "${BASELINES}"
EXTRA_ARGS=()
[[ -n "${FOLD_IDS:-}" ]] && EXTRA_ARGS+=(--fold_ids "${FOLD_IDS}")
[[ -n "${ITERATION_IDS:-}" ]] && EXTRA_ARGS+=(--iteration_ids "${ITERATION_IDS}")
[[ -n "${GENE_MANIFEST:-}" ]] && EXTRA_ARGS+=(--gene_manifest "${GENE_MANIFEST}")
[[ -n "${CMAP_FILE:-}" ]] && EXTRA_ARGS+=(--cmap_file "${CMAP_FILE}")

# Forward the advance warning so Python checkpoints at an epoch boundary.
python3 -u ./TRANSACTrandomBaselineScript.py \
  --output_dir "${OUT_DIR}" \
  --cell_lines "${CELL_ARGS[@]}" \
  --baselines "${BASELINE_ARGS[@]}" \
  --epochs "${EPOCHS}" \
  --n_permutations "${N_PERMUTATIONS}" \
  --control_repeats "${CONTROL_REPEATS}" \
  --conditional_flow_lambda "${CONDITIONAL_FLOW_LAMBDA}" \
  --resume 1 \
  "${EXTRA_ARGS[@]}" &
PY_PID=$!
trap 'kill -USR1 "${PY_PID}" 2>/dev/null || true' USR1
set +e
wait "${PY_PID}"
STATUS=$?
if kill -0 "${PY_PID}" 2>/dev/null; then
  wait "${PY_PID}"
  STATUS=$?
fi
if [[ "${STATUS}" == "99" ]]; then
  echo "Checkpoint saved. Resubmit this job with the same settings to continue."
fi
exit "${STATUS}"
