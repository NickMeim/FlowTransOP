#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --check SHA256SUMS
jobs=${MAX_CONCURRENT:-2}
[[ "$jobs" == 1 || "$jobs" == 2 ]] || { echo "MAX_CONCURRENT must be 1 or 2" >&2; exit 2; }
run=$(mktemp -d "$PWD/run.XXXXXX")
echo "Run directory: $run"
prep=$(sbatch --parsable --job-name=archs4_means --output="$run/means_%j.log" worker.slurm prepare "$run")
echo "Training means job: $prep"
array=$(sbatch --parsable --dependency="afterok:${prep%%;*}" --kill-on-invalid-dep=yes --job-name=archs4_expanded --gres=gpu:h200:1 --array="0-9%$jobs" --output="$run/score_%A_%a.log" worker.slurm evaluate "$run")
echo "Evaluation array: $array"
sbatch --dependency="afterok:${array%%;*}" --kill-on-invalid-dep=yes --job-name=archs4_collect --output="$run/collect_%j.log" worker.slurm collect "$run"
echo "Result after collection: $run/expanded_tenfold.zip"
