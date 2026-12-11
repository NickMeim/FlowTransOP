#!/usr/bin/env bash
#SBATCH -p mit_normal_gpu
#SBATCH --mail-user=meimetis@mit.edu
#SBATCH --mail-type=ALL
#SBATCH -c 16
#SBATCH -n 1
#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=06:00:00
#SBATCH -J flowtransop-smoke
#SBATCH -o flowtransop_smoke_%j.out
#SBATCH -e flowtransop_smoke_%j.err

# Smoke-test the installable FlowTransOP package on SLURM.
#
# Submit from the repository root with:
#   sbatch learning/package_smoke_test.slurm.sh
#
# Useful overrides:
#   sbatch --export=ALL,INSTALL_REPRODUCE=0 learning/package_smoke_test.slurm.sh
#   sbatch --export=ALL,L1000_METHOD=simple-autotransop learning/package_smoke_test.slurm.sh
#   sbatch --export=ALL,L1000_METHOD=consensus-decoders learning/package_smoke_test.slurm.sh
#   sbatch --export=ALL,L1000_METHOD=hybrid-flowtransop,HYBRID_AGGREGATION=mean learning/package_smoke_test.slurm.sh
#   sbatch --export=ALL,RUN_L1000_SMOKE=0 learning/package_smoke_test.slurm.sh
#   sbatch --export=ALL,PYTHON_BIN=/path/to/python3.10 learning/package_smoke_test.slurm.sh
#
# If your cluster has a CPU-only partition, remove or edit the --gres line above
# and submit with MODEL_DEVICE=cpu, TRANSACT_BACKEND=cpu, TRANSACT_DEVICE=cpu.

set -euo pipefail

run_cmd() {
  echo
  echo "[$(date)] + $*"
  "$@"
}

resolve_repo_root() {
  repo_marker_ok() {
    [[ -f "$1/pyproject.toml" && -d "$1/src/flowtransop" ]]
  }

  is_slurm_spool_path() {
    case "$1" in
      /var/spool|/var/spool/*)
        return 0
        ;;
      *)
        return 1
        ;;
    esac
  }

  find_repo_root_from() {
    local start="$1"
    local dir

    [[ -z "${start}" || ! -d "${start}" ]] && return 1
    dir="$(cd "${start}" && pwd -P)" || return 1

    if is_slurm_spool_path "${dir}"; then
      return 1
    fi

    while [[ "${dir}" != "/" ]]; do
      if repo_marker_ok "${dir}"; then
        printf '%s\n' "${dir}"
        return 0
      fi
      dir="$(dirname "${dir}")"
      if is_slurm_spool_path "${dir}"; then
        return 1
      fi
    done

    return 1
  }

  local root
  local script_dir="<unavailable>"
  local current_dir="<unavailable>"

  current_dir="$(pwd -P 2>/dev/null || pwd)"

  if [[ -n "${REPO_ROOT:-}" ]]; then
    if root="$(find_repo_root_from "${REPO_ROOT}")"; then
      printf '%s\n' "${root}"
      return
    fi
  fi

  # Under SLURM, the submitted script may be copied into /var/spool/slurmd.
  # The submit directory is the reliable anchor when this is launched from
  # the repository root with:
  #   sbatch learning/package_smoke_test.slurm.sh
  if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    if root="$(find_repo_root_from "${SLURM_SUBMIT_DIR}")"; then
      printf '%s\n' "${root}"
      return
    fi
  fi

  if root="$(find_repo_root_from "${current_dir}")"; then
    printf '%s\n' "${root}"
    return
  fi

  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd -P || true)"
  if [[ -n "${script_dir}" ]] && root="$(find_repo_root_from "${script_dir}")"; then
    printf '%s\n' "${root}"
    return
  fi

  echo "ERROR: could not locate the FlowTransOP repository root." >&2
  echo "Submit from the repository root:" >&2
  echo "  sbatch learning/package_smoke_test.slurm.sh" >&2
  echo "or set REPO_ROOT=/path/to/FlowTransOP explicitly." >&2
  echo "Diagnostics:" >&2
  echo "  REPO_ROOT=${REPO_ROOT:-<unset>}" >&2
  echo "  SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-<unset>}" >&2
  echo "  pwd=${current_dir}" >&2
  echo "  BASH_SOURCE[0]=${BASH_SOURCE[0]}" >&2
  echo "  script_dir=${script_dir}" >&2
  exit 1
}

REPO_ROOT="$(resolve_repo_root)"
JOB_ID="${SLURM_JOB_ID:-local}"

SMOKE_ROOT="${SMOKE_ROOT:-${REPO_ROOT}/archived/flowtransop_smoke_${JOB_ID}}"
ENV_DIR="${ENV_DIR:-${SMOKE_ROOT}/venv}"
PYTHON_MODULE="${PYTHON_MODULE:-miniforge/24.3.0-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

RECREATE_ENV="${RECREATE_ENV:-1}"
RUN_L1000_SMOKE="${RUN_L1000_SMOKE:-1}"
INSTALL_REPRODUCE="${INSTALL_REPRODUCE:-${RUN_L1000_SMOKE}}"
L1000_METHOD="${L1000_METHOD:-hybrid-flowtransop}"
HYBRID_AGGREGATION="${HYBRID_AGGREGATION:-max}"

MODEL_DEVICE="${MODEL_DEVICE:-cuda}"
TRANSACT_BACKEND="${TRANSACT_BACKEND:-gpu}"
TRANSACT_DEVICE="${TRANSACT_DEVICE:-cuda}"

if [[ "${L1000_METHOD}" == "hybrid-flowtransop" ]]; then
  case "${HYBRID_AGGREGATION}" in
    max|mean|sum) ;;
    *)
      echo "ERROR: HYBRID_AGGREGATION must be one of: max, mean, sum" >&2
      echo "Received: ${HYBRID_AGGREGATION}" >&2
      exit 2
      ;;
  esac
fi

if [[ ! -f "${REPO_ROOT}/pyproject.toml" || ! -d "${REPO_ROOT}/src/flowtransop" ]]; then
  echo "ERROR: refusing to run because REPO_ROOT does not look like FlowTransOP." >&2
  echo "REPO_ROOT=${REPO_ROOT}" >&2
  echo "Expected files:" >&2
  echo "  ${REPO_ROOT}/pyproject.toml" >&2
  echo "  ${REPO_ROOT}/src/flowtransop" >&2
  exit 1
fi

case "${REPO_ROOT}" in
  /var/spool/*|/var/spool)
    echo "ERROR: refusing to use SLURM spool path as REPO_ROOT: ${REPO_ROOT}" >&2
    echo "Submit from the repository root or set REPO_ROOT explicitly." >&2
    exit 1
    ;;
esac

if [[ -n "${PYTHON_MODULE}" ]]; then
  if command -v module >/dev/null 2>&1; then
    if ! module load "${PYTHON_MODULE}"; then
      echo "ERROR: failed to load PYTHON_MODULE=${PYTHON_MODULE}." >&2
      echo "Set PYTHON_MODULE to a valid cluster module, set PYTHON_BIN to a Python >= 3.9 executable, or disable module loading with PYTHON_MODULE=''." >&2
      exit 1
    fi
  else
    echo "WARNING: module command is unavailable; using PYTHON_BIN=${PYTHON_BIN} without loading ${PYTHON_MODULE}."
  fi
fi

PYTHON_VERSION="$("${PYTHON_BIN}" - <<'PY'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
raise SystemExit(0 if sys.version_info >= (3, 9) else 1)
PY
)" || {
  echo "ERROR: FlowTransOP requires Python >= 3.9, but PYTHON_BIN=${PYTHON_BIN} is too old or unavailable." >&2
  echo "Current PYTHON_BIN version output: ${PYTHON_VERSION:-<unavailable>}" >&2
  echo "Load a newer Python module or submit with, for example:" >&2
  echo "  sbatch --export=ALL,PYTHON_BIN=/path/to/python3.10 learning/package_smoke_test.slurm.sh" >&2
  echo "You can also override PYTHON_MODULE, or disable module loading with PYTHON_MODULE=''." >&2
  exit 1
}

mkdir -p "${SMOKE_ROOT}/logs" "${SMOKE_ROOT}/results" "${SMOKE_ROOT}/chkpts"

echo "Repository root: ${REPO_ROOT}"
echo "Smoke-test root: ${SMOKE_ROOT}"
echo "Python executable: ${PYTHON_BIN}"
echo "Python version: ${PYTHON_VERSION}"
echo "Install reproduce extras: ${INSTALL_REPRODUCE}"
echo "L1000 smoke method: ${L1000_METHOD}"
echo "Hybrid pair/similarity aggregation: ${HYBRID_AGGREGATION}"

cd "${REPO_ROOT}"

if [[ "${RECREATE_ENV}" == "1" && -d "${ENV_DIR}" ]]; then
  rm -rf "${ENV_DIR}"
fi

if [[ ! -d "${ENV_DIR}" ]]; then
  run_cmd "${PYTHON_BIN}" -m venv "${ENV_DIR}"
fi

# shellcheck source=/dev/null
if ! source "${ENV_DIR}/bin/activate"; then
  echo "ERROR: failed to activate virtual environment at ${ENV_DIR}."
  echo "Refusing to continue, so pip installs cannot affect the base environment."
  exit 1
fi

hash -r
EXPECTED_ENV="$(cd "${ENV_DIR}" && pwd -P)"
ACTIVE_ENV="$(cd "${VIRTUAL_ENV:-/nonexistent-flowtransop-env}" 2>/dev/null && pwd -P || true)"
PYTHON_AFTER_ACTIVATE="$(command -v python || true)"

if [[ -z "${VIRTUAL_ENV:-}" || "${ACTIVE_ENV}" != "${EXPECTED_ENV}" ]]; then
  echo "ERROR: virtual environment activation sanity check failed."
  echo "Expected VIRTUAL_ENV: ${EXPECTED_ENV}"
  echo "Actual VIRTUAL_ENV: ${VIRTUAL_ENV:-<unset>}"
  echo "Refusing to continue, so pip installs cannot affect the base environment."
  exit 1
fi

case "${PYTHON_AFTER_ACTIVATE}" in
  "${ENV_DIR}/bin/python"|"${EXPECTED_ENV}/bin/python")
    ;;
  *)
    echo "ERROR: python after activation is not the virtualenv Python."
    echo "Expected Python under: ${EXPECTED_ENV}/bin"
    echo "Actual python: ${PYTHON_AFTER_ACTIVATE:-<not found>}"
    echo "Refusing to continue, so pip installs cannot affect the base environment."
    exit 1
    ;;
esac

run_cmd python -m pip install --upgrade pip setuptools wheel

if [[ "${INSTALL_REPRODUCE}" == "1" ]]; then
  run_cmd python -m pip install -e "${REPO_ROOT}[reproduce]"
else
  run_cmd python -m pip install -e "${REPO_ROOT}"
fi

run_cmd python - <<'PY'
import importlib.metadata as md
import flowtransop
print("flowtransop import OK")
print("installed version:", md.version("flowtransop"))
PY

run_cmd flowtransop --help
run_cmd flowtransop run-l1000 --help
run_cmd flowtransop train-archs4-fold --help
run_cmd flowtransop predict --help

if [[ "${RUN_L1000_SMOKE}" != "1" ]]; then
  echo "Skipping L1000 training smoke test because RUN_L1000_SMOKE=${RUN_L1000_SMOKE}."
  exit 0
fi

CMAP_FILE="${REPO_ROOT}/preprocessing/preprocessed_data/CellPairs/drug_landmarks.csv"

if [[ ! -f "${CMAP_FILE}" ]]; then
  echo "Skipping L1000 training smoke test: missing ${CMAP_FILE}"
  exit 0
fi

case "${L1000_METHOD}" in
  hybrid-flowtransop)
    PAIRED_PERCS_ROOT="${REPO_ROOT}/preprocessing/preprocessed_data/pairedPercs/"
    if [[ ! -d "${PAIRED_PERCS_ROOT}/sample_ratio_114" ]]; then
      echo "Skipping hybrid-flowtransop smoke test: missing ${PAIRED_PERCS_ROOT}/sample_ratio_114"
      exit 0
    fi

    run_cmd flowtransop run-l1000 \
      --repo-root "${REPO_ROOT}" \
      --method hybrid-flowtransop \
      --hybrid-aggregation "${HYBRID_AGGREGATION}" \
      --model-device "${MODEL_DEVICE}" \
      --transact-backend "${TRANSACT_BACKEND}" \
      --transact-device "${TRANSACT_DEVICE}" \
      --folders sample_ratio_114 \
      --data_root "${PAIRED_PERCS_ROOT}" \
      --cmap_file "${CMAP_FILE}" \
      --output_dir "${SMOKE_ROOT}/results/hybrid-flowtransop/" \
      --checkpoint_dir "${SMOKE_ROOT}/chkpts/hybrid-flowtransop" \
      --log_file "${SMOKE_ROOT}/logs/hybrid-flowtransop.log" \
      --resume 0 \
      --no_folds 1 \
      --epochs 1 \
      --batch_size_1 32 \
      --batch_size_2 32 \
      --batch_size_paired 2 \
      --encoder_1_hiddens 32 \
      --encoder_2_hiddens 32 \
      --decoder_1_hiddens 32 \
      --decoder_2_hiddens 32 \
      --latent_dim 8 \
      --schedule_step_enc 1
    ;;

  simple-autotransop|autotransop)
    CELLPAIRS_ROOT="${REPO_ROOT}/preprocessing/preprocessed_data/CellPairs/"
    if [[ ! -d "${CELLPAIRS_ROOT}/A375_HT29" ]]; then
      echo "Skipping simple-autotransop smoke test: missing ${CELLPAIRS_ROOT}/A375_HT29"
      exit 0
    fi

    run_cmd flowtransop run-l1000 \
      --repo-root "${REPO_ROOT}" \
      --method simple-autotransop \
      --model-device "${MODEL_DEVICE}" \
      --transact-backend "${TRANSACT_BACKEND}" \
      --transact-device "${TRANSACT_DEVICE}" \
      --data_root "${CELLPAIRS_ROOT}" \
      --cmap_file "${CMAP_FILE}" \
      --output_dir "${SMOKE_ROOT}/results/simple-autotransop/" \
      --checkpoint_dir "${SMOKE_ROOT}/chkpts/simple-autotransop" \
      --log_file "${SMOKE_ROOT}/logs/simple-autotransop.log" \
      --resume 0 \
      --save_models 0 \
      --n_pairs_list 1 \
      --n_repeats 1 \
      --no_folds 1 \
      --epochs 1 \
      --batch_size_1 32 \
      --batch_size_2 32 \
      --batch_size_paired 1 \
      --encoder_1_hiddens 32 \
      --encoder_2_hiddens 32 \
      --decoder_1_hiddens 32 \
      --decoder_2_hiddens 32 \
      --latent_dim 8 \
      --state_class_hidden 16 8 \
      --adv_class_hidden 16 8 \
      --adversary_steps 1 \
      --print_every 1 \
      --pretrained_adv_class ""
    ;;

  consensus-decoders)
    CELLPAIRS_ROOT="${REPO_ROOT}/preprocessing/preprocessed_data/CellPairs/"
    if [[ ! -d "${CELLPAIRS_ROOT}/A375_HT29" ]]; then
      echo "Skipping consensus-decoders smoke test: missing ${CELLPAIRS_ROOT}/A375_HT29"
      exit 0
    fi

    echo "Note: the consensus decoder script currently loops over five folds internally."
    run_cmd flowtransop run-l1000 \
      --repo-root "${REPO_ROOT}" \
      --method consensus-decoders \
      --model-device "${MODEL_DEVICE}" \
      --transact-backend "${TRANSACT_BACKEND}" \
      --transact-device "${TRANSACT_DEVICE}" \
      --folders A375_HT29 \
      --data_root "${CELLPAIRS_ROOT}" \
      --cmap_file "${CMAP_FILE}" \
      --output_dir "${SMOKE_ROOT}/results/consensus-decoders/" \
      --epochs 1 \
      --batch_size_1 32 \
      --batch_size_2 32 \
      --batch_size_paired 2 \
      --decoder_1_hiddens 32 \
      --decoder_2_hiddens 32 \
      --schedule_step_enc 1
    ;;

  *)
    echo "Unsupported L1000_METHOD=${L1000_METHOD}"
    echo "Use one of: hybrid-flowtransop, simple-autotransop, autotransop, consensus-decoders"
    exit 2
    ;;
esac

echo
echo "FlowTransOP package smoke test completed successfully."
echo "Outputs were written under: ${SMOKE_ROOT}"
