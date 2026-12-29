# FlowTransOP

[![bioRxiv](https://img.shields.io/badge/bioRxiv-10.64898%2F2026.05.27.728305-B31B1B.svg)](https://doi.org/10.64898/2026.05.27.728305)


[![Default calibrated ARCHS4 weights](https://zenodo.org/badge/DOI/10.5281/zenodo.25690288.svg)](https://doi.org/10.5281/zenodo.25690288)

GitHub repository accompanying the manuscript:

> FlowTransOP: Distributional Translation of Omics Signatures via Constrained Deep Flow Matching
>
> Nikolaos Meimetis<sup>1,*</sup>; Trong Nghia Hoang<sup>2,&dagger;</sup>; Sara Magliacane<sup>3,4,&dagger;</sup>; & Douglas A. Lauffenburger<sup>1</sup>.
>
> 1. Department of Biological Engineering, Massachusetts Institute of Technology, Cambridge, MA, 02139, USA
> 2. School of Electrical Engineering and Computer Science, Washington State University, Pullman, WA, 99164-236, USA
> 3. Informatics Institute, University of Amsterdam, Amsterdam, The Netherlands
> 4. Saarland Informatics Campus, Saarland University, Saarbr&uuml;cken, Germany
>
> &dagger; These authors contributed equally.
>
> \* Corresponding author, meimetis@mit.edu & nmeimetis97@gmail.com
>
> Manuscript: [https://doi.org/10.64898/2026.05.27.728305](https://doi.org/10.64898/2026.05.27.728305)
>
> Default calibrated ARCHS4 weights: [https://doi.org/10.5281/zenodo.25690288](https://doi.org/10.5281/zenodo.25690288)

## Start here

- [Use the package](docs/benchmarking.md) for your own profiles or benchmarks.
- [Reproduce the figures and statistics](docs/reproduction.md) from the included tables without downloading weights.
- [Run ARCHS4 inference or refit the calibrated flows](docs/archs4.md). Version 0.2.0 defaults to calibrated native-order folds. See [original weights](#original-uncalibrated-weights) for the intervention ensemble.

## Abstract

FlowTransOP is a framework for distributional translation of omics signatures
between biological domains when paired samples and one-to-one feature maps are
limited or absent. The repository contains the analyses for the manuscript,
including L1000 benchmarks, ARCHS4 mouse-human training, cross-validation, liver
evaluation, MASH case-study scoring, and plotting.

Use the [package and custom benchmarking guide](docs/benchmarking.md) to evaluate your own profiles or predictions. To regenerate the paper, start with the [figure-by-figure reproduction guide](docs/reproduction.md). It includes a figure-only workflow using the distributed source data and the steps to rebuild the underlying results from training inputs.

## Repository Layout

```text
FlowTransOP/
  README.md                         Repository-level reproduction guide
  pyproject.toml                    Installable package metadata
  src/flowtransop/                  Lightweight package and CLI
  benchmarks/                       Reference banks, fold aggregation and sample matching
  results/source_data/              Numerical inputs to the clean manuscript figures
  learning/                         Python training, evaluation, scoring scripts
  preprocessing/                    L1000 preprocessing scripts
  postprocessing/                   R/Python scripts for statistics and plots
  results/                          L1000 benchmark outputs
  archs4/                           ARCHS4 raw/preprocessed data, models, evaluations
  figures/                          Supplementary/supporting figure outputs
```

## Install

Create an isolated environment with Python 3.9 or newer. The package smoke test
has been run successfully on SLURM with Python 3.10.14. Some clusters still
default to older Python versions such as 3.6; in that case, load a newer Python
module or pass an explicit Python executable before creating the environment.

For package import, CLI help, and checkpoint inference:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
```

For the manuscript reproduction wrappers, L1000 smoke training, ARCHS4
training/evaluation, plotting support, and scripts that import packages such as
`statsmodels`, install the reproduction extras instead:

```bash
python -m pip install -e ".[reproduce]"
```

GPU-enabled PyTorch is strongly recommended for training. The package wrappers
default to CUDA/GPU for both the model and the TRANSACT/pre-alignment backend,
while exposing separate switches for users who want one of those stages on CPU.

For plotting, install R and the R packages used by `postprocessing/`:

```r
install.packages(c(
  "tidyverse", "ggplot2", "ggpubr", "patchwork", "cowplot",
  "rstatix", "lme4", "emmeans", "ggridges", "ggsignif"
))
```

## Validate Installation

After installation, confirm that the command-line interface is available:

```bash
flowtransop --help
flowtransop run-l1000 --help
flowtransop train-archs4-fold --help
flowtransop predict --help
```

On a SLURM cluster, the repository includes a package smoke test that creates an
isolated virtual environment, installs the package, checks the CLI, and runs a
short L1000 training workflow with fast parameters:

```bash
sbatch learning/package_smoke_test.slurm.sh
```

The smoke test writes into `archived/flowtransop_smoke_${SLURM_JOB_ID}/`. It
requires Python >= 3.9, refuses to continue if the virtual environment fails to
activate, and installs `.[reproduce]` by default when `RUN_L1000_SMOKE=1`.
Useful overrides are:

```bash
# Install and CLI checks only
sbatch --export=ALL,RUN_L1000_SMOKE=0 learning/package_smoke_test.slurm.sh

# Reuse an existing smoke-test virtual environment
sbatch --export=ALL,RECREATE_ENV=0 learning/package_smoke_test.slurm.sh

# Use a cluster-specific Python module or executable
sbatch --export=ALL,PYTHON_MODULE=python/3.10 learning/package_smoke_test.slurm.sh
sbatch --export=ALL,PYTHON_MODULE='',PYTHON_BIN=/path/to/python3.10 learning/package_smoke_test.slurm.sh

# GPU smoke test for AutoTransOP through the package
sbatch --export=ALL,L1000_METHOD=simple-autotransop,MODEL_DEVICE=cuda,TRANSACT_BACKEND=gpu,TRANSACT_DEVICE=cuda learning/package_smoke_test.slurm.sh

# GPU smoke test for consensus-space decoders through the package
sbatch --export=ALL,L1000_METHOD=consensus-decoders,MODEL_DEVICE=cuda,TRANSACT_BACKEND=gpu,TRANSACT_DEVICE=cuda learning/package_smoke_test.slurm.sh

# Hybrid FlowTransOP smoke test with a non-default pair/similarity aggregation
sbatch --export=ALL,L1000_METHOD=hybrid-flowtransop,HYBRID_AGGREGATION=mean,MODEL_DEVICE=cuda,TRANSACT_BACKEND=gpu,TRANSACT_DEVICE=cuda learning/package_smoke_test.slurm.sh
```

## Package CLI

After `pip install -e .`, inference commands and help pages can be called with
`flowtransop`. For commands that delegate to the original manuscript training or
evaluation scripts, use `pip install -e ".[reproduce]"`. The package exposes
model and TRANSACT/pre-alignment device choices separately:

The L1000 wrapper is installed by default with the package and includes the
three main manuscript options:

| Method argument | Workflow |
| --- | --- |
| `--method hybrid-flowtransop` | Standard hybrid FlowTransOP using known paired-condition indicators plus TRANSACT pre-aligned similarity. The default aggregation is `--hybrid-aggregation max`, the package default. Figure 3 uses the sum-aggregation result files. |
| `--method simple-autotransop` or `--method autotransop` | AutoTransOP/CPA-style baseline. The CLI prints a hyperparameter-sensitivity warning when this is run. |
| `--method consensus-decoders` | Consensus-space decoder baseline. |

**AutoTransOP implementation note:** the AutoTransOP wrapper in this repository
is a light implementation intended for very fast benchmarking and may have
lower performance than a fully tuned AutoTransOP run. The full AutoTransOP
benchmark package is available at
[Lauffenburger-Lab/OmicTranslationBenchmark](https://github.com/Lauffenburger-Lab/OmicTranslationBenchmark).

```bash
flowtransop train-archs4-fold --repo-root . --fold 0 --direction h2m \
  --model-device cuda --transact-backend gpu --transact-device cuda
flowtransop train-archs4-fold --repo-root . --fold 0 --direction m2h \
  --model-device cuda --transact-backend gpu --transact-device cuda
flowtransop train-archs4-ensemble --repo-root . --ensemble-id 0 --fold 0 \
  --model-device cuda --transact-backend gpu --transact-device cuda
flowtransop evaluate-archs4-fold --repo-root . --fold 0 --include-liver
```

L1000 method wrappers are also available:

```bash
flowtransop run-l1000 --repo-root . --method consensus-decoders
flowtransop run-l1000 --repo-root . --method hybrid-flowtransop
flowtransop run-l1000 --repo-root . --method simple-autotransop
```

For the standard hybrid, exact paired-condition matches are encoded in `C` and
approximate relationships from the pre-aligned TRANSACT space are encoded in
`C_pre`. By default, FlowTransOP combines them elementwise with
`--hybrid-aggregation max`, preserving exact known-pair signal while allowing
TRANSACT similarity to guide non-identical or partially matched samples:

```bash
flowtransop run-l1000 --repo-root . --method hybrid-flowtransop --hybrid-aggregation max
flowtransop run-l1000 --repo-root . --method hybrid-flowtransop --hybrid-aggregation mean
flowtransop run-l1000 --repo-root . --method hybrid-flowtransop --hybrid-aggregation sum
```

## Calibrated ARCHS4 inference

[Download the calibrated weights from Zenodo](https://doi.org/10.5281/zenodo.25690288) or use the package below. A single fold requires about 3.5 GB. Both commands default to the calibrated model. See [input preparation](docs/archs4.md#predict) for gene ordering and normalization.

```bash
flowtransop download-archs4 --ensemble-ids 0
flowtransop predict-archs4-ensemble --ensemble-ids 0 --direction m2h --input-npy mouse.npy --output-npy human.npy
```

Omit `--ensemble-ids 0` from both commands to average all ten folds (about 35 GB of weights). For held-out evaluation select the assigned fold.

## Original uncalibrated weights

[![Original ARCHS4 ensemble models DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20434738.svg)](https://doi.org/10.5281/zenodo.20434738)

The [original full-data ensemble](https://doi.org/10.5281/zenodo.20434738) was used for Figure 5E-H and the MASH intervention analysis. To reproduce that analysis, download the original weights and select them explicitly.

```bash
flowtransop download-archs4 --variant original
flowtransop predict-archs4-ensemble --variant original --direction m2h --input-npy mouse.npy --output-npy human_original.npy
```

The package also exposes a fine-tuning entry point for users who have the
preprocessed ARCHS4 matrices and want to continue from one original full-data ensemble
member:

```bash
flowtransop finetune-archs4-ensemble \
  --repo-root . \
  --archs4-dir archs4 \
  --ensemble-id 0 \
  --epochs 5 \
  --output-model-dir archs4/models_finetuned
```

Fine-tuned checkpoints are written to a separate directory by default
(`archs4/models_finetuned`) so the original pretrained weights are not
overwritten.

To run model code on GPU but expose CPU TRANSACT/pre-alignment settings:

```bash
flowtransop train-archs4-fold --repo-root . --fold 0 --direction h2m \
  --model-device cuda --transact-backend cpu --transact-device cpu
```

Python users can choose the TRANSACT backend independently as well:

```python
from flowtransop import RuntimeBackends, load_transact_backend

backends = RuntimeBackends(model_device="cuda", transact_backend="cpu", transact_device="cpu")
transact = load_transact_backend(repo_root=".", backends=backends)
Z_source, Z_target, tau, model = transact.align(X_source, X_target)
```

Python users can download and load a calibrated fold directly:

```python
from flowtransop import download_archs4, load_archs4_ensemble

download_archs4(ensemble_ids="0")
ensemble = load_archs4_ensemble(ensemble_ids="0")
translated = ensemble.translate(mouse_expression, direction="m2h")
```

For an explicitly selected original checkpoint, use the low-level command:

```bash
flowtransop predict \
  --normal-checkpoint archs4/models/full_ensemble_0_normal.pt \
  --m2h-checkpoint archs4/models/full_ensemble_0_normal_m2h.pt \
  --direction h2m \
  --input-npy path/to/preprocessed_human_samples.npy \
  --output-npy translated_mouse_expression.npy
```

Inputs must already be normalized and feature-ordered like the matrices used
for training.

## Original fold training and evaluation

From the repository root:

```bash
python -m pip install -e ".[reproduce]"

flowtransop train-archs4-fold --repo-root . --fold 0 --direction h2m \
  --model-device cuda --transact-backend gpu --transact-device cuda
flowtransop train-archs4-fold --repo-root . --fold 0 --direction m2h \
  --model-device cuda --transact-backend gpu --transact-device cuda

flowtransop evaluate-archs4-fold --repo-root . --fold 0 --include-liver

flowtransop predict \
  --normal-checkpoint archs4/models/fold_0_normal.pt \
  --m2h-checkpoint archs4/models/fold_0_normal_m2h.pt \
  --direction m2h \
  --input-npy archs4/preprocessed/mouse_test_X.npy \
  --output-npy archs4/evaluation/example_m2h_prediction.npy
```

## Manuscript figures and source data

For the updated benchmark figures and the calibrated ARCHS4 analysis, use the [revised figure and statistics instructions](benchmarks/manuscript_analysis/README.md). These replace the earlier versions of Figures 3 and 5, S7 to S9, S21, S23, S25, S26 and S28 and add S29 to S32 and Table S5.

From the repository root, render the earlier five main figures and S1–S28 with the following command after installing the Python and R dependencies in the [reproduction guide](docs/reproduction.md).

```bash
flowtransop plot-study --repo-root . --group all --out figures/rendered
```

The [figure index and commands](docs/reproduction.md) map each figure to its input tables, plotting code and upstream fits. The [source tables](results/source_data/) include fold scores, cell-level summaries, feature-order comparisons, tissue and species readouts and animal-level PLSR scores. The [custom benchmarking guide](docs/benchmarking.md) covers training on your own panels and evaluating predictions from any model.
