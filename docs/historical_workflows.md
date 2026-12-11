# Original training and evaluation workflows

Most scripts assume they are run from `learning/`, because paths are written
relative to that folder, e.g. `../archs4`, `../results`, and `../postprocessing`.

### 1. L1000 Benchmark Data

The L1000 experiments in the active manuscript pipeline use
AutoTransOP-compatible processed L1000 matrices, cell-line task definitions, and
fold splits under:

```text
preprocessing/preprocessed_data/CellPairs/
preprocessing/preprocessed_data/SameCellimputationModel/
preprocessing/preprocessed_data/SameCellimputationModel/bracketed_difficulty/
```

`preprocessing/preProcessL1000DrugData.R` creates older pair, triplet, and
quadruplet split files, but those exact artifacts are not referenced by the
current learning or postprocessing scripts. Treat it as a legacy/optional helper
rather than a required manuscript reproduction step. See
`../preprocessing/readme.md` for the details.

### 2. L1000 Benchmark Models

Run these from `learning/`. The manuscript-scale jobs were run through SLURM,
and the `.sh` files in `learning/` are SLURM submission scripts. Use `sbatch`
for reproducing the study; direct Python commands are mainly useful for small
debugging runs or when adapting the workflow to another scheduler.
For compact commands shown with `sbatch --wrap`, use the same resource requests
and environment activation used in the checked-in SLURM wrappers on your cluster.

```bash
cd learning

# Shared-feature cell-line benchmark
sbatch cell_pairs_benchmark.sh

# Optional Supplementary Figure S1 ablation:
# shared-feature FlowTransOP with structural guidance disabled
sbatch supplementary_figure_s1_no_structural_guidance.sh

# Optional reverse direction for the same S1 ablation if flow21 outputs are missing
sbatch supplementary_figure_s1_no_structural_guidance_reverse.sh

# Low-pair and extremely-low-pair benchmarks
sbatch low_percentage_of_pairs.sh
sbatch extremely_low_percentage_of_pairs.sh
sbatch pairedFlow_low_percentage_of_pairs.sh
sbatch pairedFlow_low_percentage_of_pairs_extreme.sh

# Distinct-feature benchmarks and decoder-only baselines
sbatch OneCell_differentInputs_benchmark.sh
sbatch decoders_only_imputedGenes.sh
sbatch subsetting_decoders_only.sh
```

Outputs are written under `results/` and summarized by the plotting scripts in
`postprocessing/`. The S1 ablation writes
`results/FlowMatch_no_structural_guidance/`; compare it against the main
`results/AutoTransOP_CellPairs/` run when assembling the no-structural-guidance
supplementary panel.

The installable package also exposes a convenience wrapper for the main L1000
choices discussed in the manuscript:

```bash
flowtransop run-l1000 --repo-root . --method consensus-decoders
flowtransop run-l1000 --repo-root . --method hybrid-flowtransop
flowtransop run-l1000 --repo-root . --method simple-autotransop
```

Use `--method consensus-decoders` when you want the consensus-space decoder
baseline, `--method hybrid-flowtransop` when you want the pair-and-similarity
FlowTransOP variant, and `--method simple-autotransop` when you want the
AutoTransOP/CPA-style baseline. Extra arguments are passed through to the
selected script, for example `--output_dir`, `--epochs`, `--folders`, or
checkpoint/log options supported by that script.

The standard hybrid uses `--hybrid-aggregation max` by default. This combines
the exact known-pair matrix and the TRANSACT-derived approximate similarity
matrix by taking the elementwise maximum. Users can instead pass
`--hybrid-aggregation mean` or `--hybrid-aggregation sum` when they want to test
average or additive pair/similarity aggregation.

**Important AutoTransOP note:** AutoTransOP hyperparameters are very important
and the method can be highly sensitive. Whether to use mutual information,
cosine distance, Euclidean distance, and/or prior/adversarial discriminators as
proposed in the original publication is a modeling choice that users must
customly re-adjust for their own data, paired-sample regime, and feature space.
The checked-in defaults should not be treated as universally optimal.
The AutoTransOP wrapper here is a light implementation for very fast
benchmarking and may have lower performance than a fully tuned run; use the
full package at
[Lauffenburger-Lab/OmicTranslationBenchmark](https://github.com/Lauffenburger-Lab/OmicTranslationBenchmark)
for the complete AutoTransOP benchmark implementation.

### 3. ARCHS4 Download, Splits, and Preprocessing

Run from `learning/` using the SLURM wrappers:

```bash
sbatch retrieve_ARCHS4.sh
sbatch preprocess_ARCHS4.sh
sbatch mouse_preprocess.sh
```

This creates or expects:

```text
archs4/human_gene_v2.latest.h5
archs4/mouse_gene_v2.latest.h5
archs4/splits/
archs4/preprocessed/
```

For resumable/preemptable mouse preprocessing, use
`sbatch mouse_preprocess_preemptable.sh`.

### 4. ARCHS4 Cross-Validation Training

For each fold, train human-to-mouse first, then mouse-to-human. The manuscript
models were trained through SLURM:

```bash
sbatch --array=0-9 ARCHS4_train_CV.sh
```

The reverse-direction script can be submitted analogously if it is not included
in the local scheduler wrapper:

```bash
sbatch --array=0-9 --wrap='python train_ARCHS4_fold_m2h.py --fold ${SLURM_ARRAY_TASK_ID}'
```

The CV checkpoints are written to `archs4/models/`:

```text
fold_{fold}_normal.pt
fold_{fold}_permuted.pt
fold_{fold}_normal_m2h.pt
fold_{fold}_permuted_m2h.pt
```

### 5. ARCHS4 Evaluation

Run per fold through SLURM:

```bash
sbatch --array=0-9 evaluate_translation.sh
sbatch --array=0-9 --wrap='python evaluate_expression_mmd_archs4.py --fold ${SLURM_ARRAY_TASK_ID}'
sbatch --array=0-9 --wrap='python evaluate_liver.py --fold ${SLURM_ARRAY_TASK_ID}'
```

These write CSV outputs to `archs4/evaluation/`.

### 6. Full ARCHS4 Ensemble and MASH Scoring

The final MASH case study uses full-data ensemble models. Submit the ensemble
array through SLURM:

```bash
sbatch --array=0-9 ARCHS4_train_full_ensemble.sh
```

Then score the liver MASH/fibrosis studies:

```bash
sbatch score_liver_mas_fibrosis_final_expression_mean.sh
```

Outputs are written to:

```text
archs4/evaluation/liver_mas_fibrosis_final_expression_mean/
```

This script imports shared scoring helpers from `learning/score_liver_mas_fibrosis.py`;
keep that helper alongside the final scoring script when recreating the case
study.

### CPU/GPU concordance for S11–S19

From `learning/`, run the three experimental-data comparisons and the synthetic-data comparison. The script arguments set the sample sizes, feature dimensions and output directories. The GPU and CPU alignment paths are called independently in these experiments.

```bash
python InitialAligner_GPUvsCPU_celline_pairs.py
python InitialAligner_GPUvsCPU_celline_pairs_random_subsampling.py
python InitialAligner_GPUvsCPU_sameCell_diffInput.py
python InitialAligner_GPUvsCPU_random_data.py
```

### 7. Plotting

Run from `postprocessing/`:

```bash
Rscript evaluate5folds.R
Rscript LowPairsPerformance.R
Rscript DifferentInputsPerformanceBracketed.R
Rscript GPU_vs_CPU_implementation.R

Rscript plot_archs4_evaluation.R
Rscript plot_archs4_liver_evaluation.R
Rscript plot_liver_mas_fibrosis_final_expression_mean.R
```

ARCHS4 figures are written under:

```text
archs4/evaluation/figures_flowtransop/
archs4/evaluation/figures_liver/
archs4/evaluation/liver_mas_fibrosis_final_expression_mean/figures/
```
