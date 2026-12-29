# Reproduce the FlowTransOP paper

Run commands from the repository root unless a command changes directories. The default study build combines five main figures and 32 supplementary figures. For the final statistics and Table S5, follow the [analysis commands](../benchmarks/manuscript_analysis/README.md). The [calibrated ARCHS4 guide](archs4.md) covers inference and refitting.

## Render the figures

Install the Python plotting dependencies with `python -m pip install -e ".[plotting]"`. Install R and the packages below. Cairo support is used for the Figure 3 PDF. On Windows, set the environment variable `RSCRIPT` to the full path of Rscript.exe if it is outside PATH.

```r
install.packages(c("tidyverse", "data.table", "ggpubr", "patchwork", "cowplot",
                   "rstatix", "lme4", "emmeans", "ggridges", "ggsignif"))
```

```bash
flowtransop plot-study --repo-root . --group all --out figures/rendered
```

`--group main` produces Figures 1–5. `--group supplement` produces S1–S28. The default `revised` group produces Figures 1–5 and S20–S28. Figures 1 and 2 are the editable final SVG schematics. They can be exported using Inkscape. The other main figures are rendered from data to PDF and PNG. The supplement assembler writes the statistical panels to `components/` and the numbered plates to the output directory. Font availability and panel spacing can affect the appearance across systems.

The following table lists the base workflow. For distributed inputs, the final rendering step replaces Figures 3, 5, S7–S9, S21, S23, S25, S26 and S28 and adds S29–S32 using [these source files](../benchmarks/manuscript_analysis/). Supplying a different `--source-data` directory runs only the base workflow so reference values cannot silently replace a custom refit. The optional Word builder below targets the older 28-panel templates.

| Figure | What is plotted | Numerical input or artwork | Code in postprocessing/ |
|---|---|---|---|
| 1–2 | Experimental settings and directional flows | `figures/schematics/`, with icon credits | Editable SVGs |
| 3A–B | Shared-feature cross-cell translation | `results/source_data/cross_cell/figure3{a,b}_banks.csv` | `plot_figure3.R` |
| 3C–D | A375–HT29 pair budgets | Fold scores, five-fold summary and `figure3d_direct_reference.csv` in the same directory | `plot_figure3.R` |
| 4 | Raw and training-mean-centered within-cell prediction | `within_cell/cell_means.csv`, `within_cell/bank_size/cell_curves.csv` under `results/source_data/` | `plot_l1000_panels.py` |
| 5A–D | Target gene means and total variances, species and tissue identity | `liver/moments.csv`, `species.csv`, `tissue_equal_weight.csv` | `plot_figure5.py` |
| 5E–H | Animal MAS and fibrosis predictions in three scoring spaces | `liver/animal_scores.csv`, with effect sizes and intervals in `contrasts.csv` | `plot_figure5.py` |
| S1 | Structural guidance ablation | Original cross-cell result CSVs under `results/` | `plot_supplementary_figure_s1_no_structural_guidance.R` |
| S2–S5 | STRUCTURE, heterogeneous panels, paired-flow and consensus-decoder controls | Original model and decoder result CSVs | `evaluate5folds.R`, `assemble_supplement.py` |
| S6 | Training and validation gene-pair correlations | `within_cell/gene_panel_correlations.csv` contains densities, quartiles, whiskers and counts by cell and split | `gene_panel_correlations.py`, `violin_summary.R`, `assemble_supplement.py` |
| S7–S8 | ARCHS4 cycle, symbol-matched gene and MMD comparisons | Fold CSVs under `archs4/evaluation/` | `plot_archs4_evaluation.R` |
| S9 | External liver reconstruction, MMD and centroid comparisons | Liver fold CSVs in the same directory | `plot_archs4_liver_evaluation.R` |
| S10 | GSE135251 human leave-one-out prediction | `archs4/evaluation/liver_mas_fibrosis_final_expression_mean/` | `plot_liver_mas_fibrosis_final_expression_mean.R` |
| S11–S19 | CPU/GPU agreement on experimental and simulated datasets | `results/GPU_vs_CPU*/` | `GPU_vs_CPU_implementation.R` |
| S20–S21 | Sample matching and target-bank size | `within_cell/sample_specificity/` and `cross_cell/cross_cell_curve_summary.csv` | `plot_l1000_panels.py` |
| S22–S23 | L1000 and ARCHS4 feature-order controls | `feature_order/l1000.csv` and `archs4.csv` | `plot_feature_order.py` |
| S24 | Synchronized H200 training time | `timing/per_task.csv`, 480 tasks | `plot_l1000_panels.py` |
| S25–S26, S28 | Weighted target references against cross-cell comparators | `cross_cell/S1_banks.csv`, `S3_cross_cell_banks.csv`, `S4_banks.csv`, respectively | `plot_l1000_panels.py` |
| S27 | Random disjoint landmark panels by cell line | Same two within-cell tables as Figure 4 | `plot_l1000_panels.py` |

## Rebuild the clean Word files

Run the figure command with `--group all` first. To refresh existing Word files, supply `FlowTransOP_manuscript_clean.docx` and `FlowTransOP_supplement_clean.docx` in one directory. Use the clean copies with five embedded main figures and 28 embedded supplementary figures. The journal upload manuscript has separate TIFFs and lacks the five image frames this command requires. The Word templates are optional for reproducing the plots and are excluded from Git.

The builder keeps the text, legends, bibliography fields, equations and Word layout and replaces the statistical plots in the existing figure frames. It keeps the approved embedded schematics for Figures 1 and 2 by default. Pass `--inkscape /path/to/inkscape` to export the editable SVGs into those frames as well. Supplementary panels rebuilt from the original statistical scripts can differ in spacing from the typeset proof.

```bash
python postprocessing/build_clean_documents.py --templates /path/to/clean-word-files --figures figures/rendered --out figures/rendered/documents
```

## Use the supplementary data archives

The two companion ZIP archives can be distributed as release assets. Their SHA-256 digests are recorded in [study_data.sha256](study_data.sha256). The L1000 archive contains both original processed expression matrices. The ARCHS4 evaluation archive contains the specimen- and fold-level evaluation return, target gene moments, fold training means, feature-order results and animal contrasts. The full model ensemble is distributed separately through [Zenodo](https://doi.org/10.5281/zenodo.20434738).

Place both ZIPs in the repository root. To install the L1000 matrices and regenerate the revised liver source data without refitting a model:

```bash
sha256sum -c docs/study_data.sha256
mkdir -p results/benchmarks/inputs results/benchmarks/archs4-archive
unzip FlowTransOP-L1000-inputs.zip -d results/benchmarks/inputs
python preprocessing/prepare_l1000.py results/benchmarks/inputs
ARCHIVE="$PWD/results/benchmarks/archs4-archive"
unzip FlowTransOP-ARCHS4-evaluation.zip -d "$ARCHIVE"
python postprocessing/summarize_archs4.py "$ARCHIVE/expanded_tenfold.zip" --out "$ARCHIVE/summary"
python postprocessing/collect_study_data.py liver --tenfold "$ARCHIVE/summary/tenfold_source_tables.zip" --moments "$ARCHIVE/target_moments.zip" --interventions "$ARCHIVE/mash_intervention_results.zip" --orders "$ARCHIVE/archs4_feature_order_full_results.zip" --check-published --out results/benchmarks/source_data
python postprocessing/summarize_liver_moments.py --moments "$ARCHIVE/target_moments.zip" --training "$ARCHIVE/target_training_means.zip" --out results/benchmarks/source_data/liver
```

## Refit the L1000 benchmarks

Install `.[reproduce]` for training. The repository includes the paired-budget split CSVs, the frozen within-cell manifest and both job schedules. The two large expression matrices are external inputs. Use the companion archive above or supply the two original files from the AutoTransOP processed data distribution. The upstream preprocessing scripts and raw-data references are in [OmicTranslationBenchmark](https://github.com/Lauffenburger-Lab/OmicTranslationBenchmark).

```bash
python preprocessing/prepare_l1000.py /path/to/OmicTranslationBenchmark/preprocessing/preprocessed_data
```

| Original file | Installed under preprocessing/preprocessed_data/CellPairs | Use |
|---|---|---|
| all_cmap_landmarks.csv | drug_landmarks.csv | 978 landmark genes, shared-gene benchmarks and S6 |
| cmap_all_genes_q1_tas03.csv | cmap_all_genes_q1_tas03.csv | 13,699 profiles on 10,086 ordered genes for the revised within-cell task schedule |

The frozen within-cell schedules are ready to use. To validate their 1,120 tasks after installing the matrices, run the checker from `learning/`. To reconstruct the schedules, run the preprocessing command from the repository root. It reads the original cell-line splits and random gene partitions and writes the new manifests under `results/benchmarks/rebuilt_inputs/`.

```bash
(cd learning && python check_revision_upload.py)
python preprocessing/prepare_revision_inputs.py --expression preprocessing/preprocessed_data/CellPairs/cmap_all_genes_q1_tas03.csv --out results/benchmarks/rebuilt_inputs
```

For the original cross-cell models, decoder controls and CPU/GPU simulations, follow the [training and preprocessing commands](historical_workflows.md). Figure 3 uses the archived **sum** hybrid at the pair budgets plotted. The general-purpose package retains `max`, `mean` and `sum`; its default is `max`. The extreme and ratio budgets use different training and validation cohorts. The one-, two- and three-pair settings have no published consensus-decoder fit.

```bash
python benchmarks/run_cross_cell_reference_banks.py
python benchmarks/audit_low_pair_baselines.py
python benchmarks/run_low_pair_consensus.py
python benchmarks/plot_cross_cell_revision.py
```

For Figure 3C and D, `audit_low_pair_baselines.py` combines the five training and validation pair lists in `A375_HT29/sample_len1968` and deduplicates the two signature IDs jointly. Direct translation uses the observed source profile as the target prediction. The dashed line is one Pearson correlation pooled over all 406 unique pairs and 978 shared landmark genes (r = 0.460). It describes the full cohort. Only fitted models use budget-specific validation means and standard errors. The fold-specific direct translation scores remain in the data tables for auditing and do not enter the plot.

The consensus runner fits all 30 ratio folds at 1,000 epochs by default. From `learning/`, `sbatch --array=0-29 figure3d_consensus.slurm` distributes those fits. Run the final plotting command after the fit array completes. Scores and fold membership hashes are written to `results/benchmarks/cross_cell_revision/`.

The within-cell study uses 480 first-wave and 640 additional feature-panel tasks. Both run five folds in each of 16 cell lines. Within a task, reference and shuffled-X fits share the original split. Ten-order controls are limited to the designated tasks. All production runs use the frozen job list and paper epoch settings. Use a fresh results directory when changing the code or settings.

```bash
cd learning
mkdir -p logs
python run_revision_wave_a.py --wave a --mode dry-run --index 0
sbatch --export=ALL,MODE=train --array=0-479 revision_wave_a_full.slurm
sbatch --export=ALL,MODE=train --array=0-639 revision_wave_b.slurm
cd ..
```

Submit from an activated environment on a cluster with CUDA. Select your account, GPU resource and concurrency cap according to your allocation. Without SLURM, call `run_revision_wave_a.py --wave a|b --mode train --index INDEX` for each corresponding index from `learning/`. Historical timing in S24 comes from the synchronized events recorded by the first-wave runner.

After both waves complete, archive the first-wave inputs and results with their relative paths. The second-wave exporter checks the 640 completed tasks and includes their held-out predictions. First-wave retention discards unused checkpoint payloads before aggregation.

```bash
mkdir -p results/benchmarks
tar -czf results/benchmarks/wave_a_results.tar.gz preprocessing/preprocessed_data/revision_inputs_v1/manifest.json preprocessing/preprocessed_data/revision_inputs_v1/wave_a_jobs.json results/revision_wave_a_initial/training
python learning/wave_b_status.py --archive results/benchmarks/wave_b_heldout_results.tar.gz
python benchmarks/retain_wave_a.py
python benchmarks/analyze_wave_a.py
python benchmarks/audit_wave_b.py
python benchmarks/plot_combined_within_cell.py
python benchmarks/run_wave_a_bank.py --wave a
python benchmarks/run_wave_a_bank.py --wave b
python benchmarks/summarize_wave_a_bank.py --combined
python benchmarks/analyze_sample_specificity.py
python benchmarks/summarize_wave_a_timing.py
python postprocessing/collect_study_data.py l1000 --runs results/benchmarks --out results/benchmarks/source_data
python postprocessing/gene_panel_correlations.py --out results/benchmarks/source_data/within_cell
```

Repeat-level scores, directional sample-matching statistics and reference-bank summaries are distributed as compressed CSVs under `results/source_data/within_cell/`. Average feature repeats within cell, fold and direction before taking the cell-level summaries for Figure 4. The 16 cells are the observations in each box.

## Recompute ARCHS4 and the MASH case study

Use the [ARCHS4 preparation, model training and original evaluation commands](historical_workflows.md) to create the training matrices, fold indices, external liver matrices and the two normal directional checkpoints per fold. Preserve native gene and sample order. Use the [calibrated record](https://doi.org/10.5281/zenodo.25690288) for fold-specific inference and the [original record](https://doi.org/10.5281/zenodo.20434738) for full-data animal scoring. The ten CV fits used for Figure 5A–D and S23 are distinct model files. Exact historical replay also depends on the archived ARCHS4 snapshot and split membership.

Set `ARCH` to an absolute path containing `models/`, `preprocessed/`, `splits/` and `evaluation/`. The following Bash commands show dependencies in execution order. Each fold and each order fit can run as an independent array task after preparation.

```bash
ARCH="$PWD/archs4"
RUN="$PWD/results/benchmarks/archs4"
python learning/archs4_liver/expanded.py prepare --root "$ARCH" --run "$RUN"
for f in $(seq 0 9); do
  python learning/archs4_liver/expanded.py evaluate --root "$ARCH" --run "$RUN" --fold "$f"
  python learning/archs4_liver/target_moments.py --root "$ARCH" --out "$RUN/moments" --fold "$f"
done
python learning/archs4_liver/expanded.py collect --root "$ARCH" --run "$RUN"
python postprocessing/summarize_archs4.py "$RUN/expanded_tenfold.zip" --out "$RUN/summary"
for i in $(seq 0 59); do
  python learning/archs4_feature_order/full.py --root "$ARCH" --means "$RUN" --task "$i" --out "$RUN/orders/task_$i"
done
python learning/archs4_feature_order/collect.py "$RUN/orders"
python learning/mash/run.py --device cuda --data_dir "$ARCH" --out_dir "$RUN/mash"
python postprocessing/collect_study_data.py liver --tenfold "$RUN/summary/tenfold_source_tables.zip" --moments "$RUN/moments" --interventions "$RUN/mash/mash_intervention_results.zip" --orders "$RUN/orders/archs4_feature_order_full_results.zip" --out results/benchmarks/source_data
python postprocessing/summarize_liver_moments.py --moments "$RUN/moments" --training "$RUN" --out results/benchmarks/source_data/liver
flowtransop plot-study --source-data results/benchmarks/source_data --group all --out figures/rendered/refit
```

For a replay with the archived CV checkpoints, add `--check-published` to the liver collection command to check all 160 Figure 5A–B correlations. The moment summary also writes the 240 centering comparisons and the between-input share of translated variance by fold and target.

The frozen specimen panel and atlas accessions are under `learning/archs4_liver/`. Preparation looks up their positions in the supplied matrices and reconstructs training means from fold assignments. The archived linked-study exposure table records which studies contributed training rows. Target-moment correlations use all native target genes. Total predictive variance is the mean conditional decoder variance plus the between-input variance of the conditional means. S23 uses the two fixed mouse permutations and evaluates all fitted orders on the same external samples.

The animal scorer reuses the ten-member full-data ensemble and the two human PLSR fits. Before writing the additional treatment results, it compares the original mouse scores to their stored values. The outputs retain the shared vehicle group, treatment and control counts, matched-gene contrast changes and animal-bootstrap intervals. Large prediction matrices, checkpoints and run archives stay outside Git. To check the files selected for a commit, run `python scripts/check_git_sizes.py`.
