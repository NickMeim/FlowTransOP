# ARCHS4 fold-0 centering pilot

Upload `archs4_fold0_pilot_v1.zip` to `/home/meimetis/meimetis/FlowTransOP/`. From the cluster login node, run

```bash
cd /home/meimetis/meimetis/FlowTransOP
unzip -n archs4_fold0_pilot_v1.zip
cd archs4_fold0_pilot_v1
sbatch fold0_pilot.slurm
```

Use the extracted package directory as the submission directory. Slurm returns a job ID. The combined stdout/stderr file is `archs4_fold0_<jobID>.log` in that directory. The job verifies the packaged files, loads the project's `miniforge/24.3.0-0` module and `nikos` environment, and runs the small regression checks on the allocated compute node. The request is one H200, eight CPUs, 64 GB RAM and six hours. The time limit allows for shared filesystem reads.

## What the job runs

1. Check the split JSONs, physical train/validation row indices, ordered sample accessions and gene arrays against both cohorts and the archived 15,666-pair symbol/index table. Read the original per-sample and summary performance CSVs, and check HDF5 metadata field availability for the later tissue-reference analysis.
2. Load the original fold-0 normal checkpoints and compute the human and mouse per-gene means once, using every observed training row for that species on its saved evaluation scale.
3. Translate 64 evenly spaced samples per direction for each of the CV and external liver-related cohorts. Score each source profile and its translation on the same gene pairs before and after subtracting the species-specific training means. Check each raw correlation against its historical CSV entry using an absolute tolerance of 0.00001. Undefined correlations are saved as NA. For archive comparison the historical evaluator's zero convention applies.
4. Produce two performance CSVs. The four group summaries describe the bounded pilot. The later full-fold estimates and independent liver-mean/tissue-ranking experiments require separate runs.

## Inputs in the existing cluster project

All input paths below are relative to `/home/meimetis/meimetis/FlowTransOP/archs4`.

| Directory | Files the pilot reads |
|---|---|
| `models/` | `fold_0_normal.pt` and `fold_0_normal_m2h.pt` |
| `preprocessed/` | Per species, `*_X.npy`, `*_sample_ids.npy`, `*_genes.npy`, `*_fold0_train_idx.npy`, `*_fold0_val_idx.npy`, `*_test_X.npy`, `*_test_sample_ids.npy` |
| `splits/` | `human_split.json`, `human_folds.json`, `mouse_split.json`, `mouse_folds.json` |
| `evaluation/` | Eight historical `[liver_]orthologue_{h2m,m2h}[_summary]_fold0.csv` files |
| ARCHS4 root | Available `*.h5` metadata field names, shapes and types only. The group inventory is exploratory. |

The code uses the original normalized matrices directly. The fold-specific gene mean is calculated from observed training rows. The saved quantile reference represents expression ranks and serves a different purpose. All package outputs go to the extracted pilot directory. The cluster's existing models, splits, matrices and evaluation CSVs are opened for reading.

## Results to bring back

A completed log ends with `PASS: 256 sample scores` and the exact result path. From the package directory, the artifact is

```text
runs/job_<jobID>_attempt_0/fold0_performance.zip
```

A Slurm requeue increments the attempt suffix. Bring back just this ZIP for local analysis. It contains

| File | Contents |
|---|---|
| `pilot_metrics.csv` | Four rows, one per cohort and direction. Includes raw and centered means, centered median, paired mean change, valid counts and the maximum raw-score discrepancy against the archive. |
| `per_sample_metrics.csv` | 256 rows with source accession, physical row, archived raw, recomputed raw and centered Pearson. |

The run directory retains the training means, symbol maps, provenance manifests, per-stage timings, GPU memory measurements and the HDF5 metadata-field inventory on the cluster. If a check fails, use the first error and its file or sample ID in the Slurm log. A return ZIP is created only after both cohorts pass. Resubmitting creates a separate job directory.
