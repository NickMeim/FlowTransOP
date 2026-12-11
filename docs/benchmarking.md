# Use FlowTransOP on your own data

`python -m pip install .` installs the public Python API and the `flowtransop` command. Checkpoint translation, training-reference prediction and held-out metrics work from an installed wheel. For training, ARCHS4 scoring and manuscript plotting, clone the repository, install `python -m pip install -e ".[reproduce]"`, and pass the checkout to `--repo-root`. The current directory is the default.

## Score any model on a held-out fold

Supply three finite numeric matrices. Predictions and observed targets must have exactly the same shape, specimen order and gene order. Training targets contain the training samples in that same target gene order. Align labels before converting a DataFrame to a NumPy array. Perform each fit and evaluation within its own fold.

```python
from flowtransop import evaluate_predictions

assert pred.index.equals(observed.index)
assert pred.columns.equals(observed.columns) and train_target.columns.equals(observed.columns)
assert train_target.index.intersection(observed.index).empty
summary, by_sample, by_gene = evaluate_predictions(pred, observed, train_target)
print(summary["pearson_flat"], summary["pearson_training_mean_removed"])
```

```bash
flowtransop benchmark --predictions predicted.npy --observed heldout_target.npy --training-targets train_target.npy
```

The CLI prints JSON. The Python API also returns per-sample and per-gene arrays. Centered correlation subtracts the target training gene means from the predictions and observations. A constant target-mean prediction has undefined centered correlation, reported as JSON `null`. The MSE comparison uses that same target mean. A positive `mse_improvement_over_mean` indicates a smaller error than the mean predictor.

## Compare with training-only references

```python
from flowtransop import FrozenReferenceAlignment, evaluate_predictions, mean_predictor, predict_weighted

alignment = FrozenReferenceAlignment().fit(source_train, target_train)
weighted, fallback, weights = predict_weighted(alignment, source_test, target_train, "source_to_target")
constant = mean_predictor(target_train, len(source_test))
for prediction in (weighted, constant):
    metrics, _, _ = evaluate_predictions(prediction, target_test, target_train)
    print(metrics["pearson_flat"], metrics["rmse"])
```

Both training banks must exclude held-out specimens. Keep target training rows in the order used in `fit`. Source and target can have different numbers of features. Keep each domain's gene order fixed between fitting and prediction. The positional cross-kernel depends on that ordering. Each row of `weights` sums to one. A query with zero positive similarity uses the target-training mean and is marked in `fallback`.

## Train on a custom split-panel benchmark

For a within-cell or paired-view dataset, provide a normalized expression CSV with specimen IDs in the first column and unique feature names in the header. Under a split directory, supply `MYCELL/train_0.csv` and `MYCELL/val_0.csv`, each with a `sig_id` column. Save a one-dimensional string array of source gene names at `genes_1MYCELL_iter0.npy`. The complementary columns form the other domain in this split-panel configuration. Use disjoint training and validation specimen IDs. For predefined pairs of feature panels, use the underlying runner's `--gene_manifest` or `--input_manifest` option.

```bash
flowtransop run-l1000 --repo-root . --method within-cell --model-device cpu --transact-backend cpu \
  --cmap_file /absolute/path/expression.csv --data_root /absolute/path/splits \
  --output_dir /absolute/path/benchmark-run --cell_lines MYCELL --no_folds 1 --random_iterations 1 \
  --directions 1to2 2to1 --baselines reference shuffled_x --epochs 1000
```

Add `--dry_run` to validate the input layout and write a run plan. Use `--model-device cuda --transact-backend gpu --transact-device cuda` for GPU training. The results directory includes the run plan, held-out metrics and prediction arrays keyed by task and direction. Benchmark reports should record the normalization, split assignments, gene order, device, hyperparameters and training-only comparator.

## Other package workflows

| Goal | Entry point |
|---|---|
| Standard shared-feature benchmark | `run-l1000 --method flowtransop` |
| Pair-informed hybrid | `run-l1000 --method hybrid-flowtransop --hybrid-aggregation max\|mean\|sum` |
| Extreme pairing budgets | `hybrid-flowtransop-extreme`, `hybrid-flowtransop-extreme-mean`, `hybrid-flowtransop-extreme-sum` |
| AutoTransOP and consensus-decoder controls | `simple-autotransop` / `autotransop`, `consensus-decoders`, `consensus-decoders-different-inputs`, `consensus-decoders-bracketed` |
| Train or evaluate ARCHS4 folds | `train-archs4-fold`, `evaluate-archs4-fold` |
| Train or fine-tune ensemble members | `train-archs4-ensemble`, `finetune-archs4-ensemble` |
| Predict on normalized, feature-ordered arrays | `predict`, `predict-archs4-ensemble` |
| Score the original MASH cohorts | `score-mash`. The additional intervention arms use `learning/mash/run.py` |

Each name in the table is a `flowtransop` subcommand or a `run-l1000 --method` value. Use `flowtransop COMMAND --help` for package options. The training wrappers pass additional arguments to the selected script; run `python learning/SCRIPT.py --help` for its dataset and optimizer arguments. The ARCHS4 ensemble expects the native gene order and normalization used to train the checkpoint. The [main README](../README.md) includes checkpoint and fine-tuning examples.
