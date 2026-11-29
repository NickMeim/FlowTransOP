"""Compare held-out PC3 predictions, direction 2 to 1, with raw-expression weights."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from revision_baselines import weighted_average
from revision_data import load_manifest, manifest_tasks, task_arrays, verify_expression
from revision_metrics import axis_correlations, correlation

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
OUT = ROOT / "figures/pc3_easy_hard_weighted_v1"
MANIFEST = ROOT / "data/brackets_pc3_fold0_v1/manifest.json"
EASY = "PC3_fold0_disjoint_rank1"
HARD = "PC3_fold0_existing_random_iter0"
METHODS = ["FlowTransOP", "Permuted guidance", "TRANSACT weighted",
           "Expression by position", "Expression by identity", "Target mean"]


def expression_predictions(source, target, query, task, by_identity):
    source_genes, target_genes = task["genes_2"], task["genes_1"]
    if by_identity:
        shared = sorted(set(source_genes) & set(target_genes))
        if not shared:
            return None
        source_cols = [source_genes.index(g) for g in shared]
        target_cols = [target_genes.index(g) for g in shared]
    else:
        assert len(source_genes) == len(target_genes)
        source_cols = target_cols = slice(None)
    query_centered = (query - source.mean(axis=0))[:, source_cols]
    target_centered = (target - target.mean(axis=0))[:, target_cols]
    similarities = np.maximum(query_centered @ target_centered.T, 0)
    return weighted_average(similarities, target)[0]


def saved_predictions(task_id):
    baselines = RUNS / "scientific_pilot_pc3_v1/baselines" / task_id
    files = {METHODS[2]: baselines / "2to1_training_reference_weighted_predictions.npz",
             METHODS[5]: baselines / "2to1_target_training_mean_predictions.npz"}
    for method, stage in zip(METHODS, ["reference", "transact_only"]):
        if task_id == EASY:
            folder = RUNS / "paper_launcher_pc3_v1" / stage / "epoch_1000"
            files[method] = folder / "test_predictions.npz"
        else:
            folder = RUNS / "paper_hard_pc3_v1/tasks" / task_id / stage / "repeat_00"
            assert (folder / "completed.json").is_file()
            files[method] = folder / "2to1_test_original_inputs_and_targets_expression.npz"
    return files


def pooled_bootstrap(pred, truth, counts):
    # Resample entire sample profiles together. Row sums recover pooled r exactly.
    x, y = pred - pred.mean(), truth - truth.mean()
    sums = np.column_stack([x.sum(1), y.sum(1), (x*x).sum(1), (y*y).sum(1), (x*y).sum(1)])
    sx, sy, sxx, syy, sxy = (counts @ sums).T
    n = pred.size
    return (sxy - sx*sy/n) / np.sqrt((sxx - sx*sx/n)*(syy - sy*sy/n))


def main():
    manifest = load_manifest(MANIFEST)
    expression = manifest["expression"]["path"]
    verify_expression(manifest, expression)
    tasks = [t for t in manifest_tasks(manifest, manifest["expression"]["ordered_genes"])
             if t["id"] in (EASY, HARD) or "overlap_repeat" in t["id"]]
    genes = {g for t in tasks for k in ("genes_1", "genes_2") for g in t[k]}
    index = pd.read_csv(expression, nrows=0).columns[0]
    data = pd.read_csv(expression, usecols=[index, *genes], index_col=0)
    OUT.mkdir(parents=True, exist_ok=True)
    summary, draws, gene_tables = [], [], []
    common_ids = tasks[0]["test_ids"]
    n = len(common_ids)
    counts = np.random.default_rng(20261103).multinomial(n, np.full(n, 1/n), size=1000)
    for task in tasks:
        assert task["test_ids"] == common_ids
        task_id = task["id"]
        target, source, truth, query = task_arrays(data, task)
        center = target.mean(0)
        predictions = {method: expression_predictions(source, target, query, task, by_identity)
                       for method, by_identity in zip(METHODS[3:5], [False, True])}
        if task_id in (EASY, HARD):
            for method, path in saved_predictions(task_id).items():
                with np.load(path, allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved["sample_ids"], common_ids)
                    np.testing.assert_array_equal(saved["genes"], task["genes_1"])
                    np.testing.assert_allclose(saved["observed"], truth, rtol=1e-6, atol=1e-7)
                    np.testing.assert_allclose(saved["training_target_mean"], center, rtol=1e-5, atol=1e-7)
                    predictions[method] = saved["predicted"].astype(float)
        for method, pred in predictions.items():
            record = dict(task=task_id, method=method, shared_genes=len(set(task["genes_1"]) & set(task["genes_2"])))
            if pred is not None:
                assert pred.shape == truth.shape and np.isfinite(pred).all()
                per_gene = axis_correlations(pred, truth, 0)
                centered_per_gene = axis_correlations(pred-center, truth-center, 0)
                np.testing.assert_allclose(per_gene, centered_per_gene, atol=1e-10, equal_nan=True)
                gene_tables.append(pd.DataFrame(dict(task=task_id, method=method, gene=task["genes_1"],
                    raw_gene_r=per_gene, centered_gene_r=centered_per_gene)))
                record["mean_centered_gene_r"] = (np.nanmean(centered_per_gene)
                                                   if np.isfinite(centered_per_gene).any() else None)
                if method == "Target mean":
                    np.testing.assert_allclose(pred, np.broadcast_to(center, truth.shape), atol=1e-12)
                record.update(pooled_r=correlation(pred, truth),
                              centered_pooled_r=None if method == "Target mean" else correlation(pred-center, truth-center),
                              mean_gene_r=np.nanmean(per_gene) if np.isfinite(per_gene).any() else None)
                for kind, x, y in [("Raw", pred, truth), ("Centered", pred-center, truth-center)]:
                    if kind == "Centered" and method == "Target mean":
                        continue
                    expected = record["pooled_r" if kind == "Raw" else "centered_pooled_r"]
                    np.testing.assert_allclose(pooled_bootstrap(x, y, np.ones((1,n))), expected, atol=1e-9)
                    replicates = pooled_bootstrap(x, y, counts)
                    assert np.isfinite(replicates).all()
                    draws.extend((task_id, method, kind, j, r) for j,r in enumerate(replicates))
            else:
                gene_tables.append(pd.DataFrame(dict(task=task_id, method=method, gene=task["genes_1"],
                    raw_gene_r=np.nan, centered_gene_r=np.nan)))
            summary.append(record)
    results = pd.DataFrame(summary)
    results.to_csv(OUT / "comparison.csv", index=False, na_rep="NA")
    pd.concat(gene_tables, ignore_index=True).to_csv(OUT / "per_gene_correlations.csv", index=False, na_rep="NA")
    boot = pd.DataFrame(draws, columns=["task","method","scale","replicate","pooled_r"])
    boot.to_csv(OUT / "paired_sample_bootstrap.csv.gz", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.7), sharex=True, sharey=True)
    panels = [(EASY,"Easy · disjoint"), (HARD,"Difficult · disjoint"), ("PC3_fold0_overlap_repeat0","Easy · overlap (repeat 0)")]
    for row, scale in enumerate(["Raw","Centered"]):
        for col, (task_id,title) in enumerate(panels):
            ax = axes[row,col]
            ax.axvline(0, color="#a8a8a8", lw=.7)
            for i, method in enumerate(METHODS):
                values = boot.loc[(boot.task==task_id) & (boot.method==method) & (boot.scale==scale),"pooled_r"]
                if len(values):
                    ax.boxplot(values, positions=[i], vert=False, widths=.55, manage_ticks=False,
                               showfliers=False, patch_artist=True, boxprops=dict(facecolor="#83B4CA"),
                               medianprops=dict(color="#183F51"), whiskerprops=dict(color="#486774"))
                else:
                    label = "no shared genes" if method==METHODS[4] else ("undefined" if method==METHODS[5] and col<2 else "—")
                    ax.text(.06, i, label, ha="left", va="center", fontsize=8, color="#686868")
            if row==0:
                ax.set_title(title, fontsize=11)
            ax.set_xlim(-.18,.9)
            ax.set_yticks(range(len(METHODS)), METHODS)
            ax.set_ylim(len(METHODS)-.5,-.5)
            ax.grid(axis="x", alpha=.17)
            ax.spines[["top","right"]].set_visible(False)
        axes[row,0].set_ylabel(scale+" pooled r", fontweight="bold")
    fig.suptitle("PC3 · held-out translation, fold 0, direction 2 → 1", fontsize=15)
    fig.text(.5,.04,"Boxes: 1,000 paired resamples of 286 validation profiles within one fold. Centering subtracts target training gene means.\nOverlap panel shows the two expression baselines only. Whiskers extend to 1.5 × IQR.", ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.11,1,.95))
    for ext in ("png","pdf"):
        fig.savefig(OUT / f"weighted_comparison.{ext}",dpi=180,bbox_inches="tight")
    plt.close(fig)
    print(results[results.task.isin([HARD,EASY,panels[-1][0]])].to_string(index=False))


if __name__ == "__main__":
    main()
