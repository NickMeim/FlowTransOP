"""Paired-sample descriptive boxplots from saved, matched validation predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from audit_revision_inputs import sha256_file
from revision_metrics import axis_correlations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    spec = json.loads((run/"run_spec.json").read_text())
    if not (run/"verification.json").exists():
        raise ValueError("Use a verified completed run")
    baseline = Path(spec["parent"])/"baselines"/spec["task_id"]
    inputs = {
        "FlowTransOP reference": run/"reference/epoch_1000/test_predictions.npz",
        "Permuted guidance": run/"transact_only/epoch_1000/test_predictions.npz",
        "Weighted baseline": baseline/"2to1_training_reference_weighted_predictions.npz",
        "Mean baseline": baseline/"2to1_target_training_mean_predictions.npz",
    }
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows, reference = [], None
    for method, path in inputs.items():
        with np.load(path, allow_pickle=False) as data:
            pred, truth, center = data["predicted"], data["observed"], data["training_target_mean"]
            ids, genes = data["sample_ids"], data["genes"]
            if reference is None:
                reference = (truth.copy(), center.copy(), ids.copy(), genes.copy())
            else:
                np.testing.assert_array_equal(ids, reference[2])
                np.testing.assert_array_equal(genes, reference[3])
                np.testing.assert_allclose(truth, reference[0], rtol=1e-6, atol=1e-7)
                np.testing.assert_allclose(center, reference[1], rtol=1e-6, atol=1e-7)
            # Use each artifact's exact scoring mean, avoiding a rounding-induced
            # nonzero residual when the mean predictor is stored in float64.
            raw = axis_correlations(pred, truth, 1)
            centered = axis_correlations(pred-center, truth-center, 1)
            if method == "Mean baseline":
                np.testing.assert_array_equal(pred, np.broadcast_to(center, pred.shape))
                if np.isfinite(centered).any():
                    raise AssertionError("Centered constant predictor must have undefined r")
            rows.extend({"sample_id": sample, "method": method, "raw_pearson": float(r),
                         "centered_pearson": float(c)} for sample, r, c in zip(ids, raw, centered))
    frame = pd.DataFrame(rows)
    frame.to_csv(out/"per_sample_correlations.csv", index=False)
    summary = []
    for method in inputs:
        for metric in ("raw_pearson", "centered_pearson"):
            values = frame.loc[frame.method == method, metric].dropna()
            summary.append({"method": method, "metric": metric, "n_defined": len(values),
                "n_undefined": len(reference[2])-len(values), "mean": values.mean(),
                "median": values.median(), "q1": values.quantile(.25), "q3": values.quantile(.75)})
    pd.DataFrame(summary).to_csv(out/"summary.csv", index=False)
    colors = ["#326D9C", "#D68A37", "#329987", "#9DA5AD"]
    labels = ["FlowTransOP\nreference", "Permuted\nguidance", "Weighted\nbaseline", "Mean\nbaseline"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype":42, "ps.fonttype":42})
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.2), sharey=True)
    for ax, metric, title in zip(axes, ("raw_pearson", "centered_pearson"),
                                  ("A  Raw Pearson correlation", "B  After removing per-gene training means")):
        for x, (method, color) in enumerate(zip(inputs, colors), 1):
            values = frame.loc[frame.method == method, metric].dropna().to_numpy()
            if len(values):
                ax.boxplot([values], positions=[x], widths=.55, patch_artist=True,
                    showmeans=True, whis=1.5,
                    boxprops={"facecolor":color,"edgecolor":color,"alpha":.8},
                    medianprops={"color":"#1D2630","linewidth":1.8},
                    whiskerprops={"color":color}, capprops={"color":color},
                    meanprops={"marker":"D","markerfacecolor":"white","markeredgecolor":"#1D2630","markersize":5},
                    flierprops={"marker":"o","markersize":2.7,"markerfacecolor":color,"markeredgecolor":"none","alpha":.45})
                ax.text(x, -.965, f"n = {len(values)}", ha="center", va="bottom", fontsize=9, color="#505A64")
            else:
                ax.text(x, .54, "Undefined\n(zero variance)", transform=ax.get_xaxis_transform(),
                        ha="center", va="center", fontsize=10, color="#68727D")
                ax.text(x, -.965, "n = 0 defined", ha="center", va="bottom", fontsize=9, color="#68727D")
        ax.set_title(title, loc="left", fontsize=12, pad=13)
        ax.set_xticks(range(1,5), labels)
        ax.set_xlim(.4, 4.6)
        ax.set_ylim(-1.03,1.03)
        ax.set_yticks(np.arange(-1,1.01,.25))
        ax.axhline(0,color="#7C8792",linewidth=.8,linestyle="--",zorder=0)
        ax.grid(axis="y",color="#E4E8EC",linewidth=.65,zorder=0)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Pearson r across target genes, per validation sample")
    fig.suptitle("PC3 · highest-correlation disjoint bracket · fold 0 · direction 2→1", fontsize=14,y=.98)
    fig.text(.5,.915,"286 matched validation samples; 489 target genes; AEs and flows trained for 1,000 epochs",ha="center",fontsize=10,color="#4F5B66")
    fig.text(.06,.065,"Boxes: median and interquartile range · Whiskers: 1.5×IQR · Dots: outliers · White diamonds: means",fontsize=9,color="#4F5B66")
    fig.text(.06,.028,"Descriptive sample distributions from one fold/seed—not distributions across CV folds. Random baseline omitted as requested.",fontsize=9,color="#4F5B66")
    fig.subplots_adjust(top=.84,bottom=.2,left=.075,right=.98,wspace=.14)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(out/f"pearson_boxplots.{extension}",dpi=200,facecolor="white")
    plt.close(fig)
    (out/"provenance.json").write_text(json.dumps({"task_id":spec["task_id"],"direction":spec["direction"],
        "input_files":{name:{"path":str(path),"sha256":sha256_file(path)} for name,path in inputs.items()},
        "unit":"validation sample, Pearson across 489 genes", "n_samples":len(reference[2]),
        "centering":"subtract the target training per-gene mean from prediction and observation",
        "mean_predictor_centered_r":"undefined; zero prediction variance",
        "random_baseline":"omitted at author request", "p_values":"not computed",
        "source_sha256":sha256_file(Path(__file__))},indent=2)+"\n")
    (out/"README.md").write_text("# Pearson boxplots\n\nRaw and target-training-mean-removed per-sample Pearson correlations for the four requested predictors. Each box describes the same 286 held-out samples from one PC3 fold, direction 2→1, with 489 target genes. These are not CV-fold or training-repeat distributions. The mean predictor is undefined after centering and is not plotted as zero.\n\nBoth flow models use 1000-epoch AEs/flows, batch size 512 and structural coefficient 0.01. The weighted predictor is the separately fitted frozen training-reference baseline, not exact legacy minibatch guidance. Tiny float32/float64 input differences are checked within precision; each artifact's own target training mean is used for centering. No random baseline or significance test was added.\n\nSee summary.csv for means, medians, quartiles and defined/undefined counts; per_sample_correlations.csv contains all plotted values.\n",encoding="utf-8")
    print(pd.DataFrame(summary)[["method","metric","n_defined","mean","median"]].to_string(index=False))
    print(out/"pearson_boxplots.png")


if __name__ == "__main__":
    main()
