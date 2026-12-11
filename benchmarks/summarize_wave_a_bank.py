"""Summarize Monte Carlo draws within tasks before pooling folds and cell lines."""
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from retain_wave_a import OUT

DEST = OUT / "bank_size"
PARTITIONS = {
    "existing_random_iter0": "Random landmarks",
    "disjoint_rank4": "Disjoint rank 4",
    "disjoint_rank3": "Disjoint rank 3",
    "disjoint_rank2": "Disjoint rank 2",
    "disjoint_rank1": "Disjoint rank 1",
    "overlap_repeat0": "Overlapping genes",
}
CAPACITIES = [1, 4, 16, 64, 256, "full"]
KEY = ["task_id", "direction"]


def summarize(combined=False):
    global DEST
    folders=[DEST/"tasks"]
    scores_path=OUT/"heldout.csv"
    count=960
    if combined:
        DEST=OUT.parent/"within_cell_final"/"bank_size"
        folders.append(DEST/"tasks")
        scores_path=DEST.parent/"combined_directional_scores.csv"
        count=2240
    rows = []
    for path in sorted(p for directory in folders for p in directory.glob("*.npz")):
        with np.load(path, allow_pickle=False) as f:
            records = json.loads(f["rows"].item())
            for r in records:
                values = f[f"bank_{r['bank']}"]
                assert values.shape == (r["draws"], 4)
                np.testing.assert_allclose(np.median(values[:,1]), r["centered_median"], atol=1e-7)
            rows.extend(records)
    data = pd.DataFrame(rows)
    assert not data.duplicated(KEY + ["bank"]).any()
    full = data[data.full].set_index(KEY).sort_index()
    held = pd.read_csv(scores_path, low_memory=False)
    expected = held[held.baseline == "training_reference_weighted"].set_index(KEY).sort_index()
    assert len(full) == len(expected) == count and full.index.equals(expected.index)
    for label, col in [("raw", "pearson_flat"), ("centered", "pearson_training_mean_removed")]:
        np.testing.assert_allclose(full[f"{label}_median"], expected[col], atol=1e-9)
    data.to_csv(DEST / "task_bank_summary.csv", index=False)
    lookup = data.set_index(KEY + ["bank"]).sort_index()
    expanded = []
    thresholds = []
    for key, group in data.groupby(KEY):
        group = group.sort_values("bank")
        f = group.iloc[-1]
        good = group[group.centered_median >= f.centered_median - .02]
        beats = group[group.centered_median >= f.flow_centered]
        thresholds.append(dict(task_id=key[0],direction=key[1],partition=f.partition,
                               cell=f.cell,fold=f.fold,n_train=f.n_train,
                               first_within_full=int(good.bank.iloc[0]),
                               first_reaching_flow=int(beats.bank.iloc[0]) if len(beats) else np.nan))
        for i, requested in enumerate(CAPACITIES):
            k = f.n_train if requested == "full" else min(requested, f.n_train)
            r = lookup.loc[(*key,k)].to_dict()
            expanded.append(dict(**r, direction=key[1], capacity=str(requested), position=i,
                                 centered_reaches_flow=r["centered_median"] >= f.flow_centered))
    tasks = pd.DataFrame(thresholds)
    tasks.to_csv(DEST / "task_thresholds.csv",index=False)
    expanded = pd.DataFrame(expanded)
    columns = [f"{metric}_{level}" for metric in ("raw","centered") for level in ("p10","median","p90")]
    columns += ["flow_raw","flow_centered","centered_reaches_flow","fallback_fraction","median_effective"]
    if combined:
        expanded["partition"]=expanded.partition.str.replace(r"(existing_random_iter|overlap_repeat)\d+",r"\g<1>0",regex=True)
    folds=expanded.groupby(["partition","position","capacity","cell","fold","direction"])[columns].mean().reset_index()
    cells = folds.groupby(["partition","position","capacity","cell"])[columns].mean().reset_index()
    assert len(cells) == 6*6*16
    cells.to_csv(DEST/"cell_curves.csv",index=False)
    groups = cells.groupby(["partition","position","capacity"])
    panel = groups[columns].median().reset_index()
    rates = folds.groupby(["partition","position","capacity"]).centered_reaches_flow.mean()
    panel["fraction_tasks_reaching_flow"] = rates.to_numpy()
    panel.to_csv(DEST/"bracket_curves.csv",index=False)
    figure(panel, cells)
    if not combined:
        report(panel, data, tasks)
    print("directions, size estimates, total evaluations, precision failures, max SE, max parity error")
    print(len(full),len(data),data.draws.sum(),(~data.precision_met).sum(),data.max_se.max(),data.parity_max_error.max())
    print(panel.pivot(index="partition",columns="position",values="centered_median").round(4))
    print(panel[panel.position==5][["partition","flow_centered","fraction_tasks_reaching_flow"]].to_string(index=False))
    print(tasks.groupby("partition").first_within_full.quantile([.25,.5,.75]).unstack())


def report(panel,data,tasks):
    estimates = data[~data.exhaustive]
    missed = estimates[~estimates.precision_met]
    fallback = data[data.full].fallback_fraction
    lines = ["# Target profiles available at inference",
             "",
             "Wave A includes 480 within-cell tasks, five folds per cell line, 16 cell lines, six feature partitions and both directions. Each predictor was evaluated on the same held-out profiles. The 960 reconstructed full-bank prediction matrices matched the archived matrices; the maximum absolute difference was " + f"{data.parity_max_error.max():.2g}.",
             "",
             "## Centered pooled Pearson correlation",
             "",
             "| Partition | FlowTransOP | 1 | 4 | 16 | 64 | 256* | Full | First tested capacity reaching FlowTransOP on the aggregate curve |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for part,name in PARTITIONS.items():
        group = panel[panel.partition == part].sort_values("position")
        flow = group.flow_centered.iloc[0]
        cross = group[group.centered_median >= flow].capacity
        values = [f"{v:.3f}" for v in [flow,*group.centered_median]]
        lines.append("| "+" | ".join([name,*values,cross.iloc[0] if len(cross) else "None"])+" |")
    lines += ["","*Every capacity is capped at the number of eligible training targets in that fold. Full-bank size varied from "
              +f"{data.n_train.min()} to {data.n_train.max()}. FlowTransOP used zero target profiles for averaging at inference. Both methods used target observations during training or alignment.",
              "",
              "At each capacity we first took the median over subset draws for a given fold and direction, averaged those medians over five folds and both directions within a cell, then took the median across 16 cells. Shading in the figures shows the cell-line interquartile range. Within-task draw variation is reported separately as the 10th and 90th percentiles in task_bank_summary.csv. The crossing counts below compare methods within the same fold and direction.",
              "",
              "| Partition | Directions reaching FlowTransOP at 16 / 64 / 256* / full (out of 160) | Median smallest tested bank within 0.02 of full, across directions (IQR) |",
              "|---|---:|---:|"]
    for part,name in PARTITIONS.items():
        group = panel[(panel.partition == part) & (panel.position>=2)].sort_values("position")
        counts = " / ".join(str(round(v*160)) for v in group.fraction_tasks_reaching_flow)
        t = tasks.loc[tasks.partition==part,"first_within_full"].quantile([.25,.5,.75]).to_numpy()
        lines.append(f"| {name} | {counts} | {t[1]:g} ({t[0]:g}–{t[2]:g}) |")
    lines += ["","## Sampling and precision","",
              "Each seeded permutation sampled training IDs without replacement. A draw shared the same bank across all held-out queries and used prefixes for the different bank sizes. We enumerated all singletons for folds with at most 500 training references. Full banks were evaluated once. All other sizes followed the prespecified 500/200 minimum draws, with batches of 100 up to 2,000. At each check we used 1,500 empirical bootstrap replicates for the Monte Carlo SE of the 10th, 50th and 90th percentiles of raw and centered r. All ten folds/directions for a cell contribute to the plotted cell mean (five folds × two directions).",
              "",
              f"{int(data.draws.sum()):,} bank evaluations contributed to {len(data):,} distinct direction–size estimates. Of {len(estimates):,} randomly sampled estimates, {len(missed):,} reached the 2,000-draw limit with at least one SE above 0.005. Counts by bank size: "+", ".join(f"{k} profile(s), {v}" for k,v in missed.bank.value_counts().sort_index().items())+f". Maximum SE was {data.max_se.max():.4f}. Exact enumeration has zero sampling uncertainty. Precision concerns Monte Carlo estimation within a fixed task.",
              "",
              "Weights came from the fixed full-training TRANSACT alignment. Each subset retained its archived nonnegative weights, renormalized within that bank for each query. Zero-weight rows used a uniform mean of that bank. The effective number averaged equals 1 divided by the sum of squared normalized weights, including uniform fallback rows. We saved the median effective count across queries and the fraction of fallback rows per draw. Full-bank fallback fractions ranged from "+f"{fallback.min():.1%} to {fallback.max():.1%} across directions.",
              "",
              "## Files","",
              "- bank_centered and bank_raw (PNG and PDF) show both methods across capacities.",
              "- bracket_curves.csv and cell_curves.csv contain the plotted summaries. task_thresholds.csv contains the smallest tested bank attaining each threshold. An empty first_reaching_flow means no tested bank reached FlowTransOP.",
              "- task_bank_summary.csv contains raw and centered draw quantiles, Monte Carlo SEs, precision flags, fallback fractions and effective counts. Each tasks/*.npz stores the draw columns in order: raw r, centered r, fallback fraction, median effective reference count. The seeds reproduce the non-exhaustive draws with NumPy default_rng(seed).permutation(n_train), in the archived training-ID order.",
              "- The study varies inference-time averaging within cell lines. It leaves training-set size, alignment fit and trained FlowTransOP weights fixed."]
    (DEST/"README.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def figure(panel,cells):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    for metric in ("raw","centered"):
        fig,axes=plt.subplots(2,3,figsize=(10.5,6.3),sharex=True,sharey=True)
        for ax,(part,title) in zip(axes.flat,PARTITIONS.items()):
            v=panel[panel.partition==part].sort_values("position")
            x=np.arange(1,7)
            iq=cells[cells.partition==part].groupby("position")[f"{metric}_median"].quantile([.25,.75]).unstack()
            ax.fill_between(x,iq[.25].to_numpy(),iq[.75].to_numpy(),color="#a7d5cf",alpha=.65)
            ax.plot(x,v[f"{metric}_median"],"o-",color="#08786d",lw=2,ms=4)
            score=v[f"flow_{metric}"].iloc[0]
            ax.axhline(score,color="#984412",ls="--",lw=1.3)
            ax.plot(0,score,"D",ms=5,color="#984412")
            ax.set_xlabel(title,fontsize=10)
            ax.grid(axis="y",lw=.5,alpha=.3)
            ax.spines[["top","right"]].set_visible(False)
            ax.set_xticks(np.arange(7),["0","1","4","16","64","256","Full"])
        fig.supylabel(("Centered" if metric=="centered" else "Raw")+" pooled Pearson r",x=.015,fontsize=11)
        fig.supxlabel("Target training profiles available for averaging at inference",y=.055,fontsize=11)
        fig.legend(handles=[Line2D([],[],color="#08786d",marker="o",label="TRANSACT weighted"),
                            Patch(color="#a7d5cf",label="Cell-line interquartile range"),
                            Line2D([],[],color="#984412",marker="D",ls="--",label="FlowTransOP")],
                   loc="upper center",bbox_to_anchor=(.5,1),frameon=False,ncol=3)
        fig.tight_layout(rect=(.03,.09,1,.94))
        for ext in ("png","pdf"):
            fig.savefig(DEST/f"bank_{metric}.{ext}",dpi=175,bbox_inches="tight")
        plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined",action="store_true")
    summarize(parser.parse_args().combined)
