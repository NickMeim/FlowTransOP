"""Plot the paired L1000 and ARCHS4 guidance-order experiments (S22 and S23)."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_l1000(paired):
    groups = [(key, g) for key, g in paired.groupby("task_id") if g.repeat.nunique() == 10]
    if len(groups) != 4 or len(paired) != 264:
        raise ValueError("Expected 264 directional comparisons and four ten-order tasks")
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 4.4), sharex=True, sharey=True)
    for ax, (task, rows) in zip(axes.flat, groups):
        for direction, color, offset in [("1to2", "#245d83", -.12), ("2to1", "#a74f19", .12)]:
            g = rows[rows.direction == direction]
            ax.scatter(g.repeat + 1 + offset, g.pearson_training_mean_removed_delta,
                       color=color, s=20, label=direction.replace("to", "→"))
        ax.axhspan(-.02, .02, color=".92", zorder=-1)
        ax.axhline(0, color=".4", lw=.75)
        partition = "Random" if "random" in task else "Rank 1"
        ax.set_title(f"{task.split('_')[0]} · {partition}", loc="left")
    for ax in axes[-1]:
        ax.set(xlabel="Permutation order", xticks=range(1, 11))
    for ax in axes[:, 0]:
        ax.set_ylabel("Change in centered r")
    axes[0, 0].legend(frameon=False, ncol=2)
    fig.tight_layout()
    return fig


def plot_archs4(paired):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
    for ax, direction in zip(axes, ["mouse_to_human", "human_to_mouse"]):
        d = paired[paired.direction == direction].pivot(index="fold", columns="order", values="delta_centered_r")
        if set(d.index) != set(range(10)) or set(d.columns) != {0, 1701, 1702} or d.isna().any().any():
            raise ValueError(f"Incomplete fold/order pairs for {direction}")
        values = d.loc[:, [1701, 1702]].to_numpy()
        x = np.arange(2) + np.linspace(-.08, .08, 10)[:, None]
        ax.plot(x.T, values.T, color=".74", lw=.8)
        for j, color in enumerate(["#17677a", "#a64c16"]):
            ax.scatter(x[:, j], values[:, j], s=14, color=color)
            ax.hlines(values[:, j].mean(), j-.16, j+.16, lw=2, color=".15")
        ax.axhline(0, color=".45", lw=.7, ls="--")
        ax.set(xticks=[0, 1], xticklabels=["Shuffle 1701", "Shuffle 1702"],
               title=direction.replace("_", " ").capitalize())
    axes[0].set_ylabel("Change in mean centered Pearson r\n(shuffled minus native gene order)")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    data, out = map(Path, sys.argv[1:])
    for number, name, plot in [(22, "l1000", plot_l1000), (23, "archs4", plot_archs4)]:
        fig = plot(pd.read_csv(data / "feature_order" / f"{name}.csv"))
        for ext in ("pdf", "png"):
            fig.savefig(out / f"Figure_S{number}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
