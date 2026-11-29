"""Plot all ten assigned order permutations for each sentinel cell and partition."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from retain_wave_a import OUT


def main():
    paired = pd.read_csv(OUT / "paired_orders.csv")
    groups = [(task, rows) for task, rows in paired.groupby("task_id") if rows.repeat.nunique() == 10]
    assert len(groups) == 4
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 4.4), sharex=True, sharey=True)
    for ax, (task, rows) in zip(axes.flat, groups):
        for direction, color, offset in [("1to2", "#245d83", -.12), ("2to1", "#a74f19", .12)]:
            part = rows[rows.direction == direction]
            ax.scatter(part.repeat + 1 + offset, part.pearson_training_mean_removed_delta,
                       s=20, label=direction.replace("to", "→"), color=color)
        ax.axhspan(-.02, .02, color=".92", zorder=-1)
        ax.axhline(0, color=".4", lw=.75)
        partition = "Random" if "random" in task else "Rank 1"
        ax.set_title(f"{task.split('_')[0]} · {partition}", loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("Permutation order")
        ax.set_xticks(range(1, 11))
    for ax in axes[:, 0]:
        ax.set_ylabel("Change in centered r")
    axes[0, 0].legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"order_ranges.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
