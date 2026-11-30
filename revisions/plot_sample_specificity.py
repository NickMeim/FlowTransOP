"""Plot held-out sample matching using cell-line means."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_sample_specificity import DEST


def main():
    data=pd.read_csv(DEST/"cell_sample_specificity.csv")
    brackets=["random","disjoint_rank4","disjoint_rank3","disjoint_rank2","disjoint_rank1","overlap"]
    labels=["Random","Rank 4","Rank 3","Rank 2","Rank 1","Overlap"]
    methods={"reference":("FlowTransOP","#155b86"),
             "training_reference_weighted":("Weighted, all targets","#007967")}
    fig,axes=plt.subplots(1,2,figsize=(10,4.05))
    def panel(ax,measure,ylabel,null):
        for method,(label,color) in methods.items():
            sub=data[data.baseline==method].groupby("bracket")[measure]
            q=sub.quantile([.25,.5,.75]).unstack().loc[brackets]
            x=np.arange(len(brackets))
            ax.fill_between(x,q[.25],q[.75],color=color,alpha=.13,linewidth=0)
            ax.plot(x,sub.mean().loc[brackets],marker="o",ms=4,color=color,lw=1.25,label=label)
        ax.axhline(null,color="#646875",lw=1.0,ls="--",label="Training mean")
        ax.set_xticks(range(len(brackets)),labels,rotation=25,ha="right")
        ax.set_ylabel(ylabel)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    panel(axes[0],"raw_pairing_gain","Gain in pooled Pearson r from correct matching",0.)
    panel(axes[1],"correct_target_rank_within_dose_time","Matched target ranks higher\nat the same dose and duration",.5)
    from matplotlib.ticker import PercentFormatter
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    for ax,letter in zip(axes,"AB"):
        ax.text(0,1.025,letter,transform=ax.transAxes,fontweight="bold")
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc="upper center",ncol=3,frameon=False)
    fig.tight_layout(rect=(0,0,1,.9))
    for ext in ("pdf","png"):
        fig.savefig(DEST/f"sample_specificity.{ext}",dpi=195,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    main()
