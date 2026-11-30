"""Draft cross-cell panels with both limited-bank and full-bank weighting."""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_cross_cell_reference_banks import ROOT, DEST

RESULTS=ROOT/"results"
KEY=["translation","fold"]
BANK_COLORS={"Weighted 4":"#9eb9a8","Weighted 16":"#4c9d80","Weighted Full":"#007967"}
METHOD_COLORS={"FlowTransOP":"#155b86","Paired FlowTransOP":"#155b86","AutoTransOP":"#735e9b",
               "Direct copy":"#bd742d","Consensus decoder":"#445b73","No guidance":"#b48e42",
               "Paired shuffled-X":"#626875","Shuffled-X":"#626875",**BANK_COLORS}
DISPLAY_LABELS={"Direct copy":"Direct translation",
                "Weighted 4":"Weighted, 4 targets",
                "Weighted 16":"Weighted, 16 targets",
                "Weighted Full":"Weighted, all targets"}


def archive(directory, pattern, value, name):
    files=sorted((RESULTS/directory).glob(pattern))
    assert files
    raw=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    return raw.set_index(KEY,verify_integrity=True)[value].rename(name)


def plot_panel(frame, stem):
    output=frame.reset_index()
    output.to_csv(DEST/f"{stem}.csv",index=False)
    pair=output.groupby("translation")[frame.columns.tolist()].mean()
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.5,4.2),gridspec_kw={"width_ratios":[1,1.15]})
    colors=METHOD_COLORS
    x=np.arange(len(frame.columns))
    distributions=ax.boxplot([frame[m] for m in frame],patch_artist=True,positions=x,widths=.55,
                             medianprops={"color":"white"},flierprops={"markersize":2})
    for m,box in zip(frame,distributions["boxes"]):
        box.set_facecolor(colors[m])
    for _,r in pair.iterrows():
        bx.plot(x,r,color="#9098a0",lw=.65,alpha=.48)
    for i,m in enumerate(frame):
        bx.scatter(np.full(len(pair),i),pair[m],s=12,color=colors[m],zorder=3)
    for axis in (ax,bx):
        axis.set_xticks(x,[DISPLAY_LABELS.get(m,m) for m in frame],rotation=30,ha="right")
        axis.spines[["right","top"]].set_visible(False)
        axis.grid(axis="y",alpha=.17)
        axis.set_ylim(min(-.05,float(frame.min().min())-.025),1)
    ax.set_ylabel("Raw pooled Pearson r")
    for axis, letter in zip((ax,bx),("A","B")):
        axis.text(0,1.025,letter,transform=axis.transAxes,fontweight="bold")
    save(fig,stem)


def save(fig,stem):
    fig.tight_layout()
    for extension in ("png","pdf"):
        fig.savefig(DEST/f"{stem}.{extension}",dpi=180,bbox_inches="tight")
    plt.close(fig)


def cross_curves(bank, flow):
    primary=[]
    for size in [1,4,16,64,256,"Full"]:
        subset=bank[bank.full] if size=="Full" else bank[bank.bank==bank.target_train_n.clip(upper=size)]
        part=subset.set_index(KEY,verify_integrity=True).copy()
        assert part.index.sort_values().equals(flow.index.sort_values())
        part["capacity"]=size
        primary.append(part)
    curves=pd.concat(primary)
    summaries=[]
    fig,axs=plt.subplots(1,2,figsize=(8.4,3.6),sharex=True,sharey=True)
    for ax,metric in zip(axs,["raw","centered"]):
        p=curves.groupby(["translation","capacity"])[f"{metric}_median"].mean().unstack().reindex(columns=[1,4,16,64,256,"Full"])
        q=p.quantile([.25,.5,.75])
        ax.fill_between(np.arange(1,7),q.iloc[0],q.iloc[2],color="#b6dacf")
        ax.plot(np.arange(1,7),q.iloc[1],"o-",color="#007967",label="TRANSACT weighted")
        if metric=="raw":
            reference=flow.groupby("translation").mean().median()
            ax.axhline(reference,color="#155b86",ls="--",lw=1.1,label="FlowTransOP")
            ax.scatter(0,reference,color="#155b86",s=21)
            ax.legend(frameon=False,fontsize=8)
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_xticks(range(7),["0","1","4","16","64","256","Full"])
        ax.set_ylabel(f"{metric.title()} pooled Pearson r")
        summaries.append(q.assign(metric=metric).reset_index(names="quantile"))
    fig.supxlabel("Target profiles available for inference-time averaging",fontsize=10)
    save(fig,"cross_cell_bank_curves")
    pd.concat(summaries).to_csv(DEST/"cross_cell_curve_summary.csv",index=False)


def low_pair_plot():
    p=pd.read_csv(DEST/"figure3d_direct_and_archived.csv")
    scores_path=DEST/"figure3d_consensus_scores.csv"
    if scores_path.exists():
        consensus=pd.read_csv(scores_path)
        provenance=pd.read_csv(DEST/"figure3d_fold_provenance.csv")
        ratio=provenance[provenance.dataset.str.startswith("sample_ratio_")]
        checked=ratio.merge(consensus,on=["budget","fold"],how="outer",validate="one_to_one",
                            indicator=True,suffixes=("_provenance",""))
        assert len(checked)==30 and checked["_merge"].eq("both").all()
        assert checked.status.eq("completed").all() and checked.method.eq("Consensus decoder").all()
        assert checked.n_validation_pairs.eq(checked.n_validation_pairs_provenance).all()
        assert checked[["r","centered_r"]].abs().le(1).all().all()
        assert checked.consensus_dim.eq((checked.n_anchor_pairs-1).clip(upper=30)).all()
        p=pd.concat([p,consensus[["budget","fold","r","method"]]],ignore_index=True)
    assert not p.duplicated(["budget","fold","method"]).any()
    summary=p.groupby(["budget","method"],sort=False).r.agg(
        mean="mean",sd="std",min="min",max="max",folds="size").reset_index()
    assert summary.folds.eq(5).all()
    summary["se"]=summary.sd/np.sqrt(summary.folds)
    reference,=pd.read_csv(DEST/"figure3d_direct_reference.csv").itertuples(index=False)
    assert np.isfinite(reference.pooled_r) and reference.n_unique_pairs>0
    order=sorted(p.budget.unique())
    budgets=np.asarray(order)
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),sharey=True)
    colors={"AutoTransOP":"#155b86","FlowTransOP unpaired":"#735e9b",
            "FlowTransOP paired":"#bd742d","FlowTransOP hybrid":"#61977f",
            "Consensus decoder":"#007967"}
    for ax,in_panel in zip(axes,(np.ones(len(budgets),dtype=bool),budgets<50)):
        for method,group in summary[summary.method!="Direct copy"].groupby("method",sort=False):
            value=group.set_index("budget").reindex(order)
            show=in_panel & value["mean"].notna().to_numpy()
            x=budgets[show]
            mean=value.loc[show,"mean"].to_numpy()
            se=value.loc[show,"se"].to_numpy()
            ax.fill_between(x,mean-se,mean+se,color=colors[method],alpha=.2,linewidth=0)
            ax.plot(x,mean,marker="o",ms=4,lw=1.4,label=method,color=colors[method],
                    linestyle="--" if method=="Consensus decoder" else "-")
        ax.axhline(reference.pooled_r,color="black",linestyle="--",lw=1.4,
                   label=f"Direct translation ({reference.n_unique_pairs} pairs)")
        ax.set_ylim(0,1)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_xlim(0,265)
    axes[1].set_xlim(0,34)
    axes[1].set_xticks([0,10,20,30])
    axes[0].set_ylabel("Held-out pooled Pearson r")
    fig.supxlabel("Number of available training pairs (mean across folds)",fontsize=10)
    handles,labels=axes[0].get_legend_handles_labels()
    legend=dict(zip(labels,handles))
    fig.legend(legend.values(),legend.keys(),loc="upper center",ncol=3,frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,.045,1,.9))
    stem="figure3d_revised" if scores_path.exists() else "figure3d_direct_copy"
    for extension in ("png","pdf"):
        fig.savefig(DEST/f"{stem}.{extension}",dpi=200,bbox_inches="tight")
    plt.close(fig)
    p.to_csv(DEST/f"{stem}_fold_scores.csv",index=False)
    summary.to_csv(DEST/f"{stem}_summary.csv",index=False)


def main():
    pattern="*translation_eval.csv"
    unpaired="AutoTransOP_CellPairs"
    flow=archive(unpaired,pattern,"test","FlowTransOP")
    auto=archive(unpaired,pattern,"AutoTransOP","AutoTransOP")
    direct=archive(unpaired,pattern,"Direct_pearson","Direct copy")
    shuf=archive(unpaired,pattern,"shuffled X","Shuffled-X")
    decoder=archive("DecodersOnly","*_Decoder_TransActPaired_translation_eval.csv","test","Consensus decoder")
    ablation=archive("FlowMatch_no_structural_guidance","*translation_latent_dim30_eval.csv","test","No guidance")
    paired=archive("AutoTransOP_CellPairs_withPairs",pattern,"test","Paired FlowTransOP")
    pair_shuf=archive("AutoTransOP_CellPairs_withPairs",pattern,"shuffled X","Paired shuffled-X")
    assert len(flow)==80 and len(decoder)==80 and len(paired)==40
    bank=pd.read_csv(DEST/"cross_cell_bank_scores.csv")
    weighted=[]
    for size in [4,16,"Full"]:
        sub=bank[bank.full] if size=="Full" else bank[bank.bank==size]
        s=sub.set_index(KEY,verify_integrity=True).raw_median.rename(f"Weighted {size}")
        assert len(s)==80
        weighted.append(s)
    figs={
        "figure3a_banks":([flow,auto,direct,*weighted,shuf],80),
        "figure3b_banks":([flow,decoder,auto,*weighted],80),
        "S1_banks":([flow,ablation,direct,*weighted,shuf],len(ablation)),
        "S3_cross_cell_banks":([flow,decoder,direct,*weighted],80),
        "S4_banks":([paired,decoder,pair_shuf,*weighted],40),
    }
    for stem,(series,n) in figs.items():
        df=pd.concat(series,axis=1,join="inner").sort_index()
        assert len(df)==n and not df.isna().any().any()
        plot_panel(df,stem)
    cross_curves(bank,flow)
    low_pair_plot()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure3d-only",action="store_true")
    if parser.parse_args().figure3d_only:
        low_pair_plot()
    else:
        main()
