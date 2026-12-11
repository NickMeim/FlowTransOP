"""Combine frozen Wave A and B held-out scores with equal weighting of cells."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from audit_wave_b import A, BASE, OUT
from revision_data import load_manifest

METHODS={"reference":("FlowTransOP","#155b86"),"shuffled_x":("Shuffled-X","#c06c22"),
         "training_reference_weighted":("Weighted, all targets","#007967"),"target_training_mean":("Training mean","#646875")}
BRACKETS=["Random","Rank 4","Rank 3","Rank 2","Rank 1","Overlap"]
LIMITED={"weighted_4":("Weighted, 4 targets","#80649d"),
         "weighted_16":("Weighted, 16 targets","#488996")}
SCORES=["pearson_flat","pearson_training_mean_removed","pearson_per_gene_mean",
        "mse_improvement_over_mean","rmse","prediction_variance_ratio","train_gene_correlation","overlap_count"]


def main():
    waves=[]
    for wave,path in [("a",A/"heldout.csv"),("b",OUT/"wave_b_heldout.csv")]:
        d=pd.read_csv(path,low_memory=False)
        d=d[d.baseline.isin(METHODS)].copy()
        expected={j["task_id"] for j in json.loads((BASE/f"wave_{wave}_jobs.json").read_text())}
        assert set(d.task_id)==expected
        waves.append(d.assign(wave=wave))
    d=pd.concat(waves,ignore_index=True)
    assert len(d)==8960 and not d.duplicated(["task_id","direction","baseline"]).any()
    plot_methods=METHODS.copy()
    decoder_path=OUT/"within_cell_decoder_scores.csv"
    if decoder_path.is_file():
        decoder=pd.read_csv(decoder_path)
        manifest=load_manifest(BASE/"manifest.json")
        assert len(decoder)==4480 and decoder.manifest_sha256.eq(manifest["content_sha256"]).all()
        assert decoder.epochs.eq(1000).all() and decoder.baseline.eq("consensus_decoder").all()
        decoder=decoder[decoder.split=="test"]
        identity=["task_id","direction","cell","fold","partition","n_samples"]
        metadata=d[d.baseline=="reference"][identity+["train_gene_correlation","overlap_count"]]
        checked=metadata.merge(decoder,on=identity,how="outer",validate="one_to_one",indicator=True)
        assert len(checked)==2240 and checked["_merge"].eq("both").all()
        assert np.isfinite(checked[["pearson_flat","pearson_training_mean_removed"]]).all().all()
        d=pd.concat([d,checked.drop(columns="_merge")],ignore_index=True)
        plot_methods["consensus_decoder"]=("Consensus decoder","#284e42")
    d["bracket"]=d.partition.str.replace(r"existing_random_iter\d+","Random",regex=True).str.replace(r"overlap_repeat\d+","Overlap",regex=True).str.replace("disjoint_rank","Rank ",regex=False)
    keys=["cell","fold","direction","baseline","bracket"]
    gr=d.groupby(keys)
    counts=gr.size().reset_index(name="n")
    assert (counts.n==np.where(counts.bracket.isin(["Random","Overlap"]),5,1)).all()
    fold=gr[SCORES].mean().reset_index()
    cell=fold.groupby(["cell","bracket","baseline"])[SCORES].mean().reset_index()
    assert len(cell)==16*6*len(plot_methods)
    med=cell.groupby(["bracket","baseline"])[SCORES].median()
    d.to_csv(OUT/"combined_directional_scores.csv",index=False)
    cell.to_csv(OUT/"cell_means.csv",index=False)
    med.to_csv(OUT/"bracket_medians.csv")
    bank_file=OUT/"bank_size"/"cell_curves.csv"
    if bank_file.exists():
        bank=pd.read_csv(bank_file)
        parts=dict(zip(["existing_random_iter0","disjoint_rank4","disjoint_rank3","disjoint_rank2",
                        "disjoint_rank1","overlap_repeat0"],BRACKETS))
        subset=bank[bank.capacity.isin(["4","16"])].copy()
        subset["bracket"]=subset.partition.map(parts)
        subset["baseline"]="weighted_"+subset.capacity.astype(str)
        subset=subset.rename(columns={"raw_median":"pearson_flat","centered_median":"pearson_training_mean_removed"})
        cols=["cell","bracket","baseline","pearson_flat","pearson_training_mean_removed"]
        cell=pd.concat([cell,subset[cols]],ignore_index=True)
        plot_methods.update(LIMITED)
    plot_med=cell.groupby(["bracket","baseline"])[["pearson_flat","pearson_training_mean_removed"]].median()
    fig,axs=plt.subplots(2,2,figsize=(10.3,6.6),sharey="row",gridspec_kw={"width_ratios":[1,1.6]})
    for i,(metric,title) in enumerate([("pearson_flat","Raw pooled Pearson r"),("pearson_training_mean_removed","Centered pooled Pearson r")]):
        left,right=axs[i]
        shown={key:value for key,value in plot_methods.items() if i==0 or key!="target_training_mean"}
        for k,(method,(name,color)) in enumerate(shown.items()):
            if i and method=="target_training_mean":
                continue
            val=plot_med.xs(method,level="baseline").loc[BRACKETS[:-1],metric]
            train_r=med.xs("reference",level="baseline").loc[BRACKETS[:-1],"train_gene_correlation"]
            left.plot(train_r,val,color=color,lw=1.6,marker="o",ms=3,
                      ls="--" if method in LIMITED or method=="consensus_decoder" else "-")
            values=[cell[(cell.baseline==method)&(cell.bracket==br)][metric] for br in BRACKETS]
            n=len(shown)
            b=right.boxplot(values,positions=np.arange(6)+(k-(n-1)/2)*(.75/n),widths=.64/n,
                            patch_artist=True,manage_ticks=False,medianprops={"color":"black"},flierprops={"markersize":2})
            for patch in b["boxes"]:
                patch.set_facecolor(color)
                patch.set_alpha(.82)
        left.set_ylabel(title)
        left.set_xlim(-.03,.68)
        right.set_xticks(range(6),BRACKETS)
        for a in [left,right]:
            a.spines[["right","top"]].set_visible(False)
            a.grid(axis="y",alpha=.18)
            a.set_axisbelow(True)
    for ax,letter in zip(axs[0],("A","B")):
        ax.text(0,1.025,letter,transform=ax.transAxes,fontweight="bold")
    axs[1,0].set_xlabel("Median training-set gene correlation")
    axs[1,1].set_xlabel("Gene partition")
    fig.legend(handles=[Line2D([],[],lw=3,color=c,label=n) for n,c in plot_methods.values()],
               loc="upper center",ncol=3,frameon=False)
    fig.tight_layout(rect=[0,0,1,.9])
    for ext in ["pdf","png"]:
        fig.savefig(OUT/f"figure4_draft.{ext}",dpi=200,bbox_inches="tight")
    plt.close(fig)
    # Pair methods within each cell line on the original random-landmark regime.
    hard=cell[cell.bracket=="Random"].copy()
    cells=hard[hard.baseline=="reference"].sort_values("pearson_training_mean_removed").cell.tolist()
    fig,axes=plt.subplots(1,2,figsize=(8.8,5.8),sharey=True,sharex=True)
    for ax,metric,title in zip(axes,["pearson_flat","pearson_training_mean_removed"],["Raw pooled r","Centered pooled r"]):
        mat=hard.pivot(index="cell",columns="baseline",values=metric).loc[cells]
        y=np.arange(len(cells))
        ax.hlines(y,mat.min(axis=1),mat.max(axis=1),color="#c0c4c8",lw=1)
        for method,(name,color) in plot_methods.items():
            ax.scatter(mat[method],y,s=23,label=name,color=color)
        ax.axvline(0,lw=.7,color="#bdc1c3")
        ax.set_yticks(y,cells)
        ax.set_xlabel(title)
        ax.spines[["right","top"]].set_visible(False)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="upper center",frameon=False)
    fig.tight_layout(rect=[0,0,1,.89])
    for ext in ["png","pdf"]:
        fig.savefig(OUT/f"S3_random_landmarks_heldout.{ext}",dpi=200,bbox_inches="tight")
    plt.close(fig)
    print(med.pearson_training_mean_removed.unstack().loc[BRACKETS].round(4))
    print(med.pearson_flat.unstack().loc[BRACKETS].round(4))
    print(med.loc["Random"].round(4).to_string())
    print("Overlap shared gene range",d.loc[d.bracket=="Overlap","overlap_count"].agg(["min","max"]).tolist())


if __name__=="__main__":
    main()
