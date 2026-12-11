"""Summarize the v3 ARCHS4 archive. Run with python analyze_tenfold.py."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "tenfold_results"
HUMAN, MOUSE = "real_human_liver_control", "mouse_liver_query"
CC = "GSE199702"
METRICS = ["mean_cosine_difference", "mean_rank_improvement", "cosine_auc", "rank_auc"]
PATHS = ["observed", "reconstruction", "cycle", "translation"]
FOLDS = range(10)


def auc(a, b):
    return (rankdata(np.r_[a,b])[:len(a)].mean() - (len(a)+1)/2) / len(b)


def analyze(archive_path):
    tables = {}
    home, gauss, ranks, freqs, fixed, species, sex, paired, exposure = ([] for _ in range(9))
    cv_seen = {"human":set(), "mouse":set()}
    ext_ids = {}
    archive = ZipFile(archive_path)
    def read(key, **kwargs):
        with archive.open(key) as src:
            return pd.read_csv(src, **kwargs)
    with archive:
        assert archive.testzip() is None
        tr = read("translation_summary.csv")
        assert len(tr)==40 and not tr.duplicated(["fold","cohort","direction"]).any()
        assert tr.groupby(["cohort","direction"]).n.sum().to_dict()=={("cv","h2m"):706103,("cv","m2h"):644806,("liver","h2m"):329540,("liver","m2h"):666050}
        tissue, identity = read("tissue_identity.csv"), read("species_identity.csv")
        macro = read("tissue_equal_weight.csv").set_index("fold")
        recalc = tissue[tissue.liver_panel.eq(MOUSE)].groupby(["fold","background_tissue"])[METRICS].mean().groupby("fold").mean()
        np.testing.assert_allclose(macro[METRICS],recalc,atol=1e-12)
        assert len(identity)==60 and len(identity.drop_duplicates(["fold","human_test_study","mouse_test_study"]))==60
        tables.update(translation=tr, tissue_equal_weight=macro.reset_index(), tissue_studies=tissue,
                      species_pairs=identity, coverage=read("atlas_coverage.csv"), study_overlap=read("study_overlap.csv"))
        reference = ROOT.parent / "learning/archs4_liver/reference"
        previous = pd.read_csv(reference / "control_scores.csv")
        old_ae = pd.read_csv(reference / "human_reconstruction.csv")
        for f in FOLDS:
            print("Checking fold",f,flush=True)
            def fold_read(name, **kwargs):
                return read(f"fold{f}/{name}", **kwargs)
            p=fold_read("profiles.csv")
            assert set(p.path)==set(PATHS) and p.groupby("gsm").size().eq(4).all() and not p.duplicated(["gsm","path"]).any()
            assert not p.in_model_training.any()
            exp=fold_read("panel_exposure.csv").assign(fold=f)
            exposure.append(exp)
            obs=p[p.path.eq("observed")]
            selected={s:set(obs.loc[obs.purpose.eq(purpose),"gsm"]) for s,purpose in [("human",HUMAN),("mouse",MOUSE)]}
            assert tuple(map(len,selected.values()))==(424,1286)
            g=fold_read("gaussian.csv").assign(fold=f)
            gauss.append(g)
            for cohort in ["cv","liver"]:
                h=fold_read(cohort+"_home.csv.gz", compression="gzip")
                trans=fold_read(cohort+"_translation.csv")
                for direction,s in [("h2m","human"),("m2h","mouse")]:
                    d=trans[trans.direction.eq(direction)]
                    ref=tr.query("fold==@f and cohort==@cohort and direction==@direction").iloc[0]
                    ids=set(d.sample_id)
                    assert len(d)==len(ids)==ref.n and len(d)==ref.raw_valid==ref.centered_valid
                    np.testing.assert_allclose([d.pearson_raw.mean(),d.pearson_centered.mean(),(d.pearson_raw.fillna(0)-d.archived_raw).abs().max()],
                                               [ref.raw_mean,ref.centered_mean,ref.max_raw_error],atol=1e-12)
                    if cohort=="cv":
                        assert cv_seen[s].isdisjoint(ids)
                        cv_seen[s].update(ids)
                    else:
                        assert ids==ext_ids.setdefault(s,ids) and selected[s]<=ids
                    hs=h[h.species.eq(s)]
                    assert len(hs)==2*len(ids) and not hs.duplicated(["gsm","path"]).any()
                    for path, group in hs.groupby("path"):
                        assert set(group.gsm)==ids
                        subsets=[(cohort,group)]
                        if cohort=="liver":
                            subsets.append(("curated_liver",group[group.gsm.isin(selected[s])]))
                        for name,sub in subsets:
                            assert g.query("cohort==@name and species==@s and path==@path").n.item()==len(sub)
                            row=dict(fold=f,cohort=name,species=s,path=path,n=len(sub))
                            for col in ["raw_native","centered_native","centered_matched"]:
                                row[col]=sub[col].mean()
                                row[col+"_valid"]=sub[col].count()
                            home.append(row)
                            if f in (0,5) and name=="curated_liver" and s=="human" and path=="reconstruction":
                                check=old_ae[old_ae.fold.eq(f)].set_index("gsm").loc[sub.gsm]
                                np.testing.assert_allclose(sub.centered_matched,check.reconstruction_centered_r,atol=1e-5,rtol=0)
                    if cohort=="liver" and s=="mouse":
                        m=p[p.purpose.eq(MOUSE)&p.path.eq("translation")].copy()
                        m["model_raw"]=d.set_index("sample_id").loc[m.gsm,"pearson_raw"].to_numpy()
                        np.testing.assert_allclose(m.model_centered,d.set_index("sample_id").loc[m.gsm,"pearson_centered"],atol=1e-8)
                        for scale in ["raw","centered"]:
                            diff=m["model_"+scale]-m["fixed_"+scale]
                            fixed.append(dict(fold=f,scale=scale,n=len(m),model=m["model_"+scale].mean(),fixed=m["fixed_"+scale].mean(),
                                              difference=diff.mean(),model_wins=(diff>0).sum()))
            q=p[p.output_species.eq("human")&p.purpose.isin([HUMAN,MOUSE])]
            for (purpose,path),sub in q.groupby(["purpose","path"]):
                sims=sub.filter(regex="^cosine_").to_numpy()
                liver=sub.cosine_liver.to_numpy()[:,None]
                recomputed=1+(sims>liver+1e-8).sum(axis=1)+((np.abs(sims-liver)<=1e-8).sum(axis=1)-1)/2
                np.testing.assert_array_equal(recomputed,sub.liver_midrank)
                if f in (0,5) and path in ("observed","translation","reconstruction"):
                    hist=old_ae if path=="reconstruction" else previous[previous.purpose.eq(purpose)]
                    align=hist[hist.fold.eq(f)].set_index("gsm").loc[sub.gsm]
                    np.testing.assert_allclose(sub[["liver_midrank","cosine_liver"]],align[["liver_midrank","cosine_liver"]],atol=1e-5,rtol=0)
                ranks.append(dict(fold=f,purpose=purpose,path=path,n=len(sub),median_rank=np.median(recomputed),
                                  mean_rank=recomputed.mean(),top1=sub.liver_unique_first.sum(),tied_first=sub.liver_tied_first.sum(),
                                  mean_cosine=sub.cosine_liver.mean(),ae_ref_median_rank=sub.ae_reference_liver_rank.median(),
                                  ae_ref_mean_cosine=sub.ae_reference_liver_cosine.mean()))
                for rank,n in sub.liver_midrank.value_counts().items():
                    freqs.append(dict(fold=f,path=path,rank=rank,n=n,fraction=n/len(sub)))
            ident=p[p.purpose.isin([HUMAN,MOUSE])&~p.species_fit_study]
            for (s,path),sub in ident.groupby(["source","path"]):
                species.append(dict(fold=f,source=s,path=path,n=len(sub),study_balanced_mean=sub.groupby("linked_group").mouse_identity.mean().mean()))
            for (s,path,study),sub in p[p.purpose.isin([HUMAN,MOUSE]) & p.sex.isin(["female","male"])].groupby(["source","path","linked_group"]):
                male=sub.loc[sub.sex.eq("male"),"human_sex_score"]
                female=sub.loc[sub.sex.eq("female"),"human_sex_score"]
                if len(male) and len(female):
                    sex.append(dict(fold=f,source=s,path=path,study=study,n_male=len(male),n_female=len(female),
                                    auc=auc(male,female),male_minus_female=male.mean()-female.mean()))
            cc=p[p.linked_group.eq(CC)&p.path.eq("translation")]
            for metric,label,sign in [("cosine_liver","cosine",1),("liver_midrank","rank", -1)]:
                w=cc.pivot(index="unit",columns="tissue_hint",values=metric)
                assert w.shape==(116,3) and w.notna().all().all()
                for organ in ["heart","kidney"]:
                    delta=sign*(w.liver-w[organ])
                    paired.extend(dict(fold=f,unit=unit,organ=organ,metric=label,advantage=v) for unit,v in delta.items())
        assert all(cv_seen[s].isdisjoint(ext_ids[s]) for s in cv_seen)
    tables.update(home=pd.DataFrame(home),gaussian=pd.concat(gauss),rank=pd.DataFrame(ranks),rank_frequency=pd.DataFrame(freqs),
                  fixed=pd.DataFrame(fixed),species=pd.DataFrame(species),sex=pd.DataFrame(sex),reference_exposure=pd.concat(exposure))
    paired=pd.DataFrame(paired)
    paired["strain"]=paired.unit.str.split().str[0]
    # Keep both sexes and all checkpoint predictions together in each resampled strain.
    res=[]
    for (organ,metric),part in paired.groupby(["organ","metric"]):
        effect=part.groupby("strain").advantage.mean().to_numpy()
        assert len(effect)==58
        rng=np.random.default_rng(20261202)
        lo,hi=np.quantile(rng.choice(effect,(10000,len(effect))).mean(axis=1),[.025,.975])
        res.append(dict(organ=organ,metric=metric,mean_advantage=effect.mean(),ci_low=lo,ci_high=hi,n_strains=len(effect)))
    tables.update(matched_by_fold=paired.groupby(["fold","organ","metric"]).advantage.mean().reset_index(),
                  matched_strain_bootstrap=pd.DataFrame(res))
    return tables

COLORS=["#2a6a87","#c16c37","#51816a","#765586"]
plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.titlelocation":"left","axes.titleweight":"bold",
                     "axes.labelcolor":"#233547","text.color":"#233547","axes.edgecolor":"#798591"})


def boxes(ax, series, tick, *, connected=False):
    a=np.asarray(series)
    x=np.arange(len(a))
    if connected:
        ax.plot(x[:,None]+np.linspace(-.11,.11,a.shape[1]),a,color="#afbac3",linewidth=.65,alpha=.72,zorder=1)
    for i,values in enumerate(a):
        color=COLORS[i%len(COLORS)]
        ax.boxplot(values,positions=[i],widths=.46,showfliers=False,patch_artist=True,
                   boxprops={"facecolor":"white","edgecolor":color},whiskerprops={"color":color},
                   capprops={"color":color},medianprops={"color":color,"linewidth":2})
        ax.scatter(i+np.linspace(-.11,.11,len(values)),values,s=14,color=color,zorder=3,edgecolors="white",linewidths=.3)
    ax.set_xticks(x,tick)
    ax.grid(axis="y",alpha=.16)


def figures(t):
    def values(table,col,**filters):
        data=t[table]
        for k,v in filters.items():
            data=data[data[k].eq(v)]
        a=data.sort_values("fold")[col].to_numpy()
        assert len(a)==10
        return a

    def head(fig,title,subtitle):
        fig.text(.075,.959,title,size=20,weight="bold")
        fig.text(.076,.927,subtitle,size=10)
        fig.subplots_adjust(left=.095,right=.97,top=.858,bottom=.11,hspace=.95,wspace=.50)
    def foot(fig,text):
        fig.text(.075,.032,text,size=8.4)
    home_labels=["Human\nAE","Human\ncycle","Mouse\nAE","Mouse\ncycle"]
    hp=[(s,p) for s in ["human","mouse"] for p in ["reconstruction","cycle"]]
    with PdfPages(OUT/"tenfold_figures.pdf") as pdf:
        fig,axes=plt.subplots(2,3,figsize=(13,8))
        head(fig,"Recovery of the input profile","Each point represents one checkpoint. AE = direct autoencoder reconstruction. The cycle returns to the input species through both flows.")
        for ax,cohort,title in [(axes[0,0],"cv","A   Ordinary validation"),(axes[0,1],"curated_liver","B   Curated external liver")]:
            boxes(ax,[values("home","centered_native",species=s,path=p,cohort=cohort) for s,p in hp],home_labels)
            ax.set(title=title,ylabel="Mean centered Pearson r\n(native genes)",ylim=(-.22,1.02))
        rank_paths=["observed","reconstruction","cycle","translation"]
        rank_labels=["Human\nobserved","Human\nAE","Human\ncycle","Mouse\nto human"]
        ax=axes[0,2]
        boxes(ax,[values("rank","median_rank",path=p) for p in rank_paths],rank_labels)
        ax.axhline(4,ls="--",color="#666",lw=1)
        ax.set(title="C   Human liver rank",ylabel="Within-fold median rank",ylim=(7.35,.65),yticks=range(1,8))
        for ax,col,title in [(axes[1,0],"pearson_mu","D   Decoder mean"),(axes[1,1],"pearson_var","E   Decoder variance")]:
            boxes(ax,[values("gaussian",col,species=s,path=p,cohort="curated_liver") for s,p in hp],home_labels)
            ax.set(title=title,ylabel="Cross-gene Pearson r\n(curated liver)",ylim=(0,1.02))
        ax=axes[1,2]
        freq=t["rank_frequency"].groupby(["path","rank"]).fraction.sum().unstack(fill_value=0).reindex(rank_paths)/10
        rank_colors=["#174f6a","#437994","#74a1af","#a6c1bd","#dbb78e","#c88662","#965d5b"]
        bottom=np.zeros(4)
        for rank,frac in freq.items():
            ax.bar(range(4),frac,bottom=bottom,color=rank_colors[int(rank)-1],label=str(int(rank)),width=.68)
            bottom+=frac
        ax.set_xticks(range(4),rank_labels)
        ax.set(title="F   Distribution of liver ranks",ylabel="Mean fraction of specimens",ylim=(0,1.23),yticks=[0,.25,.5,.75,1])
        ax.legend(ncol=7,loc="upper center",bbox_to_anchor=(.5,1.01),frameon=False,fontsize=7,columnspacing=.5,handlelength=.8,title_fontsize=7)
        foot(fig,"Boxes show the median and interquartile range across ten fold summaries. The dashed line marks expected rank under random tissue labeling (4 of 7).\nExternal panels reuse 424 human and 1,286 mouse liver specimens across checkpoints. Panels D–E compare average decoder outputs with observed gene means or variances.")
        pdf.savefig(fig); plt.close(fig)
        fig,axes=plt.subplots(2,3,figsize=(13,8))
        head(fig,"What does one-way translation preserve?","Species resemblance, anatomical specificity and conservation of the source expression pattern are evaluated separately.")
        ax=axes[0,0]
        sp=[("human","observed"),("human","translation"),("mouse","reconstruction"),("mouse","observed")]
        boxes(ax,[values("species","study_balanced_mean",source=s,path=p) for s,p in sp],
              ["Human\nobserved","Human\nto mouse","Mouse\nAE","Mouse\nobserved"])
        ax.set(title="A   Species identity in liver",ylabel="Mean mouse identity score")
        ax=axes[0,1]
        boxes(ax,[values("tissue_equal_weight",c) for c in ["cosine_auc","rank_auc"]],["Liver cosine","Liver rank"],connected=True)
        ax.axhline(.5,ls="--",color="grey",lw=1)
        ax.set(title="B   Liver vs. non-liver inputs",ylabel="Study- and tissue-balanced AUROC",ylim=(0,1.04))
        ax=axes[0,2]
        boxes(ax,[values("matched_by_fold","advantage",organ=o,metric="cosine") for o in ["heart","kidney"]],["Heart","Kidney"],connected=True)
        ax.axhline(0,ls="--",color="grey",lw=1)
        ax.set(title="C   Matched tissue controls",ylabel="Liver minus comparator cosine\n(GSE199702)")
        ax=axes[1,0]
        boxes(ax,[values("fixed",c,scale="centered") for c in ["model","fixed"]],["Translation","Fixed liver mean"],connected=True)
        ax.set(title="D   Curated mouse liver",ylabel="Mean centered source–target r",ylim=(0,.75))
        for ax,cohort,title in [(axes[1,1],"cv","E   Ordinary validation"),(axes[1,2],"liver","F   External liver-related pool")]:
            pairs=[(d,c) for d in ["h2m","m2h"] for c in ["raw_mean","centered_mean"]]
            boxes(ax,[values("translation",c,cohort=cohort,direction=d) for d,c in pairs],
                  ["H→M\nraw","H→M\ncentered","M→H\nraw","M→H\ncentered"])
            ax.axhline(0,ls="--",color="grey",lw=1)
            ax.set(title=title,ylabel="Mean source–target Pearson r",ylim=(-.13,.77))
        foot(fig,"Each point represents one checkpoint. In A, the fitted human and mouse centroids define scores 0 and 1. In B, 0.5 marks chance discrimination.\nIn C, each checkpoint compares liver with heart or kidney in the same 116 strain/sex units. In D–F, correlations use 15,666 matched gene symbols.")
        pdf.savefig(fig); plt.close(fig)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Summarize all ten evaluated ARCHS4 folds.")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    OUT = args.out
    tables = analyze(args.archive)
    OUT.mkdir(parents=True, exist_ok=True)
    with ZipFile(OUT/"tenfold_source_tables.zip","w",ZIP_DEFLATED) as z:
        for name,table in tables.items():
            z.writestr(name+".csv",table.to_csv(index=False))
    figures(tables)
