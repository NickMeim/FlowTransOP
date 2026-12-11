"""Submit-stage entry point and validated CSV collection."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
import archs4_centering as ac
import cohorts
from evaluation import evaluate


def auc(positive, negative):
    a,b = np.asarray(positive),np.asarray(negative)
    a,b = a[np.isfinite(a)],b[np.isfinite(b)]
    if not len(a) or not len(b):
        return np.nan
    return (rankdata(np.r_[a,b])[:len(a)].sum() - len(a)*(len(a)+1)/2)/(len(a)*len(b))


def identity_metrics(frame,fold):
    eligible = frame[frame.purpose.isin(["real_human_liver_control","mouse_liver_query"]) & ~frame.species_fit_study]
    real = eligible[eligible.path=="observed"]
    mouse = real[real.source=="mouse"]
    human = real[real.source=="human"]
    translated = eligible[(eligible.source=="human") & (eligible.path=="translation")]
    ac.check(len(mouse)>0 and set(translated.gsm)==set(human.gsm),"Missing species controls")
    summary = []
    for hs,h in human.groupby("linked_group"):
        paired = translated.set_index("gsm").loc[h.gsm]
        for ms,m in mouse.groupby("linked_group"):
            summary.append(dict(fold=fold,human_test_study=hs,mouse_test_study=ms,n_human=len(h),n_mouse=len(m),
                                observed_species_auc=auc(m.mouse_identity,h.mouse_identity),
                                observed_human_mean=h.mouse_identity.mean(), observed_mouse_mean=m.mouse_identity.mean(),
                                translated_h2m_mean=paired.mouse_identity.mean(),
                                h2m_shift_from_input=(paired.mouse_identity.to_numpy()-h.mouse_identity.to_numpy()).mean(),
                                h2m_minus_observed_mouse=paired.mouse_identity.mean()-m.mouse_identity.mean()))
    return summary


def tissue_metrics(frame,fold):
    tr = frame[(frame.source=="mouse") & (frame.path=="translation")]
    liver = tr[tr.tissue_hint=="liver"]
    bg = tr[tr.purpose=="atlas_non_liver"]
    ac.check(len(bg)>0 and len(liver)>0,"Missing tissue comparison")
    rows = []
    for (purpose,lg),left in liver.groupby(["purpose","linked_group"]):
        for (tissue,rg),right in bg.groupby(["tissue_hint","linked_group"]):
            rows.append(dict(fold=fold,liver_panel=purpose,liver_study=lg,background_study=rg,
                             background_tissue=tissue,n_liver=len(left),n_background=len(right),
                             valid_cosine_liver=left.cosine_liver.count(),valid_cosine_background=right.cosine_liver.count(),
                             valid_rank_liver=left.liver_midrank.count(),valid_rank_background=right.liver_midrank.count(),
                             mean_cosine_difference=left.cosine_liver.mean()-right.cosine_liver.mean(),
                             mean_rank_improvement=right.liver_midrank.mean()-left.liver_midrank.mean(),
                             cosine_auc=auc(left.cosine_liver,right.cosine_liver),
                             rank_auc=auc(-left.liver_midrank,-right.liver_midrank)))
    return rows


def parity(frame,fold):
    old = pd.read_csv(Path(__file__).with_name("reference") / "control_scores.csv")
    ae = pd.read_csv(Path(__file__).with_name("reference") / "human_reconstruction.csv")
    for source,path,prior in (("mouse","translation",old[old.purpose=="mouse_liver_query"]),
                              ("human","observed",old[old.purpose=="real_human_liver_control"]),
                              ("human","reconstruction",ae)):
        prev=prior[prior.fold==fold].set_index("gsm").sort_index()
        current=frame[(frame.source==source)&(frame.path==path)&
                      frame.purpose.isin(["mouse_liver_query","real_human_liver_control"])].set_index("gsm").sort_index()
        ac.check(prev.index.equals(current.index),"Frozen specimen mismatch")
        for col in ["liver_midrank","cosine_liver"] + (["model_centered","fixed_centered"] if source=="mouse" else []):
            np.testing.assert_allclose(current[col],prev[col],rtol=0,atol=1e-5)


def collect(args):
    groups,identities,tissues=[],[],[]
    temp = args.run/"expanded.partial"
    with ZipFile(temp,"w",ZIP_DEFLATED) as z:
        for name in ("atlas.csv","atlas_coverage.csv","study_overlap.csv"):
            z.write(args.run/name,name)
        for fold in range(10):
            out=args.run/f"fold{fold}"
            profile=pd.read_csv(out/"profiles.csv")
            if fold in (0,5):
                parity(profile,fold)
            groups.append(pd.read_csv(out/"metrics.csv"))
            identities.extend(identity_metrics(profile,fold))
            tissues.extend(tissue_metrics(profile,fold))
            for name in ("profiles.csv","panel_exposure.csv","gaussian.csv","metrics.csv"):
                z.write(out/name,f"fold{fold}/{name}")
            for cohort in ("cv","liver"):
                z.write(out/cohort/"scores.csv",f"fold{fold}/{cohort}_translation.csv")
                z.write(out/f"{cohort}_home.csv.gz",f"fold{fold}/{cohort}_home.csv.gz",ZIP_STORED)
        totals=pd.concat(groups)
        expected={("cv","h2m"):706103,("cv","m2h"):644806,("liver","h2m"):329540,("liver","m2h"):666050}
        ac.check(len(totals)==40 and not totals.duplicated(["fold","cohort","direction"]).any()
                 and totals.groupby(["cohort","direction"]).n.sum().to_dict()==expected,"Incomplete fold set")
        ac.check(totals.query("cohort=='liver'").groupby("direction").ordered_queries_sha256.nunique().eq(1).all(),
                 "External query membership changed")
        pairwise = pd.DataFrame(tissues)
        # Within each tissue, weight background studies and frozen liver studies equally.
        cols = ["mean_cosine_difference","mean_rank_improvement","cosine_auc","rank_auc"]
        macro = (pairwise[pairwise.liver_panel.eq("mouse_liver_query")]
                 .groupby(["fold","background_tissue"])[cols].mean().groupby("fold").mean().reset_index())
        for name,table in (("tissue_equal_weight",macro),("translation_summary",totals),("species_identity",pd.DataFrame(identities)),
                           ("tissue_identity",pd.DataFrame(tissues))):
            z.writestr(name+".csv",table.to_csv(index=False))
    result=args.run/"expanded_tenfold.zip"
    temp.replace(result)
    print(f"PASS. Return {result.resolve()}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","evaluate","collect"])
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[2] / "archs4")
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--fold",type=int,choices=range(10))
    args=p.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    if args.stage=="evaluate" and args.fold is None:
        p.error("--fold required for evaluation")
    {"prepare":cohorts.prepare,"evaluate":evaluate,"collect":collect}[args.stage](args)
