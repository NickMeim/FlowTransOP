"""Fixed-alignment target-bank sensitivity, direction 2 to 1."""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from compare_pc3_weighted_brackets import ROOT, RUNS, MANIFEST, METHODS, expression_predictions
from plot_pc3_bracket_distributions import TASKS, paths
from revision_data import load_manifest, manifest_tasks, task_arrays, verify_expression
from revision_metrics import correlation

OUT = ROOT / "figures/reference_size_study"
MCF = RUNS / "mcf7_fold1_paper_v1"
SEEDS = range(20261103, 20261133)


def evaluate(name, task, arrays, baseline, files):
    target, source, truth, query = arrays
    mu = target.mean(0)
    with np.load(baseline/"2to1_weights.npz") as d:
        np.testing.assert_array_equal(d["reference_ids"],task["train_ids"])
        np.testing.assert_array_equal(d["query_ids"],task["test_ids"])
        weights = d["normalized_weights"].copy()
        weights[d["fallback"]] = 0
    comparison = []
    predictions = {METHODS[3]: expression_predictions(source,target,query,task,False)}
    for method, path in files.items():
        with np.load(path) as d:
            np.testing.assert_array_equal(d["genes"],task["genes_1"])
            np.testing.assert_array_equal(d["sample_ids"],task["test_ids"])
            np.testing.assert_allclose(d["observed"],truth,rtol=1e-6,atol=1e-7)
            np.testing.assert_allclose(d["training_target_mean"],mu,rtol=1e-5,atol=1e-7)
            predictions[method] = d["predicted"].astype(float)
    for method,pred in predictions.items():
        comparison.append((name,method,correlation(pred,truth),
                           None if method==METHODS[5] else correlation(pred-mu,truth-mu)))
    assert not set(task["genes_1"]).intersection(task["genes_2"])
    comparison.append((name,METHODS[4],None,None))
    rows, effective = [], []
    n = len(target)
    sizes = sorted({min(k,n) for k in [1,4,16,64,256,n]})
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(n)
        for k in sizes:
            if k == n and seed != SEEDS.start:
                continue
            idx = order[:k]
            w = weights[:,idx].copy()
            totals = w.sum(1)
            empty = totals == 0
            w[empty] = 1/k
            w[~empty] /= totals[~empty,None]
            pred = w @ target[idx]
            if k == n:
                np.testing.assert_allclose(pred,predictions[METHODS[2]],atol=1e-11)
            neff = 1/(w*w).sum(1)
            effective.append(pd.DataFrame(dict(bracket=name,seed=seed,size=k,sample_id=task["test_ids"],
                                                effective_n=neff,fallback=empty)))
            rows.append((name,seed,k,correlation(pred,truth),correlation(pred-mu,truth-mu),
                         empty.sum(),np.median(neff[~empty]) if (~empty).any() else np.nan))
    return rows,comparison,effective


def main(cell):
    pc3 = cell == "PC3"
    m = load_manifest(MANIFEST if pc3 else ROOT/"data/mcf7_fold1_random_full_matrix_v1/manifest.json")
    ids = TASKS if pc3 else {"hardest":"MCF7_iter0_fold1"}
    tasks = {t["id"]:t for t in manifest_tasks(m,m["expression"]["ordered_genes"])}
    expression = m["expression"]["path"]
    verify_expression(m,expression)
    cols = {g for tid in ids.values() for key in ("genes_1","genes_2") for g in tasks[tid][key]}
    data = pd.read_csv(expression,usecols=[pd.read_csv(expression,nrows=0).columns[0],*cols],index_col=0)
    rows, comparisons, details = [], [], []
    for name,tid in ids.items():
        if pc3:
            files = paths(tid)
            baseline = files[METHODS[2]].parent
        else:
            baseline = MCF/"baselines"/tid
            files = {method:baseline/f"2to1_{stem}_predictions.npz" for method,stem in
                     [(METHODS[2],"training_reference_weighted"),(METHODS[5],"target_training_mean")]}
            for method,stage in zip(METHODS,["reference","transact_only"]):
                trial = MCF/"training/tasks"/tid/stage/"repeat_00"
                assert (trial/"completed.json").exists()
                files[method] = trial/"2to1_test_original_inputs_and_targets_expression.npz"
        r,c,e = evaluate(name,tasks[tid],task_arrays(data,tasks[tid]),baseline,files)
        rows.extend(r); comparisons.extend(c); details.extend(e)
    out = OUT/cell
    out.mkdir(parents=True,exist_ok=True)
    df = pd.DataFrame(rows,columns=["bracket","seed","size","raw","centered","fallback_count","median_effective_nonfallback"])
    cmp = pd.DataFrame(comparisons,columns=["bracket","method","raw","centered"])
    cmp.to_csv(out/"comparisons.csv",index=False,na_rep="NA")
    df.to_csv(out/"draws.csv",index=False)
    pd.concat(details).to_csv(out/"effective_counts.csv.gz",index=False)
    fig,axes = plt.subplots(2,len(ids),squeeze=False,figsize=(3.3*len(ids)+1.2,5.4),sharey=True)
    for col,name in enumerate(ids):
        grp = df[df.bracket==name].groupby("size")
        for row,metric in enumerate(["raw","centered"]):
            ax=axes[row,col]
            med=grp[metric].median()
            ax.fill_between(med.index.to_numpy(),grp[metric].quantile(.1).to_numpy(),grp[metric].quantile(.9).to_numpy(),color="#b1dad0")
            ax.plot(med.index,med,"o-",color="#007864",markersize=4,label="Weighted")
            for method,color in [(METHODS[0],"#21578b"),(METHODS[5],"#777777")]:
                val=cmp.loc[(cmp.method==method)&(cmp.bracket==name),metric].iloc[0]
                if pd.notna(val): ax.axhline(val,color=color,ls="--" if method==METHODS[0] else ":",label=method)
            ax.set_xscale("log"); ax.set_xticks(med.index,med.index,rotation=40,fontsize=8)
            if row==0: ax.set_title(name.replace("_"," ").capitalize())
            if col==0: ax.set_ylabel(metric.capitalize()+" pooled r")
    axes[0,0].legend(fontsize=7)
    fig.suptitle(cell+" · target profiles available for averaging")
    fig.text(.5,.014,"Median and 10th–90th percentiles over reference draws; alignment fixed.",ha="center",fontsize=8)
    fig.tight_layout(rect=[0,.04,1,.96])
    fig.savefig(out/"bank_size.png",dpi=165)
    print(cmp.round(4).to_string(index=False))
    print(df.groupby(["bracket","size"])[["centered","median_effective_nonfallback"]].median().round(3))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cell",choices=["PC3","MCF7"])
    main(parser.parse_args().cell)
