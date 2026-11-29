"""Plot per-gene and per-sample r and export pooled metrics for PC3 fold 0."""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from compare_pc3_weighted_brackets import (ROOT, RUNS, MANIFEST, EASY, HARD, METHODS,
                                           expression_predictions, saved_predictions)
from revision_data import load_manifest, manifest_tasks, task_arrays, verify_expression
from revision_metrics import axis_correlations, correlation

RUN = RUNS / "paper_pc3_rank4_rank2_v1"
OUT = ROOT / "figures/pc3_four_brackets"
TASKS = {"easy": EASY, "medium": "PC3_fold0_disjoint_rank2",
         "second_hardest": "PC3_fold0_disjoint_rank4", "hardest": HARD}


def paths(task_id):
    if task_id in (EASY, HARD):
        return saved_predictions(task_id)
    result = {}
    for method, stage in zip(METHODS[:2], ["reference", "transact_only"]):
        folder = RUN / "training/tasks" / task_id / stage / "repeat_00"
        assert (folder / "completed.json").exists()
        result[method] = folder / "2to1_test_original_inputs_and_targets_expression.npz"
    for method, stem in [(METHODS[2], "training_reference_weighted"), (METHODS[5], "target_training_mean")]:
        result[method] = RUN / "baselines" / task_id / f"2to1_{stem}_predictions.npz"
    return result


def render(name, task, data):
    train, source, truth, query = task_arrays(data, task)
    assert not set(task["genes_1"]).intersection(task["genes_2"])
    pred = expression_predictions(source, train, query, task, False)
    predictions = {METHODS[3]: (pred, truth, train.mean(0))}
    for method, path in paths(task["id"]).items():
        with np.load(path) as d:
            np.testing.assert_array_equal(d["genes"], task["genes_1"])
            np.testing.assert_array_equal(d["sample_ids"], task["test_ids"])
            np.testing.assert_allclose(d["observed"], truth, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(d["training_target_mean"], train.mean(0), rtol=1e-5, atol=1e-7)
            predictions[method] = tuple(d[k].astype(float) for k in ("predicted","observed","training_target_mean"))
    fig, axes = plt.subplots(1, 3, figsize=(11,4.3), sharex=True, sharey=True)
    methods = METHODS[:4]+[METHODS[5]]
    rows, points = [], []
    for j, (method, color) in enumerate(zip(methods, ["#20618b","#b2642c","#00816e","#70618a","#697073"])):
        p, y, mu = predictions[method]
        assert np.isfinite(p).all()
        if method == METHODS[5]:
            np.testing.assert_array_equal(p, np.broadcast_to(mu, p.shape))
        rows.append((name, method, correlation(p,y), correlation(p-mu,y-mu)))
        gene = axis_correlations(p,y,0)
        np.testing.assert_allclose(gene, axis_correlations(p-mu,y-mu,0), atol=1e-10, equal_nan=True)
        for ax, metric, values, ids in zip(axes, ["gene","sample_raw","sample_centered"],
                [gene, axis_correlations(p,y,1), axis_correlations(p-mu,y-mu,1)],
                [task["genes_1"],task["test_ids"],task["test_ids"]]):
            points.extend((method,metric,i,v) for i,v in zip(ids,values))
            if not np.isfinite(values).any():
                ax.text(.02,j,"undefined",ha="left",va="center",color="#666666",fontsize=9)
                continue
            jitter = np.random.default_rng(72).uniform(-.18,.18,len(values))
            ax.scatter(values,j+jitter,s=8,color=color,alpha=.26,edgecolor="none")
            ax.boxplot(values[np.isfinite(values)],positions=[j],vert=False,widths=.27,manage_ticks=False,
                       showfliers=False,medianprops=dict(color="#141c23",linewidth=1.7))
    for ax,title in zip(axes,["Per gene\nRaw and centered coincide","Per sample\nRaw","Per sample\nAfter gene-mean subtraction"]):
        ax.set_title(title,fontsize=10)
        ax.set(yticks=range(5),yticklabels=methods,xlim=(-1.03,1.03),ylim=(4.6,-.6),
               xticks=[-1,-.5,0,.5,1],xlabel="Pearson r")
        ax.axvline(0,color="#707070",ls="--",lw=.8,zorder=0)
        ax.grid(axis="x",alpha=.13)
        ax.spines[["top","right","left"]].set_visible(False)
    fig.suptitle(f"{name.replace('_',' ').capitalize()} PC3 bracket · fold 0 · direction 2 → 1",weight="bold")
    fig.subplots_adjust(left=.18,bottom=.22,top=.77,right=.98,wspace=.14)
    fig.text(.03,.04,"One dot per gene (489) or held-out sample (286). Boxes show the median and middle 50%.",fontsize=9)
    for ext in ["png","pdf"]:
        fig.savefig(OUT/f"{name}.{ext}",dpi=180,bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(points,columns=["method","metric","id","r"]).to_csv(OUT/f"{name}_points.csv",index=False,na_rep="NA")
    rows.append((name,METHODS[4],None,None))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("brackets",nargs="+",choices=TASKS)
    names = parser.parse_args().brackets
    manifest = load_manifest(MANIFEST)
    expression = manifest["expression"]["path"]
    verify_expression(manifest,expression)
    tasks = {t["id"]: t for t in manifest_tasks(manifest,manifest["expression"]["ordered_genes"])}
    cols = {g for name in names for key in ("genes_1","genes_2") for g in tasks[TASKS[name]][key]}
    data = pd.read_csv(expression,usecols=[pd.read_csv(expression,nrows=0).columns[0],*cols],index_col=0)
    OUT.mkdir(exist_ok=True,parents=True)
    rows = [row for name in names for row in render(name,tasks[TASKS[name]],data)]
    frame = pd.DataFrame(rows,columns=["bracket","method","pooled_r","centered_pooled_r"])
    frame.to_csv(OUT/("pooled_"+"_".join(names)+".csv"),index=False,na_rep="NA")
    print(frame.round(4).to_string(index=False))
