"""Summarize measured reference model costs from the Wave A phase records."""
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from retain_wave_a import OUT, ROOT

DEST = OUT / "timing"
COMPONENTS = [
    ("ae1", "Domain 1 autoencoder", "s"), ("ae2", "Domain 2 autoencoder", "s"),
    ("forward", "Forward flow, 1→2", "min"), ("reverse", "Reverse flow, 2→1", "min"),
    ("first", "One translator, two AEs + forward flow", "min"),
    ("both", "Both translators, two shared AEs + two flows", "min"),
    ("inference", "One held-out batch, one direction", "ms"),
    ("alignment", "CPU fit for the weighted baseline", "s"),
    ("allocated", "Peak allocated GPU memory, experiment", "MiB"),
    ("reserved", "Peak reserved GPU memory, experiment", "MiB"),
]
COLORS = {256:"#247a77", 512:"#a44b25"}


def task_records():
    base = ROOT / "preprocessing/preprocessed_data/revision_inputs_v1"
    jobs = pd.DataFrame(json.loads((base/"wave_a_jobs.json").read_text())).set_index("task_id")
    t = pd.read_csv(OUT / "component_times.csv")
    ref = t[(t.stage == "reference") & (t.status == "completed")]
    training = ref[ref.phase.isin(["train_flow","train_autoencoder"])].copy()
    assert training.requested_epochs.eq(1000).all() and training.starting_checkpoint_epochs.eq(0).all()
    assert set(training.precision)=={"float64"}
    training["component"] = training.direction.map({"1to2":"forward","2to1":"reverse"}).fillna(training.domain.map({1:"ae1",2:"ae2"}))
    seconds = training.pivot(index="task_id",columns="component",values="seconds")
    assert len(seconds)==480 and seconds.notna().all().all()
    data = jobs.join(seconds, validate="one_to_one")
    data["first"] = data.ae1 + data.ae2 + data.forward
    data["both"] = data["first"] + data.reverse
    assert data["first"].notna().all()
    # Two starter tasks used an earlier timing wrapper without configured_batch.
    data["batch"] = np.where(data.n_train < 950,256,512)
    recorded = training[training.configured_batch.notna()]
    assert (recorded.task_id.map(data.batch) == recorded.configured_batch).all()
    for k in ["first","both","forward","reverse"]:
        data[k] /= 60
    pred = ref[ref.phase=="predict"].merge(jobs[["n_validation"]],left_on="task_id",right_index=True)
    pred = pred[pred.n_samples==pred.n_validation]
    assert (jobs.n_train != jobs.n_validation).all() and pred.n_samples.max()<=512
    assert len(pred)==960 and pred.groupby("task_id").size().eq(2).all()
    data["inference"] = 1000 * pred.groupby("task_id").seconds.mean()
    alignment=t[(t.phase=="weighted_alignment_fit") & (t.status=="completed")]
    assert len(alignment)==480 and alignment.task_id.is_unique
    data["alignment"]=alignment.set_index("task_id").seconds
    resources = []
    with zipfile.ZipFile(OUT/"retained.zip") as z:
        for name in z.namelist():
            if not name.endswith("/runtime_environment.json"):
                continue
            prefix=name.rsplit("/",1)[0]
            env=json.loads(z.read(name))
            runtime=json.loads(z.read(prefix+"/flow/runtime.json"))
            args=json.loads(z.read(prefix+"/flow/run_plan.json"))["arguments"]
            assert args["eval_batch_size"]==512 and args["flow_steps"]==10
            resources.append(dict(task_id=Path(prefix).name,cpu_arch=env["cpu"],
                cpus=int(env["cpus_per_worker"]),gpu=env["gpu"],gpu_count=env["visible_gpu_count"],
                python=env["python"].split()[0],cuda=env["cuda"],torch=env["packages"]["torch"],
                allocated=runtime["peak_cuda_allocated_bytes"]/2**20,
                reserved=runtime["peak_cuda_reserved_bytes"]/2**20))
    data=data.join(pd.DataFrame(resources).set_index("task_id"),validate="one_to_one")
    assert not data.isna().any().any() and (data.reserved>=data.allocated).all()
    assert data[["cpu_arch","gpu","gpu_count","python","cuda","torch"]].nunique().eq(1).all()
    features = pd.read_csv(OUT/"heldout.csv",usecols=["baseline","n_features"])
    assert set(features.loc[features.baseline=="reference","n_features"])=={489}
    return data


def plot(data):
    plt.rcParams.update({"font.size":9, "axes.spines.right":False, "axes.spines.top":False,
                         "font.family":"DejaVu Sans","pdf.fonttype":42})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.6,3.8),gridspec_kw={"width_ratios":[1.35,1]})
    phases=["ae1","ae2","forward","reverse"]
    for batch,g in data.groupby("batch"):
        color=COLORS[batch]
        ax.scatter(g.n_train,g["first"],s=16,alpha=.48,color=color,edgecolors="none",rasterized=False)
        for i,k in enumerate(phases):
            q1,m,q3=g[k].quantile([.25,.5,.75]).values*(60 if k in ["forward","reverse"] else 1)
            y=3-i+(.11 if batch==256 else -.11)
            bx.plot([q1,q3],[y,y],color=color,lw=2.8,solid_capstyle="round")
            bx.scatter(m,y,color=color,s=32,zorder=3)
    ax.set_title("A   Training one translator",loc="left",weight="bold",pad=14)
    ax.set_xlabel("Training profiles per domain");ax.set_ylabel("Two autoencoders + forward flow (min)")
    ax.set_ylim(bottom=0);ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    bx.set_title("B   Time per training component",loc="left",weight="bold",pad=14)
    bx.set_xscale("log");bx.set_xlim(3,1000);bx.set_xticks([5,10,30,100,300,900],["5","10","30","100","300","900"])
    bx.set_yticks([3,2,1,0],["Domain 1 AE","Domain 2 AE","Forward flow","Reverse flow"])
    bx.set_ylim(-.5,3.5);bx.set_xlabel("Seconds (log scale)");bx.grid(axis="x",alpha=.2);bx.set_axisbelow(True)
    fig.legend(handles=[Line2D([],[],marker="o",ls="",color=c,label=f"Batch {b}  (n = {(data.batch==b).sum()})")
                        for b,c in COLORS.items()],loc="lower center",bbox_to_anchor=(.5,.01),ncol=2,frameon=False)
    fig.subplots_adjust(left=.08,right=.98,wspace=.38,bottom=.28,top=.86)
    for ext in ("pdf","png"):
        fig.savefig(DEST/f"wave_a_training_time.{ext}",dpi=200,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    d=task_records()
    d.to_csv(DEST/"per_task.csv")
    rows=[]
    for key,label,unit in COMPONENTS:
        for batch,g in d.groupby("batch"):
            low,median,high=g[key].quantile([.25,.5,.75])
            rows.append(dict(component=label,unit=unit,batch=batch,tasks=len(g),
                             median=median,q25=low,q75=high))
    stats=pd.DataFrame(rows)
    stats.to_csv(DEST/"timing_summary.csv",index=False)
    def fmt(v):
        return f"{v:.2f}"
    lines=["# Wave A timing and hardware","",
           "Measured on the within-cell reference model across 16 cell lines, five folds and six feature partitions. A task fits two autoencoders. Training the first translation direction adds one flow. The reverse direction reuses both autoencoders and adds one flow. Times below are medians with interquartile ranges across tasks.","",
           "| Measured component | Unit | Configured batch 256 (366 tasks) | Configured batch 512 (114 tasks) |",
           "|---|---|---:|---:|"]
    for _,label,unit in COMPONENTS:
        cells=[f"{fmt(r.median)} ({fmt(r.q25)}–{fmt(r.q75)})" for r in stats[stats.component==label].itertuples()]
        lines.append(f"| {label} | {unit} | "+" | ".join(cells)+" |")
    lines+=["","## Hardware and workload","",
            "| Item | Wave A measurement or setting |","|---|---|",
            f"| GPU | {d.gpu.iloc[0]}, {d.gpu_count.iloc[0]} visible device per task |",
            f"| CPU allocation | {d.cpu_arch.iloc[0]}, "+", ".join(f"{n} CPUs for {count} tasks" for n,count in d.cpus.value_counts().items())+" |",
            f"| Software | Python {d.python.iloc[0]}, PyTorch {d.torch.iloc[0]}, CUDA {d.cuda.iloc[0]} (PyTorch build) |",
            "| Training | 1,000 epochs per AE and per directional flow, FP64 model computation, 489 features per domain |"]
    for batch,g in d.groupby("batch"):
        lines.append(f"| Batch {batch} | {g.n_train.min()}–{g.n_train.max()} training profiles per domain, {g.n_validation.min()}–{g.n_validation.max()} held-out profiles per prediction call |")
    lines+=["| Prediction | 10 midpoint integration steps, evaluation batch capacity 512 |",
            "| Host memory | The main array script requested 120G per job. Peak host RSS and CPU model were unavailable in these records. |","",
            "The 480 points in panel A each represent one fit. Some points overlap because the six partitions share fold sizes. Panel B shows component medians and interquartile ranges. Both panels measure synchronized wall time for calls on one GPU, including in-call initialization and checkpoint I/O. Training totals sum the relevant completed phases from epoch zero within each task before aggregation. They exclude Slurm queueing, data loading, prediction and control fits. Batch size is the configured training size and depends on the training sample count.","",
            "Held-out inference times one call to encode, integrate, decode and return predictions for an entire validation set. Each task contributes its average across the two directional calls. These timings do not measure single-profile latency. The CPU alignment row times the independent weighted baseline fit. The flow timings already include their internal TRANSACT guidance.","",
            "GPU memory is the peak PyTorch allocator reading for each whole training and evaluation experiment, including its scheduled control arms. Reserved memory includes allocated memory. GPU memory outside the PyTorch allocator and peak host RAM require separate measurements."]
    (DEST/"timing_and_hardware.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    plot(d)


if __name__=="__main__":
    main()
