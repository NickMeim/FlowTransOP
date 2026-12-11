"""Fit the historical GPU TRANSACT consensus decoders on frozen cell-fold groups."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from revision_data import load_manifest, manifest_tasks, task_arrays, verify_expression
from revision_metrics import evaluate_predictions

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/"preprocessing/preprocessed_data/revision_inputs_v1/manifest.json"
EXPRESSION=ROOT/"preprocessing/preprocessed_data/CellPairs/cmap_all_genes_q1_tas03.csv"
DEST=ROOT/"results/benchmarks/within_cell_decoder"
sys.path.insert(0,str(ROOT/"learning"))
from models import Decoder
from trainingUtils import train_decoder_fold
from transact_utility_gpu import transact_align_gpu, transact_transform_gpu


def fit_task(frame, task, device, epochs):
    start=time.perf_counter()
    arrays=[x.astype(np.float32) for x in task_arrays(frame,task)]
    x=[torch.from_numpy(a).to(device) for a in arrays[:2]]
    y=[torch.from_numpy(a).to(device) for a in arrays[2:]]
    _,_,_,fit=transact_align_gpu(x[1],x[0],n_src_pcs=75,n_tgt_pcs=75,n_pv=30,
                                 kernel="rbf",gamma=5e-4,device=str(device))
    spaces=("target","source")
    torch.cuda.synchronize(device)
    alignment_seconds=time.perf_counter()-start
    batch=256 if len(x[0])<950 else 512
    params=dict(lr=.001,schedule_step_enc=200,gamma_enc=.8,dec_l2_reg=.01)
    rows=[]
    for target in (0,1):
        source=1-target
        digest=hashlib.sha256(f"within-cell-decoder:{task['id']}:{target}".encode()).digest()
        seed=int.from_bytes(digest[:4],"little")
        torch.manual_seed(seed)
        np.random.seed(seed)
        align_target=transact_transform_gpu(x[target],fit,space=spaces[target]).double()
        align_source=[transact_transform_gpu(source_data,fit,space=spaces[source]).double()
                      for source_data in (x[source],y[source])]
        assert all(torch.isfinite(a).all() for a in [align_target,*align_source])
        model=Decoder(align_target.shape[1],[256,384],x[target].shape[1],dropRate=.2,
                      bn=.6,activation=torch.nn.ELU()).to(device)
        torch.cuda.synchronize(device)
        tick=time.perf_counter()
        _,model=train_decoder_fold(params,device,x[target],align_target,model,batch,epochs)
        torch.cuda.synchronize(device)
        seconds=time.perf_counter()-tick
        with torch.no_grad():
            predictions=[model(a).cpu().numpy() for a in align_source]
        for split,pred,truth in zip(("train","test"),predictions,(arrays[target],arrays[2+target])):
            metrics,_,_=evaluate_predictions(pred,truth,arrays[target])
            rows.append(dict(task_id=task["id"],cell=task["cell"],fold=task["fold"],
                             partition=task["subset_label"],baseline="consensus_decoder",
                             direction=f"{source+1}to{target+1}",split=split,epochs=epochs,seed=seed,
                             n_samples=len(truth),n_train=len(x[target]),batch_size=batch,
                             alignment_seconds=alignment_seconds,decoder_training_seconds=seconds,
                             **metrics))
    return rows


def collect(tasks, dest, manifest_hash):
    files=dest/"tasks"
    missing=[task["id"] for task in tasks if not (files/f"{task['id']}.json").is_file()]
    if missing:
        print(f"{len(tasks)-len(missing)}/{len(tasks)} completed. First missing tasks: {', '.join(missing[:6])}")
        return
    rows=[]
    for task in tasks:
        result=json.loads((files/f"{task['id']}.json").read_text())
        assert result["manifest_sha256"]==manifest_hash
        scores=result["scores"]
        assert {(r["direction"],r["split"]) for r in scores}=={(d,s) for d in ("1to2","2to1") for s in ("train","test")}
        assert len(scores)==4 and all(r["task_id"]==task["id"] and r["epochs"]==1000 for r in scores)
        rows.extend(dict(row,manifest_sha256=manifest_hash) for row in scores)
    pd.DataFrame(rows).to_csv(dest/"within_cell_decoder_scores.csv",index=False)
    print(f"Collected {len(tasks)} tasks in {dest/'within_cell_decoder_scores.csv'}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--index",type=int,choices=range(80))
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--collect",action="store_true")
    parser.add_argument("--expression",type=Path,default=EXPRESSION)
    parser.add_argument("--output",type=Path,default=DEST)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--task")
    args=parser.parse_args()
    manifest=load_manifest(MANIFEST)
    tasks=manifest_tasks(manifest,manifest["expression"]["ordered_genes"])
    groups=sorted({(t["cell"],t["fold"]) for t in tasks})
    assert len(groups)==80 and len(tasks)==1120
    if args.collect:
        collect(tasks,args.output,manifest["content_sha256"])
        return
    columns=pd.read_csv(args.expression,nrows=0).columns
    assert list(columns[1:])==manifest["expression"]["ordered_genes"]
    if args.verify:
        verify_expression(manifest,args.expression)
        print("Verified full expression CSV, 80 cell-fold groups and 1,120 feature tasks")
        return
    group=groups[args.index]
    selected=[t for t in tasks if (t["cell"],t["fold"])==group]
    assert len(selected)==14
    if args.task:
        selected=[t for t in selected if t["id"]==args.task]
        if not selected:
            parser.error("--task must belong to the selected --index group")
    elif args.smoke:
        selected=selected[:1]
    out=args.output/("smoke" if args.smoke else "tasks")
    out.mkdir(parents=True,exist_ok=True)
    pending=[t for t in selected if not (out/f"{t['id']}.json").exists()]
    if not pending:
        print(f"{group}: requested tasks already complete")
        return
    genes={gene for t in pending for key in ("genes_1","genes_2") for gene in t[key]}
    frame=pd.read_csv(args.expression,usecols=[columns[0],*genes],index_col=0)
    assert torch.cuda.is_available(), "A CUDA GPU is required"
    device=torch.device("cuda")
    for t in pending:
        result=fit_task(frame,t,device,2 if args.smoke else 1000)
        path=out/f"{t['id']}.json"
        temporary=path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"manifest_sha256":manifest["content_sha256"],"scores":result},
                                        allow_nan=False),encoding="utf8")
        temporary.replace(path)
        print(f"Complete: {t['id']}",flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
