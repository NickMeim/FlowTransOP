"""Verify the Wave B export in one streaming pass against the frozen inputs."""
import gzip
import hashlib
import io
import itertools
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from revision_metrics import axis_correlations, correlation
from retain_wave_a import ROOT, OUT as A

OUT = A.parent / "within_cell_final"
BASE = ROOT / "preprocessing/preprocessed_data/revision_inputs_v1"


def verify_task(files, job, feat, split, manifest_hash):
    task = job["task_id"]
    mark = json.loads(files["completed.json"])
    assert mark["task_id"] == task and mark["mode"] == "training"
    cfg = json.loads(files["launch_config.json"])
    assert cfg["task"] == job and cfg["manifest_sha256"] == manifest_hash
    args = json.loads(files["flow/run_plan.json"])["arguments"]
    assert (args["ae_epochs"],args["flow_epochs"],args["conditional_flow_lambda"]) == (1000,1000,.01)
    baseline = "baselines/" + Path(mark["baseline_outputs"]).name
    cpu = pd.read_csv(io.BytesIO(files[baseline+"/metrics.csv"])).rename(columns={"predictor":"baseline"})
    flow = pd.read_csv(io.BytesIO(files["flow/baseline_metrics.csv"]))
    flow = flow[(flow.split=="test") & (flow.evaluation_protocol=="original_inputs_and_targets")]
    data = pd.concat([cpu,flow],ignore_index=True)
    assert len(data)==8 and data.task_id.eq(task).all()
    rows = data.set_index(["direction","baseline"],verify_integrity=True)
    assert not set(split["train_ids"]) & set(split["validation_ids"])
    for direction, key in [("1to2","genes_2"),("2to1","genes_1")]:
        prefix = baseline+"/"+task+"/"+direction
        with np.load(io.BytesIO(files[prefix+"_weights.npz"])) as w:
            np.testing.assert_array_equal(w["reference_ids"],split["train_ids"])
            np.testing.assert_array_equal(w["query_ids"],split["validation_ids"])
            np.testing.assert_allclose(w["normalized_weights"].sum(1),1,atol=1e-7)
        for method in ["training_reference_weighted","reference","shuffled_x","target_training_mean"]:
            if method=="target_training_mean":
                p = np.broadcast_to(matched_mu,matched_y.shape)
                y,mu = matched_y,matched_mu
            else:
                path = (prefix+"_training_reference_weighted_predictions.npz" if method=="training_reference_weighted"
                        else f"flow/tasks/{task}/{method}/repeat_00/{direction}_test_original_inputs_and_targets_expression.npz")
                with np.load(io.BytesIO(files[path])) as f:
                    np.testing.assert_array_equal(f["genes"],feat[key])
                    np.testing.assert_array_equal(f["sample_ids"],split["validation_ids"])
                    p,y,mu = [f[k].astype(float) for k in ["predicted","observed","training_target_mean"]]
                if method=="training_reference_weighted":
                    matched_y,matched_mu=y,mu
                else:
                    np.testing.assert_allclose(y,matched_y,atol=1e-6,rtol=1e-6)
                    np.testing.assert_allclose(mu,matched_mu,atol=1e-6,rtol=1e-6)
            row=rows.loc[(direction,method)]
            residual = correlation(p-mu,y-mu)
            gr=axis_correlations(p,y,0)
            scores=[correlation(p,y),np.nan if residual is None else residual,
                    np.nanmean(gr) if np.isfinite(gr).any() else np.nan, np.sqrt(np.mean((p-y)**2))]
            np.testing.assert_allclose(scores,row[["pearson_flat","pearson_training_mean_removed","pearson_per_gene_mean","rmse"]].to_numpy(float),atol=1e-7)
    return data.assign(cell=job["cell"],fold=job["fold"],partition=job["partition"],
                       train_gene_correlation=feat["training_mean_cross_gene_pearson"],overlap_count=feat["shared_gene_count"])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest_bytes=(BASE/"manifest.json").read_bytes()
    checksum=hashlib.sha256(manifest_bytes).hexdigest()
    m=json.loads(manifest_bytes)
    feats={f["id"]:f for f in m["feature_sets"]}
    splits={s["id"]:s for s in m["splits"]}
    jobs={j["task_id"]:j for j in json.loads((BASE/"wave_b_jobs.json").read_text())}
    frames={}
    manifests=set()
    with gzip.open(A.parent/"wave_b_heldout_results.tar.gz","rb") as g, tarfile.open(fileobj=g,mode="r|",bufsize=1024*1024) as tar:
        for task,group in itertools.groupby(tar,key=lambda e:e.name.split("/")[1] if e.name.startswith("training/") else None):
            files={}
            for entry in group:
                if task is None:
                    n=Path(entry.name).name
                    assert tar.extractfile(entry).read()==(BASE/n).read_bytes()
                    manifests.add(n)
                else:
                    name=entry.name.split("/",2)[2]
                    if not name.endswith("training_alignment.npz"):
                        assert name not in files
                        files[name]=tar.extractfile(entry).read()
            if task is not None:
                assert task not in frames
                f=feats[task]
                frames[task]=verify_task(files,jobs[task],f,splits[f["construction_split_id"]],checksum)
        while g.read(1024*1024):
            pass
    assert manifests=={"manifest.json","wave_a_jobs.json","wave_b_jobs.json"} and frames.keys()==jobs.keys() and len(frames)==640
    pd.concat(frames.values(),ignore_index=True).to_csv(OUT/"wave_b_heldout.csv",index=False)
    print("Verified 640 Wave B tasks and 5,120 directional method scores.")


if __name__=="__main__":
    main()
