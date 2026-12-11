"""Measure how much held-out pooled r comes from matching the correct sample."""
import gzip
import io
import itertools
import json
from pathlib import PurePosixPath
import tarfile
import zipfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_wave_b import A, BASE, OUT, ROOT

DEST=OUT/"sample_specificity"
METHODS=("reference","shuffled_x","training_reference_weighted","target_training_mean")
SPLITS=ROOT/"preprocessing/preprocessed_data/SameCellimputationModel"


def correlation_parts(predicted, observed, groups):
    """Return r, expected shuffled r and two matching gains on the same scale."""
    pred=predicted-predicted.mean()
    obs=observed-observed.mean()
    scale=np.linalg.norm(pred)*np.linalg.norm(obs)
    if scale==0:
        return (np.nan,np.nan,0.,0.)
    paired=float(np.sum(pred*obs)/scale)
    shuffled=float(len(pred)*np.dot(pred.mean(0),obs.mean(0))/scale)
    stratified=sum(len(idx)*np.dot(pred[idx].mean(0),obs[idx].mean(0)) for idx in groups)/scale
    return paired,shuffled,paired-shuffled,paired-stratified


def ranking(pred, obs, groups):
    """Probability that the matched profile outscores a mismatched profile."""
    pnorm=np.linalg.norm(pred,axis=1,keepdims=True)
    onorm=np.linalg.norm(obs,axis=1,keepdims=True)
    p=np.divide(pred,pnorm,out=np.zeros_like(pred),where=pnorm>0)
    y=np.divide(obs,onorm,out=np.zeros_like(obs),where=onorm>0)
    s=p @ y.T
    relative=s.diagonal()[:,None]-s
    wins=(relative>1e-12)+.5*(np.abs(relative)<=1e-12)
    overall=(wins.sum()-len(wins)/2)/(len(wins)*(len(wins)-1))
    within=[(wins[np.ix_(ix,ix)].sum(1)-.5)/(len(ix)-1) for ix in groups if len(ix)>1]
    comparable=sum(map(len,within))
    return overall,float(np.concatenate(within).mean()) if comparable else np.nan,comparable/len(wins)


def strata(cell,fold,ids):
    meta=pd.read_csv(SPLITS/cell/f"val_{fold}.csv",usecols=["sig_id","pert_idose","pert_itime"]).set_index("sig_id")
    values=meta.loc[ids].fillna("missing")
    return list(values.groupby(["pert_idose","pert_itime"],sort=False).indices.values())


def records(read, root, task, feat, split, stored):
    marker=json.loads(read(root+"/completed.json"))
    attempt=PurePosixPath(marker["baseline_outputs"]).name
    ids=split["validation_ids"]
    groups=strata(task["cell"],task["fold"],ids)
    for d,gene_key in [("1to2","genes_2"),("2to1","genes_1")]:
        target=mean=None
        for method in METHODS:
            if method=="target_training_mean":
                y,mu=target,mean
                p=np.broadcast_to(mean,target.shape)
            else:
                prefix=f"{root}/flow/tasks/{task['task_id']}/{method}/repeat_00"
                suffix=f"{d}_test_original_inputs_and_targets_expression.npz"
                if method=="training_reference_weighted":
                    prefix=f"{root}/baselines/{attempt}/{task['task_id']}"
                    suffix=f"{d}_training_reference_weighted_predictions.npz"
                with np.load(io.BytesIO(read(f"{prefix}/{suffix}")),allow_pickle=False) as item:
                    np.testing.assert_array_equal(item["sample_ids"],ids)
                    np.testing.assert_array_equal(item["genes"],feat[gene_key])
                    p,y,mu=[item[k].astype(float) for k in ("predicted","observed","training_target_mean")]
                if target is None:
                    target,mean=y,mu
                else:
                    np.testing.assert_allclose(y,target,atol=1e-6,rtol=1e-6)
                    np.testing.assert_allclose(mu,mean,atol=1e-6,rtol=1e-6)
            raw,shuffled,gain,group_gain=correlation_parts(p,y,groups)
            center,center_null,center_gain,center_group_gain=correlation_parts(p-mu,y-mu,groups)
            original=stored.loc[(task["task_id"],d,method)]
            np.testing.assert_allclose([raw,center],original[["pearson_flat","pearson_training_mean_removed"]].to_numpy(float),atol=1e-7)
            auc,within,eligible=ranking(p-mu,y-mu,groups)
            yield dict(task_id=task["task_id"],cell=task["cell"],fold=task["fold"],
                       partition=task["partition"],direction=d,baseline=method,n_validation=len(ids),
                       raw_r=raw,raw_expected_shuffle=shuffled,raw_pairing_gain=gain,
                       raw_pairing_gain_within_dose_time=group_gain,centered_r=center,
                       centered_expected_shuffle=center_null,centered_pairing_gain=center_gain,
                       centered_pairing_gain_within_dose_time=center_group_gain,
                       correct_target_rank=auc,correct_target_rank_within_dose_time=within,
                       eligible_rank_fraction=eligible,mse_skill_vs_mean=original.mse_improvement_over_mean)


def wave_a(jobs,features,splits,stored):
    rows=[]
    with zipfile.ZipFile(A/"retained.zip") as archive:
        names={PurePosixPath(n).parent.name:n.rsplit("/",1)[0] for n in archive.namelist()
               if n.endswith("/completed.json") and PurePosixPath(n).parent.parent.name=="training"}
        for task,job in jobs.items():
            feat=features[task]
            rows.extend(records(archive.read,names[task],job,feat,splits[feat["construction_split_id"]],stored))
    return rows


def wave_b(jobs,features,splits,stored):
    rows=[]
    seen=set()
    with gzip.open(A.parent/"wave_b_heldout_results.tar.gz","rb") as handle:
        with tarfile.open(fileobj=handle,mode="r|",bufsize=1024*1024) as archive:
            for task,group in itertools.groupby(archive,key=lambda x:x.name.split("/")[1] if x.name.startswith("training/") else None):
                if task is None:
                    continue
                root=f"training/{task}"
                chosen=("_training_reference_weighted_predictions.npz","_test_original_inputs_and_targets_expression.npz")
                files={x.name:archive.extractfile(x).read() for x in group
                       if x.name==root+"/completed.json" or x.name.endswith(chosen)}
                feat=features[task]
                rows.extend(records(files.__getitem__,root,jobs[task],feat,splits[feat["construction_split_id"]],stored))
                seen.add(task)
        while handle.read(1024*1024):
            pass
    assert seen==set(jobs)
    return rows


def summarize(data):
    data["bracket"]=data.partition.str.replace(r"existing_random_iter\d+","random",regex=True).str.replace(r"overlap_repeat\d+","overlap",regex=True)
    data.to_csv(DEST/"directional_sample_specificity.csv",index=False)
    keys=["cell","fold","direction","baseline","bracket"]
    group=data.groupby(keys)
    counts=group.size().reset_index(name="count")
    assert np.array_equal(counts["count"],np.where(counts.bracket.isin(["random","overlap"]),5,1))
    measures=data.columns[data.columns.get_loc("raw_r"):-1].tolist()
    folds=group[measures].mean().reset_index()
    cells=folds.groupby(["cell","bracket","baseline"])[measures].mean().reset_index()
    assert len(cells)==16*6*4
    cells.to_csv(DEST/"cell_sample_specificity.csv",index=False)
    medians=cells.groupby(["bracket","baseline"])[measures].median()
    medians.to_csv(DEST/"sample_specificity_medians.csv")
    cells.groupby(["bracket","baseline"])[measures].mean().to_csv(DEST/"sample_specificity_means.csv")
    print(medians.loc[["random","disjoint_rank1","overlap"],["raw_r","raw_expected_shuffle","raw_pairing_gain",
          "centered_pairing_gain","raw_pairing_gain_within_dose_time","correct_target_rank",
          "correct_target_rank_within_dose_time","mse_skill_vs_mean"]].round(4).to_string(),flush=True)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((BASE/"manifest.json").read_text())
    features={x["id"]:x for x in manifest["feature_sets"]}
    splits={x["id"]:x for x in manifest["splits"]}
    scores=pd.read_csv(OUT/"combined_directional_scores.csv",low_memory=False)
    stored=scores[scores.baseline.isin(METHODS)].set_index(["task_id","direction","baseline"],verify_integrity=True)
    frames=[]
    for wave,run in [("a",wave_a),("b",wave_b)]:
        jobs={j["task_id"]:j for j in json.loads((BASE/f"wave_{wave}_jobs.json").read_text())}
        output=DEST/f"wave_{wave}_sample_specificity.csv"
        if not output.exists():
            frame=pd.DataFrame(run(jobs,features,splits,stored))
            frame.to_csv(output,index=False)
        frame=pd.read_csv(output)
        assert len(frame)==len(jobs)*8
        assert set(frame.task_id)==set(jobs)
        frames.append(frame)
        print(f"Verified Wave {wave.upper()} sample specificity for {len(jobs)} tasks",flush=True)
    summarize(pd.concat(frames,ignore_index=True))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
