"""Fixed-alignment target-bank subsampling on the held-out Wave A grid."""
import argparse
import hashlib
import io
import json
import tarfile
import itertools
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from retain_wave_a import ROOT, OUT
from revision_data import verify_expression

DEST = OUT / "bank_size"
DEFAULT_EXPRESSION = ROOT.parent / "TranslationalModels/OmicTranslationBenchmark/preprocessing/preprocessed_data/cmap_all_genes_q1_tas03.csv"
PROBS = np.array([.1, .5, .9])
SIZES = [1, 4, 16, 64, 256]
CAP = 2000


def seed_for(*fields):
    key = "|".join(map(str, ("wave-a-bank-v1", *fields)))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def bootstrap_se(values, seed):
    """Exact empirical bootstrap via ordered uniforms at the six needed ranks."""
    n = len(values)
    pos = (n - 1) * PROBS
    lo, hi = np.floor(pos).astype(int), np.ceil(pos).astype(int)
    ranks, back = np.unique(np.r_[lo, hi], return_inverse=True)
    gaps = np.diff(np.r_[0, ranks + 1, n + 1])
    rng = np.random.default_rng(seed)
    u = rng.dirichlet(gaps, size=1500).cumsum(axis=1)[:, :-1]
    samples = np.sort(values, axis=0)[np.minimum((u*n).astype(int), n-1)]
    low, high = samples[:, back[:3]], samples[:, back[3:]]
    return (low + (high-low)*(pos-lo)[None, :, None]).std(axis=0, ddof=1)


def exact(w, x, y, mu, ids):
    w = w[:, ids].copy()
    sums = w.sum(axis=1)
    w[sums == 0] = 1 / len(ids)
    w[sums > 0] /= sums[sums > 0, None]
    pred = w @ x[ids]
    def corr(a, b):
        a, b = a - a.mean(), b - b.mean()
        return (a*b).sum() / np.sqrt((a*a).sum()*(b*b).sum())
    return pred, np.array([corr(pred, y), corr(pred-mu, y-mu), np.mean(sums == 0),
                           np.median(1/(w*w).sum(1))])


class BankScorer:
    def __init__(self, weights, target, truth, mean, device):
        def tensor(x):
            return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=device)
        self.w, self.x, self.mu = tensor(weights.T), tensor(target), tensor(mean)
        self.y = []
        for a in (truth, truth - mean):
            a = a - a.mean()
            self.y.append(tensor(a / np.linalg.norm(a)))

    def draws(self, orders, size):
        parts = []
        for start in range(0, len(orders), 32):
            ids = torch.as_tensor(orders[start:start+32, :size], device=self.x.device)
            w = self.w[ids].transpose(1, 2).contiguous()
            total = w.sum(2, keepdim=True)
            w = torch.where(total > 0, w / total, 1 / size)
            p = torch.bmm(w, self.x[ids])
            scores = []
            for obs, prediction in zip(self.y, (p, p-self.mu)):
                pred = prediction - prediction.mean((1, 2), keepdim=True)
                scores.append((pred*obs).sum((1, 2)) /
                              torch.linalg.vector_norm(pred.flatten(1), dim=1))
            effective = w.square().sum(2).reciprocal().sort(1).values
            nq = effective.size(1)
            scores.extend([(total == 0).float().mean((1,2)),
                           (effective[:, (nq-1)//2] + effective[:, nq//2])/2])
            parts.append(torch.stack(scores, 1).cpu().numpy())
        return np.concatenate(parts)


def score_bank(scorer, orders, n, k, full_scores, key):
    exhaustive = k == n or (k == 1 and n <= 500)
    if k == n:
        draws = full_scores[None, :]
    else:
        bank = np.arange(n).reshape(-1,1) if exhaustive else orders
        count = n if exhaustive else (500 if k <= 16 else 200)
        draws = scorer.draws(bank[:count],k)
    while True:
        se = np.zeros((3,2)) if exhaustive else bootstrap_se(
            draws[:,:2],seed_for(*key,k,len(draws),"bootstrap"))
        if exhaustive or se.max() <= .005 or len(draws) == CAP:
            break
        draws = np.vstack([draws,scorer.draws(orders[len(draws):len(draws)+100],k)])
    assert np.isfinite(draws).all() and np.isfinite(se).all()
    return draws, se, exhaustive


def evaluate(z, weight_path, expr, split, ft, direction, orders, seeds, flow, device, dest=DEST):
    def arrays(path):
        return np.load(io.BytesIO(z[path] if isinstance(z,dict) else z.read(path)), allow_pickle=False)
    with arrays(weight_path) as f:
        w = f["normalized_weights"]
        np.testing.assert_array_equal(f["reference_ids"], split["train_ids"])
        np.testing.assert_array_equal(f["query_ids"], split["validation_ids"])
        w[f["fallback"]] = 0
    genes = ft["genes_2" if direction == "1to2" else "genes_1"]
    x = expr.loc[split["train_ids"], genes].to_numpy(dtype=float)
    with arrays(weight_path.replace("_weights.npz","_training_reference_weighted_predictions.npz")) as f:
        np.testing.assert_array_equal(f["genes"], genes)
        np.testing.assert_array_equal(f["sample_ids"], split["validation_ids"])
        y, mu, orig = f["observed"], f["training_target_mean"], f["predicted"]
    np.testing.assert_allclose(expr.loc[split["validation_ids"],genes], y, atol=1e-10)
    np.testing.assert_allclose(x.mean(0), mu, atol=1e-10)
    n = len(x)
    full, full_scores = exact(w, x, y, mu, np.arange(n))
    err = float(abs(full - orig).max())
    np.testing.assert_allclose(full, orig, rtol=1e-10, atol=1e-10)
    scorer = BankScorer(w, x, y, mu, device)
    contents, rows = {}, []
    for k in sorted(set(min(size,n) for size in [*SIZES,n])):
        draws,se,exhaustive=score_bank(scorer,orders,n,k,full_scores,(ft["id"],direction))
        if k != n:
            bank = np.arange(n).reshape(-1,1) if exhaustive else orders
            _, check = exact(w,x,y,mu,bank[0,:k])
            np.testing.assert_allclose(draws[0],check,atol=3e-5,rtol=3e-5)
        row = dict(task_id=ft["id"],cell=ft["cell"],fold=split["fold"],partition=ft['label'],
                   direction=direction,bank=k,n_train=n,full=k==n,exhaustive=exhaustive,
                   draws=len(draws),max_se=float(se.max()),precision_met=bool(se.max()<=.005),
                   fallback_fraction=float(draws[:,2].mean()),median_effective=float(np.median(draws[:,3])),
                   parity_max_error=err,flow_raw=float(flow.pearson_flat),
                   flow_centered=float(flow.pearson_training_mean_removed))
        for q, level in enumerate(["p10","median","p90"]):
            for m, metric in enumerate(["raw","centered"]):
                row[f"{metric}_{level}"] = float(np.quantile(draws[:,m],PROBS[q]))
                row[f"{metric}_{level}_se"] = float(se[q,m])
        rows.append(row)
        contents[f"bank_{k}"] = draws
    contents["seeds"] = seeds
    contents["rows"] = np.asarray(json.dumps(rows))
    out = dest / "tasks" / f"{ft['id']}_{direction}.npz"
    with out.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f, **contents)
    out.with_suffix(".tmp").replace(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expression",type=Path,default=DEFAULT_EXPRESSION)
    parser.add_argument("--wave",choices=["a","b"],default="a")
    opts=parser.parse_args()
    dest=DEST if opts.wave=="a" else OUT.parent/"within_cell_final"/"bank_size"
    (dest/"tasks").mkdir(parents=True,exist_ok=True)
    base=ROOT/"preprocessing/preprocessed_data/revision_inputs_v1"
    jobs=json.loads((base/f"wave_{opts.wave}_jobs.json").read_text())
    manifest=json.loads((base/"manifest.json").read_text())
    verify_expression(manifest,opts.expression)
    splits={s["id"]:s for s in manifest["splits"]}
    features={f["id"]:f for f in manifest["feature_sets"]}
    genes=set(g for j in jobs for key in ("genes_1","genes_2") for g in features[j["task_id"]][key])
    first=pd.read_csv(opts.expression,nrows=0).columns[0]
    expr=pd.read_csv(opts.expression,usecols=[first,*genes],index_col=0)
    assert expr.index.is_unique
    held_path=OUT/"heldout.csv" if opts.wave=="a" else dest.parent/"wave_b_heldout.csv"
    held=pd.read_csv(held_path,low_memory=False)
    ref=held[held.baseline=="reference"].set_index(["task_id","direction"])
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32=False
    if opts.wave=="b":
        paths={j["task_id"]:j for j in jobs}
        with tarfile.open(OUT.parent/"wave_b_heldout_results.tar.gz","r|gz",bufsize=1024*1024) as archive:
            for task, group in itertools.groupby(archive,key=lambda m:m.name.split("/")[1] if m.name.startswith("training/") else None):
                if task is None:
                    continue
                todo=[d for d in ("1to2","2to1") if not (dest/"tasks"/f"{task}_{d}.npz").exists()]
                if not todo:
                    continue
                files={}
                for m in group:
                    if m.name.endswith(("_weights.npz","_training_reference_weighted_predictions.npz")):
                        files[Path(m.name).name]=archive.extractfile(m).read()
                job=paths[task]
                split=splits[f"{job['cell']}_fold{job['fold']}"]
                n=len(split["train_ids"])
                seeds=np.array([seed_for(split["id"],i) for i in range(CAP)],dtype=np.uint64)
                orders=np.stack([np.random.default_rng(seed).permutation(n)[:256] for seed in seeds])
                for d in todo:
                    evaluate(files,f"{d}_weights.npz",expr,split,features[task],d,orders,seeds,ref.loc[(task,d)],device,dest)
        assert len(list((dest/"tasks").glob("*.npz")))==2*len(jobs)
        return
    with zipfile.ZipFile(OUT/"retained.zip") as z:
        weights={}; marks={Path(p).parent.name:p for p in z.namelist()
                           if p.endswith("/completed.json") and Path(p).parent.parent.name=="training"}
        for j in jobs:
            tid=j['task_id']; mark=marks[tid]; attempt=Path(json.loads(z.read(mark))['baseline_outputs']).name
            for d in ('1to2','2to1'):
                weights[tid,d]=f"{mark.rsplit('/',1)[0]}/baselines/{attempt}/{tid}/{d}_weights.npz"
        for i,j in enumerate(jobs):
            tid=j["task_id"]; s=splits[f"{j['cell']}_fold{j['fold']}"]; ft=features[tid]
            assert s['fold']==j['fold'] and ft['label']==j['partition']
            assert not set(s['train_ids']).intersection(s['validation_ids'])
            todo=[d for d in ('1to2','2to1') if not (DEST/"tasks"/f"{tid}_{d}.npz").exists()]
            if not todo: continue
            n=len(s['train_ids'])
            seeds=np.array([seed_for(s['id'],i) for i in range(CAP)],dtype=np.uint64)
            orders=np.stack([np.random.default_rng(seed).permutation(n)[:256] for seed in seeds])
            for direction in todo:
                evaluate(z,weights[tid,direction],expr,s,ft,direction,orders,seeds,
                         ref.loc[(tid,direction)],device)
            if i%50==0: print(f"{i+1}/{len(jobs)}",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
