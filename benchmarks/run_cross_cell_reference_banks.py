"""Score fixed-alignment weighted baselines on the archived cross-cell folds."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from revision_baselines import FrozenReferenceAlignment, predict_weighted
from revision_metrics import correlation
from run_wave_a_bank import BankScorer, CAP, PROBS, SIZES, exact, score_bank, seed_for
from retain_wave_a import ROOT, OUT

DATA = ROOT / "preprocessing/preprocessed_data/CellPairs"
DEST = OUT.parent / "cross_cell_revision"


def largest(root):
    return max((p for p in root.glob("sample_len*") if p.is_dir()),key=lambda p:int(p.name[10:]))


def memberships(folder, cells, fold):
    train=pd.read_csv(folder/f"train_paired_{fold}.csv")
    val=pd.read_csv(folder/f"val_paired_{fold}.csv")
    original=[]
    for cell,col in zip(cells,["sig_id.x","sig_id.y"]):
        extra=pd.read_csv(folder/f"train_{cell}_{fold}.csv").sig_id
        original.append(pd.concat([train[col],extra],ignore_index=True).tolist())
    held=[val["sig_id.x"].tolist(),val["sig_id.y"].tolist()]
    eligible=[list(dict.fromkeys(id_ for id_ in bank if id_ not in set(query)))
              for bank,query in zip(original,held)]
    return original,eligible,held


def key_hash(values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    task_dir=DEST/"bank_folds"
    task_dir.mkdir(parents=True,exist_ok=True)
    expr=pd.read_csv(DATA/"drug_landmarks.csv",index_col=0)
    assert expr.index.is_unique and expr.shape[1]==978
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32=False
    for pair in sorted(p for p in DATA.iterdir() if p.is_dir()):
        cells=pair.name.split("_")
        folder=largest(pair)
        histories=[pd.read_csv(next((ROOT/"results/AutoTransOP_CellPairs").glob(f"{pair.name}_flow{d}*translation*.csv"))).set_index("fold") for d in ["12","21"]]
        for fold in range(1,6):
            path=task_dir/f"{pair.name}_{fold}.csv"
            if path.exists():
                continue
            org,ids,held=memberships(folder,cells,fold)
            x=[expr.loc[k].to_numpy(float) for k in ids]
            y=[expr.loc[k].to_numpy(float) for k in held]
            direct=correlation(*y)
            np.testing.assert_allclose(direct,[h.at[fold,"Direct_pearson"] for h in histories],atol=1e-7)
            fit=FrozenReferenceAlignment().fit(*x)
            rows=[]
            for source,target,name,mode in [(0,1,"12","source_to_target"),(1,0,"21","target_to_source")]:
                target_x=x[target]
                mean=target_x.mean(0)
                pred,fallback,w=predict_weighted(fit,y[source],target_x,mode)
                w[fallback]=0
                n=len(target_x)
                full,full_scores=exact(w,target_x,y[target],mean,np.arange(n))
                np.testing.assert_allclose(pred,full,atol=1e-10)
                seeds=[seed_for("cross-cell",pair.name,fold,name,i) for i in range(CAP)]
                orders=np.stack([np.random.default_rng(seed).permutation(n)[:256] for seed in seeds])
                scorer=BankScorer(w,target_x,y[target],mean,device)
                for size in sorted(set(min(k,n) for k in [*SIZES,n])):
                    draws,se,exhaustive=score_bank(scorer,orders,n,size,full_scores,(pair.name,fold,name))
                    r=dict(pair=pair.name,translation=f"{cells[source]} to {cells[target]}",fold=fold,
                           bank=size,full=size==n,source_train_n=len(x[source]),target_train_n=n,
                           validation_pairs=len(y[0]),source_excluded=len(set(org[source])&set(held[source])),
                           target_excluded=len(set(org[target])&set(held[target])),
                           source_train_sha256=key_hash(ids[source]),target_train_sha256=key_hash(ids[target]),
                           validation_sha256=key_hash(held),archive_direct_r=direct,
                           source_train_folder=str(folder.relative_to(ROOT)),
                           draws=len(draws),exhaustive=exhaustive,precision_met=bool(se.max()<=.005),
                           max_se=se.max(),fallback_fraction=draws[:,2].mean(),
                           median_effective=np.median(draws[:,3]))
                    for label,quantile in zip(["p10","median","p90"],np.quantile(draws[:,:2],PROBS,axis=0)):
                        r[f"raw_{label}"],r[f"centered_{label}"]=quantile
                    rows.append(r)
            partial=path.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(partial,index=False)
            partial.replace(path)
        print(pair.name,flush=True)
    frames=[pd.read_csv(p) for p in task_dir.glob("*.csv")]
    assert len(frames)==40
    pd.concat(frames,ignore_index=True).to_csv(DEST/"cross_cell_bank_scores.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
