"""Fit the historical pair-anchored consensus decoder on Figure 3d ratio folds."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from audit_low_pair_baselines import RATIOS
from revision_metrics import correlation
from run_cross_cell_reference_banks import DATA, DEST, ROOT, key_hash, memberships

sys.path.insert(0,str(ROOT/"learning"))
from models import Decoder
from trainingUtils import train_decoder_fold
from utility import transact_align, transact_transform


def one_fold(expr, folder, record, epochs):
    fold=int(record.fold)+1
    original,bank,held=memberships(folder,["A375","HT29"],fold)
    assert key_hash(held)==record.validation_sha256
    assert [key_hash(ids) for ids in original]==[record.source_train_sha256,record.target_train_sha256]
    pair=pd.read_csv(folder/f"train_paired_{fold}.csv")
    pair=pair[~pair["sig_id.x"].isin(held[0]) & ~pair["sig_id.y"].isin(held[1])]
    n=len(pair)
    if n<2:
        return dict(r=np.nan,centered_r=np.nan,n_anchor_pairs=n,consensus_dim=0,
                    status="insufficient anchor pairs")
    a375=expr.loc[pair["sig_id.x"]].to_numpy(float)
    ht29=expr.loc[pair["sig_id.y"]].to_numpy(float)
    pcs=min(75,n-1)
    dim=min(30,pcs)
    _,_,_,fit=transact_align(ht29,a375,n_src_pcs=pcs,n_tgt_pcs=pcs,n_pv=dim,kernel="rbf",gamma=5e-4)
    x=[expr.loc[ids].to_numpy(float) for ids in bank]
    y=[expr.loc[ids].to_numpy(float) for ids in held]
    np.testing.assert_allclose(correlation(*y),record.r,atol=1e-7)
    spaces=["target","source"]
    torch.manual_seed(42+fold)
    np.random.seed(42+fold)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params=dict(lr=.001,schedule_step_enc=200,gamma_enc=.8,dec_l2_reg=.01)
    raw=[]
    centered=[]
    for target in [0,1]:
        aligned=transact_transform(x[target],fit,space=spaces[target])
        query=transact_transform(y[1-target],fit,space=spaces[1-target])
        assert np.isfinite(aligned).all() and np.isfinite(query).all()
        decoder=Decoder(dim,[384,640],x[target].shape[1],dropRate=.2,bn=.6,
                        activation=torch.nn.ELU()).to(device)
        _,decoder=train_decoder_fold(params,device,torch.from_numpy(x[target]),
                                     torch.from_numpy(aligned),decoder,120,epochs)
        with torch.no_grad():
            p=decoder(torch.as_tensor(query,dtype=torch.double,device=device)).cpu().numpy()
        mu=x[target].mean(0)
        raw.append(correlation(p,y[target]))
        centered.append(correlation(p-mu,y[target]-mu))
    assert np.isfinite(raw+centered).all()
    return dict(r=np.mean(raw),centered_r=np.mean(centered),n_anchor_pairs=n,
                consensus_dim=dim,status="completed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget",type=int)
    parser.add_argument("--fold",type=int,choices=range(5))
    parser.add_argument("--index",type=int,choices=range(30))
    parser.add_argument("--epochs",type=int,default=1000)
    parser.add_argument("--ratios-root",type=Path,default=RATIOS)
    parser.add_argument("--expression",type=Path,default=DATA/"drug_landmarks.csv")
    options=parser.parse_args()
    table=pd.read_csv(DEST/"figure3d_fold_provenance.csv")
    table=table[table.dataset.str.startswith("sample_ratio_")].sort_values(["budget","fold"])
    assert len(table)==30 and not table.duplicated(["budget","fold"]).any()
    if options.index is not None:
        table=table.iloc[[options.index]]
    if options.budget is not None:
        table=table[table.budget==options.budget]
    if options.fold is not None:
        table=table[table.fold==options.fold]
    if table.empty:
        parser.error("No archived ratio fold matches these options")
    expr=pd.read_csv(options.expression,index_col=0)
    assert expr.index.is_unique and expr.shape[1]==978
    out=DEST/f"consensus_{options.epochs}_epochs"
    out.mkdir(parents=True,exist_ok=True)
    for row in table.itertuples():
        file=out/f"{row.budget}_{row.fold}.csv"
        if not file.exists():
            metrics=one_fold(expr,options.ratios_root/row.dataset,row,options.epochs)
            result=dict(budget=row.budget,fold=row.fold,method="Consensus decoder",
                        n_validation_pairs=row.n_validation_pairs,**metrics)
            pd.DataFrame([result]).to_csv(file.with_suffix(".tmp"),index=False)
            file.with_suffix(".tmp").replace(file)
            print(result,flush=True)
    complete=pd.concat([pd.read_csv(f) for f in out.glob("*.csv")],ignore_index=True)
    if options.epochs==1000 and len(complete)==30:
        complete.sort_values(["budget","fold"]).to_csv(DEST/"figure3d_consensus_scores.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
