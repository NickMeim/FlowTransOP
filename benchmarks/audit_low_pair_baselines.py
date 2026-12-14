"""Reproduce the matched and full-cohort direct translation scores for Figure 3d."""
from pathlib import Path

import numpy as np
import pandas as pd

from revision_metrics import correlation
from run_cross_cell_reference_banks import DATA, DEST, ROOT, key_hash, largest, memberships


import os
RATIOS = Path(os.environ.get("FLOWTRANSOP_PAIR_RATIOS", ROOT / "preprocessing/preprocessed_data/pairedPercs"))
RATIO_METHODS = {
    "FlowTransOP unpaired":"FlowMatch_lowPairsPercentage",
    "FlowTransOP paired":"FlowMatch_lowPairsPercentage_withPairs",
    "FlowTransOP hybrid":"FlowMatch_fewPairs_A375_HT29_PairAndSimilarity_sumAgg",
}
EXTREME_METHODS = dict(zip(RATIO_METHODS,[
    "FlowMatch_extremely_fewPairs_A375_HT29",
    "FlowMatch_extremely_fewPairs_A375_HT29_withPairs",
    "FlowMatch_extremely_fewPairs_A375_HT29_PairAndSimilarity_sumAgg"]))


def analyze():
    expr=pd.read_csv(DATA/"drug_landmarks.csv",index_col=0)
    direct_rows=[]
    method_rows=[]
    for directory in sorted(p for p in RATIOS.glob("sample_ratio_*") if p.is_dir()):
        name=directory.name
        auto=pd.read_csv(RATIOS/f"{name}_landmarks.csv").rename(columns={"Unnamed: 0":"fold"})
        budgets=[len(pd.read_csv(directory/f"train_paired_{fold}.csv")) for fold in range(1,6)]
        budget=int(np.rint(np.mean(budgets)))
        for f in range(5):
            row=describe(directory,f,budget,expr)
            row["n_revealed_pairs"]=budgets[f]
            np.testing.assert_allclose(row["r"],auto.set_index("fold").at[f,"Direct_pearson"],atol=1e-7)
            direct_rows.append(row)
        auto["r"]=auto[["model_pearsonHT29","model_pearsonA375"]].mean(axis=1)
        method_rows.append(auto[["fold","r"]].assign(method="AutoTransOP",budget=budget))
        for method,folder in RATIO_METHODS.items():
            file,= (ROOT/"results"/folder).glob(f"{name}_*translation*.csv")
            d=pd.read_csv(file).rename(columns={"test":"r"})
            assert set(d.fold)==set(range(5)) and len(d)==5
            method_rows.append(d[["fold","r"]].assign(method=method,budget=budget))
    full=largest(DATA/"A375_HT29")
    for budget in [1,2,3]:
        for f in range(5):
            row=describe(full,f,budget,expr)
            row["n_revealed_pairs"]=budget
            # The extreme-budget runs select a different subset of the paired
            # training profiles on every repeat. The paired validation IDs stay fixed.
            row["source_train_sha256"]=row["target_train_sha256"]=None
            direct_rows.append(row)
    for method,folder in {**EXTREME_METHODS,"AutoTransOP":"AutoTransOP_extremely_fewPairs_A375_HT29"}.items():
        file,=(ROOT/"results"/folder).glob("*translation*.csv")
        d=pd.read_csv(file)
        g=d.groupby(["n_pairs","fold"]).test.agg(["mean","size"]).reset_index()
        assert len(g)==15 and g["size"].eq(30).all()
        method_rows.append(g.rename(columns={"n_pairs":"budget","mean":"r"})[["budget","fold","r"]].assign(method=method))
    direct=pd.DataFrame(direct_rows)
    assert len(direct)==45 and not direct.duplicated(["budget","fold"]).any()
    methods=pd.concat([*method_rows,direct[["budget","fold","r"]].assign(method="Direct translation")])
    DEST.mkdir(parents=True,exist_ok=True)
    direct.to_csv(DEST/"figure3d_fold_provenance.csv",index=False)
    methods.to_csv(DEST/"figure3d_direct_and_archived.csv",index=False)
    pd.DataFrame([full_pair_reference(full,expr)]).to_csv(DEST/"figure3d_direct_reference.csv",index=False)
    print(direct.groupby("budget").agg(raw_r=("r","mean"),min_test_pairs=("n_validation_pairs","min"),
                                     max_test_pairs=("n_validation_pairs","max")).round(3))


def describe(folder, fold, budget, expr):
    original,_,held=memberships(folder,["A375","HT29"],fold+1)
    y=[expr.loc[h].to_numpy(float) for h in held]
    return dict(budget=budget,fold=fold,r=correlation(*y),n_validation_pairs=len(held[0]),
                dataset=folder.name,validation_sha256=key_hash(held),
                source_train_sha256=key_hash(original[0]),target_train_sha256=key_hash(original[1]))


def full_pair_reference(folder, expr):
    cols=["sig_id.x","sig_id.y"]
    pairs=pd.concat(
        [pd.read_csv(folder/f"{split}_paired_{fold}.csv",usecols=cols)
         for split in ("train","val") for fold in range(1,6)],
        ignore_index=True).drop_duplicates(subset=cols)
    r=correlation(*(expr.loc[pairs[col]].to_numpy(float) for col in cols))
    return dict(cohort=folder.name,n_unique_pairs=len(pairs),pooled_r=r)


if __name__=="__main__":
    analyze()
