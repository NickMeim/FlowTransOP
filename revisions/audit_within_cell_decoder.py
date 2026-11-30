"""Audit archived decoder scores against the frozen Figure 4 inputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from retain_wave_a import ROOT, OUT as WAVE_A
from revision_data import load_manifest, manifest_tasks, verify_expression

BASE=ROOT/"preprocessing/preprocessed_data/revision_inputs_v1"
ARCHIVE=ROOT/"preprocessing/preprocessed_data/SameCellimputationModel"
DEST=WAVE_A.parent/"within_cell_final"
RANKS=["best","second_best","third_best","fourth_best"]


def scores(folder):
    files=(ROOT/"results"/folder).glob("*_translation_*.csv")
    return pd.concat([pd.read_csv(p) for p in sorted(files)],ignore_index=True).set_index(
        ["cell","fold","iteration"],verify_integrity=True)


def historic_genes(task, landmark):
    label=task["subset_label"]
    if label.startswith("existing_random_iter"):
        repeat=int(label[-1])
        first=np.load(ARCHIVE/f"genes_1{task['cell']}_iter{repeat}.npy",allow_pickle=True)
        return first,np.setdiff1d(landmark,first),repeat,True
    folder=ARCHIVE/"bracketed_difficulty"
    if label.startswith("overlap_repeat"):
        repeat=int(label[-1])
        prefix=folder/"best_plus_same_features"
        paths=[prefix/f"high_correlation_set_{domain}_iter{repeat}.npy" for domain in (1,2)]
        iteration=repeat
    else:
        rank=int(label[-1])-1
        paths=[folder/f"{RANKS[rank]}_genes_{domain}.npy" for domain in (1,2)]
        iteration=rank+5
    return (*[np.load(p,allow_pickle=True) for p in paths],iteration,False)


def audit(expression):
    m=load_manifest(BASE/"manifest.json")
    verify_expression(m,expression)
    landmark=pd.read_csv(ROOT/"preprocessing/preprocessed_data/CellPairs/drug_landmarks.csv",index_col=0)
    first=pd.read_csv(expression,nrows=0).columns[0]
    frozen=pd.read_csv(expression,usecols=[first,*landmark.columns],index_col=0)
    assert landmark.index.is_unique and frozen.index.is_unique
    old_values=landmark.to_numpy("float32")
    new_values=frozen.loc[landmark.index,landmark.columns].to_numpy("float32")
    np.testing.assert_allclose(new_values,old_values,atol=2e-6,rtol=5e-7)
    expression_difference=float(np.max(np.abs(old_values-new_values)))
    random_scores=scores("DecodersOnly_differentInputs")
    bracket_scores=scores("Decoders_only_diffenetInputs_bracketed")
    rows=[]
    for task in manifest_tasks(m,m["expression"]["ordered_genes"]):
        cell,fold=task["cell"],task["fold"]
        train=pd.read_csv(ARCHIVE/cell/f"train_{fold}.csv").sig_id.tolist()
        test=pd.read_csv(ARCHIVE/cell/f"val_{fold}.csv").sig_id.tolist()
        train_match=train==task["train_ids"]
        test_match=test==task["test_ids"]
        a,b,it,random=historic_genes(task,landmark.columns)
        genes_match=list(a)==task["genes_1"] and list(b)==task["genes_2"]
        source="DecodersOnly_differentInputs" if random else "Decoders_only_diffenetInputs_bracketed"
        historic=(random_scores if random else bracket_scores).loc[(cell,fold,it)]
        assert np.isfinite(historic[["train","test"]]).all()
        rows.append(dict(task_id=task["id"],cell=cell,fold=fold,partition=task["subset_label"],
                         historical_folder=source,historical_iteration=it,training_ids_match=train_match,
                         validation_ids_match=test_match,ordered_genes_match=genes_match,
                         close_expression_values=expression_difference if random else 0,
                         historical_raw_comparable=train_match and test_match and genes_match,
                         archived_bidirectional_raw_r=historic["test"],archived_centered_available=False))
    result=pd.DataFrame(rows)
    assert len(result)==1120
    result.to_csv(DEST/"decoder_archive_audit.csv",index=False)
    print(result.groupby("historical_folder")[["training_ids_match","validation_ids_match","ordered_genes_match","historical_raw_comparable","archived_centered_available"]].agg(["sum","size"]).to_string())
    print(f"Maximum absolute landmark expression difference: {expression_difference:.6g}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expression",type=Path)
    audit(parser.parse_args().expression)
