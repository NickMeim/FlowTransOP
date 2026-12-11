"""Verify all 60 matched fits and collect the external liver comparisons."""
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ORDERS = (0,1701,1702)
DIRECTIONS = ("human_to_mouse","mouse_to_human")
METRICS = ["raw_r","centered_r"]


def source_digest():
    digest = hashlib.sha256()
    for path in sorted([*HERE.glob("*.py"), HERE / "membership.csv",
                        *(HERE.parent / name for name in ("models.py", "runtime_alignment.py", "trainingUtils.py", "transact_utility_gpu.py", "evaluate_translation.py", "utility.py", "archs4_centering.py", "evaluationUtils.py"))]):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def collect(folder):
    membership = pd.read_csv(HERE/"membership.csv")
    tables, checks, permutations, traces = [], [], {}, []
    package_hash = source_digest()
    for task in range(60):
        fold, arm = divmod(task,6)
        order,direction = ORDERS[arm//2],DIRECTIONS[arm%2]
        with ZipFile(folder/f"task_{task}"/"fit.zip") as z:
            frame = pd.read_csv(z.open("scores.csv"))
            diag = json.loads(z.read("diagnostics.json"))
            perm = np.load(io.BytesIO(z.read("mouse_order.npy")))
            history = z.read("epochs.txt").decode().splitlines()
        if (diag["fold"],diag["order"],diag["direction"]) != (fold,order,direction):
            raise ValueError(f"Incorrect task metadata for {task}")
        if diag["bundle_sha256"] != package_hash or len(history)!=diag["epochs_completed"] or len(history)!=diag["epochs"]:
            raise ValueError(f"Package or epoch mismatch for {task}")
        expected = membership.loc[membership.species.eq(direction.split("_")[0]),"gsm"]
        np.testing.assert_array_equal(expected,frame.gsm)
        if frame.gsm.duplicated().any() or not (frame[METRICS].abs() <= 1.000001).all().all():
            raise ValueError(f"Invalid scores for {task}")
        expected_perm = np.random.default_rng(order).permutation(len(perm)) if order else np.arange(len(perm))
        np.testing.assert_array_equal(perm,expected_perm)
        if order in permutations:
            np.testing.assert_array_equal(perm,permutations[order])
        permutations[order] = perm
        if hashlib.sha256(perm.tobytes()).hexdigest()!=diag["mouse_permutation_sha256"]:
            raise ValueError(f"Permutation digest mismatch for {task}")
        delta=diag["guidance_rms_change"]
        if not np.isfinite(delta) or delta<0 or (order and delta<=1e-8):
            raise ValueError(f"Invalid guidance diagnostic for {task}")
        tables.append(frame.assign(fold=fold,order=order,direction=direction))
        checks.append(diag)
        traces.extend((fold,order,direction,i+1,line) for i,line in enumerate(history))
    diagnostics = pd.DataFrame(checks)
    paired_fields = ["initial_weights_sha256","epochs","batch_size","checkpoint",
                     "checkpoint_size","checkpoint_mtime_ns","human_training_rows","mouse_training_rows",
                     "human_training_rows_sha256","mouse_training_rows_sha256"]
    if diagnostics.groupby(["fold","direction"])[paired_fields].nunique().ne(1).any().any():
        raise ValueError("Unmatched fit settings or training splits")
    scores = pd.concat(tables,ignore_index=True)
    groups = ["fold","direction"]
    means = scores.groupby(groups+["order"])[METRICS].mean().reset_index()
    paired = means.merge(means.loc[means.order.eq(0),groups+METRICS],on=groups,validate="many_to_one",
                         suffixes=("","_native"))
    for metric in METRICS:
        paired["delta_"+metric] = paired[metric]-paired[metric+"_native"]
    result = folder/"archs4_feature_order_full_results.zip"
    tmp = result.with_suffix(".tmp")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for name,table in (("specimens",scores),("paired_summary",paired),("diagnostics",diagnostics),
                           ("training_epochs",pd.DataFrame(traces,columns=groups[:1]+["order","direction","epoch","log"]))):
            z.writestr(name+".csv",table.to_csv(index=False))
        buf=io.BytesIO()
        np.savez_compressed(buf,**{f"order_{k}":v for k,v in permutations.items()})
        z.writestr("mouse_orders.npz",buf.getvalue())
        z.writestr("description.txt", "Full-fold guidance-order fits; see docs/reproduction.md.")
        z.writestr("source_sha256.txt", package_hash)
    tmp.replace(result)
    print("COMPLETE. Return",result.resolve())


if __name__=="__main__":
    collect(Path(sys.argv[1]))
