"""Verify uploaded revision inputs from the learning directory; no training."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"revisions"))
from revision_data import load_manifest, manifest_tasks, verify_expression


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expression", type=Path,
                        default=Path("../preprocessing/preprocessed_data/CellPairs/cmap_all_genes_q1_tas03.csv"))
    parser.add_argument("--inputs", type=Path, default=Path("../preprocessing/preprocessed_data/revision_inputs_v1"))
    args = parser.parse_args()
    manifest = load_manifest(args.inputs/"manifest.json")
    verify_expression(manifest,args.expression)
    tasks = manifest_tasks(manifest,manifest["expression"]["ordered_genes"])
    lookup = {t["id"]:t for t in tasks}
    a = json.loads((args.inputs/"wave_a_jobs.json").read_text())
    b = json.loads((args.inputs/"wave_b_jobs.json").read_text())
    if len(tasks)!=1120 or len(a)!=480 or len(b)!=640:
        raise ValueError("Wrong task counts")
    aid,bid = [set(t["task_id"] for t in rows) for rows in (a,b)]
    if len(aid)!=480 or len(bid)!=640 or aid & bid or aid | bid != set(lookup):
        raise ValueError("Task IDs overlap, missing or duplicated")
    cells = sorted({t["cell"] for t in tasks})
    expected_b = {(cell, fold, partition): 1
                  for cell in cells for fold in range(5)
                  for repeat in range(1, 5)
                  for partition in (f"existing_random_iter{repeat}", f"overlap_repeat{repeat}")}
    if Counter((row["cell"], row["fold"], row["partition"]) for row in b) != expected_b:
        raise ValueError("Wave B needs each random and overlap repeat 1–4 for every cell and fold")
    for row in a+b:
        t = lookup[row["task_id"]]
        if (row["cell"], row["fold"], row["partition"], row["n_train"], row["n_validation"]) != (t["cell"], t["fold"], t["subset_label"], len(t["train_ids"]), len(t["test_ids"])):
            raise ValueError("Task-list metadata differs from the input manifest")
        selected = row in a and t["fold"] == cells.index(t["cell"])%5
        nperm = (10 if t["cell"] in ("A375","HT29") and
                 t["subset_label"] in ("existing_random_iter0","disjoint_rank1") else 1) if selected else 0
        if nperm != row["permutations"]:
            raise ValueError("Unexpected guidance-order schedule")
        if len(t["genes_1"]) != 489 or len(t["genes_2"]) != 489:
            raise ValueError("Unexpected feature dimensions")
    if sum(t["permutations"] for t in a)!=132:
        raise ValueError("Incorrect permutation work count")
    # The bundle hash manifest covers supplied code and merged inputs after upload.
    checksums = ROOT/"revisions/cluster_bundle_sha256.json"
    if checksums.exists():
        for relative,expected in json.loads(checksums.read_text()).items():
            file = ROOT/relative
            with file.open("rb") as handle:
                digest = hashlib.file_digest(handle,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else None
            if digest is None:
                from audit_revision_inputs import sha256_file
                digest = sha256_file(file)
            if digest != expected:
                raise ValueError(f"Uploaded file checksum differs: {relative}")
    print("PASS: expression SHA256, 80 sample folds, 1,120 feature tasks, Wave A 480, Wave B 640.")
    print("First two full-length timing tasks:")
    for i,row in enumerate(a[:2]):
        print(i,row["task_id"],row["n_train"],"training samples",row["permutations"],"guidance orders")
    print("Wave B index range:", 0, b[0]["task_id"], "through", len(b)-1, b[-1]["task_id"])
    print("No model training was performed.")


if __name__=="__main__":
    main()
