"""Prepare portable revision inputs using the existing train-only bracket builder."""
import argparse
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from input_files import sha256_file
from within_cell_inputs import CELLS, build_manifest
from prepare_l1000 import FILES
from make_gene_brackets import build, digest, normalized_columns, correlation_stats
from revision_data import load_manifest, manifest_tasks, validate_holdout

RELATIVE_EXPRESSION = "../preprocessing/preprocessed_data/CellPairs/cmap_all_genes_q1_tas03.csv"


def save_manifest(path, manifest):
    core = {k: v for k, v in manifest.items() if k not in ("content_sha256", "created_utc", "builder")}
    core["content_sha256"] = digest(core)
    path.write_text(json.dumps(core, indent=2, allow_nan=False)+"\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expression", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT/"results/benchmarks/rebuilt_inputs")
    args = parser.parse_args()
    expression_sha = FILES["cmap_all_genes_q1_tas03.csv"][1]
    if sha256_file(args.expression) != expression_sha:
        raise ValueError("The expression file differs from the publication matrix")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    base_path = out / "random_partition_manifest.json"
    if not base_path.is_file():
        base = build_manifest(ROOT, CELLS)
        if base["expression"]["sha256"] != FILES["all_cmap_landmarks.csv"][1]:
            raise ValueError("The landmark matrix differs from the publication matrix")
        save_manifest(base_path, base)
    base = load_manifest(base_path)
    signature = {"expression_sha256":expression_sha, "parent_sha256":sha256_file(base_path),
                 "trials":1000,"seed":42,"genes_per_domain":489,"overlap_repeats":5,
                 "builder_sha256":sha256_file(ROOT/"benchmarks/make_gene_brackets.py"),
                 "preparer_sha256":sha256_file(Path(__file__))}
    sig_path = out/"preparation_signature.json"
    if sig_path.exists() and json.loads(sig_path.read_text()) != signature:
        raise ValueError("Preparation settings/source changed; use a new output directory")
    sig_path.write_text(json.dumps(signature,indent=2)+"\n")
    # Explicit float64 parsing avoids data-dependent column inference. Only selected
    # training rows enter the builder; validation values never enter gene selection.
    genes = pd.read_csv(args.expression, nrows=0).columns[1:]
    frame = pd.read_csv(args.expression, index_col=0, dtype=dict.fromkeys(genes, np.float64))
    frame.index = frame.index.astype(str)
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError("Expression IDs/columns disagree with the frozen input")
    def reader(path, train_ids, validation_ids):
        validate_holdout(train_ids,train_ids,validation_ids,validation_ids)
        selected = frame.loc[train_ids].copy()
        if not np.isfinite(selected.to_numpy()).all() or not set(validation_ids).issubset(frame.index):
            raise ValueError("Invalid training expression or missing validation IDs")
        selected.attrs["expression_sample_count"] = len(frame)
        return selected
    combined = None
    features = {f["id"]:f for f in base["feature_sets"]}
    for split in sorted(base["splits"],key=lambda s:(s["cell"],s["fold"])):
        folder = out/"construction"/split["id"]
        if (folder/"manifest.json").exists():
            m = load_manifest(folder/"manifest.json")
        else:
            if folder.exists():
                raise ValueError(f"Incomplete construction at {folder}; inspect before retry")
            settings = SimpleNamespace(out=folder,input_manifest=base_path,expression=args.expression,
                split_ids=[split["id"]],genes_per_domain=489,trials=1000,overlap_repeats=5,
                import_fraction=.3,seed=42,include_random_reference=True,random_reference_iteration=0,
                engineering_smoke=False)
            m = build(settings,training_reader=reader)
        if combined is None:
            combined = copy.deepcopy(m)
            combined["splits"],combined["feature_sets"],combined["task_index"] = [],[],[]
            combined["diagnostics"] = []
            combined["expression"]["path"] = RELATIVE_EXPRESSION
            combined["expression"]["path_base"] = "working directory learning"
            combined["scope"] = "portable_train_only_revision_all_repeats"
        for key in ("splits","feature_sets","task_index","diagnostics"):
            combined[key].extend(copy.deepcopy(m[key]))
        # Preserve all five archived random partitions without reconstructing them.
        train = reader(args.expression,split["train_ids"],split["validation_ids"])
        z,valid = normalized_columns(train)
        positions = {g:i for i,g in enumerate(frame.columns)}
        for repeat in range(1,5):
            task = next(t for t in base["task_index"] if t["split_id"]==split["id"] and features[t["feature_id"]]["iteration"]==repeat)
            original = features[task["feature_id"]]
            record = copy.deepcopy(m["feature_sets"][0])
            record.update(label=f"existing_random_iter{repeat}",id=split["id"]+f"_existing_random_iter{repeat}",
                iteration=9+repeat,reference_feature_id=original["id"],genes_1=original["genes_1"],genes_2=original["genes_2"])
            a,b = [np.array([positions[g] for g in record[k]]) for k in ("genes_1","genes_2")]
            record.update(correlation_stats(z,valid,a,b))
            combined["feature_sets"].append(record)
            combined["task_index"].append(dict(id=record["id"],feature_id=record["id"],split_id=split["id"]))
    save_manifest(out/"manifest.json",combined)
    m = load_manifest(out/"manifest.json")
    tasks = manifest_tasks(m,frame.columns.tolist())
    cells = sorted({t["cell"].upper() for t in tasks})
    wave_a, wave_b = [], []
    for task in tasks:
        label = task["subset_label"]
        first = label in ("existing_random_iter0","overlap_repeat0") or label.startswith("disjoint_rank")
        selected = first and task["fold"] == cells.index(task["cell"].upper()) % 5
        permutations = 0
        if selected:
            permutations = 10 if task["cell"] in ("A375","HT29") and label in ("existing_random_iter0","disjoint_rank1") else 1
        row = dict(task_id=task["id"],cell=task["cell"],fold=task["fold"],partition=label,
            n_train=len(task["train_ids"]),n_validation=len(task["test_ids"]),permutations=permutations)
        (wave_a if first else wave_b).append(row)
    wave_a.sort(key=lambda r:(r["n_train"],r["task_id"]))
    # Two ordinary tasks at the head of the array measure the smallest and largest
    # training sets before the remaining array is released.
    wave_a = [wave_a[0],wave_a[-1],*wave_a[1:-1]]
    assert len(cells)==16 and len(m["splits"])==80
    assert len(wave_a)==480 and len(wave_b)==640
    assert sum(r["permutations"] for r in wave_a)==132
    for name,rows in (("wave_a_jobs.json",wave_a),("wave_b_jobs.json",wave_b)):
        (out/name).write_text(json.dumps(rows,indent=2)+"\n")
    report = dict(cells=16,folds=80,total_feature_tasks=len(tasks),wave_a_tasks=len(wave_a),
        wave_b_tasks=len(wave_b),wave_a_directional_flows=2184,all_directional_flows=4744,
        genes_per_domain=489,expression_sha256=expression_sha,expression_bytes=args.expression.stat().st_size,
        heldout_values_used_in_construction=False,training_started=False)
    (out/"VALIDATION.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
