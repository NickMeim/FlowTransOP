"""Load frozen within-cell manifests and enforce sample/feature identity."""
import hashlib
import json
from pathlib import Path

from audit_revision_inputs import sha256_file
from revision_baselines import validate_holdout


def load_manifest(path):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    core = {k: v for k, v in manifest.items() if k not in ("content_sha256", "created_utc", "builder")}
    actual = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if actual != manifest["content_sha256"] or manifest["schema_version"] != 1:
        raise ValueError("Input manifest checksum/schema mismatch")
    return manifest


def manifest_tasks(manifest, columns):
    if list(columns) != manifest["expression"]["ordered_genes"]:
        raise ValueError("Expression column order differs from the frozen manifest")
    def index(rows):
        result = {r["id"]: r for r in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate manifest record IDs")
        return result
    splits, features = index(manifest["splits"]), index(manifest["feature_sets"])
    index(manifest["task_index"])
    tasks = []
    for record in manifest["task_index"]:
        s, f = splits[record["split_id"]], features[record["feature_id"]]
        if s["cell"] != f["cell"]:
            raise ValueError("Split and feature-set cell identities differ")
        if "construction_split_id" in f:
            expected = hashlib.sha256(json.dumps(s["train_ids"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            if f["construction_split_id"] != s["id"] or f.get("construction_ids_sha256") != expected:
                raise ValueError("Feature construction fold/training IDs differ from evaluation task")
        validate_holdout(s["train_ids"], s["train_ids"], s["validation_ids"], s["validation_ids"])
        for g in (f["genes_1"], f["genes_2"]):
            if not g or len(set(g)) != len(g) or not set(g).issubset(columns):
                raise ValueError("Invalid feature list in manifest")
        tasks.append({"id": record["id"], "cell": s["cell"], "fold": s["fold"],
                      "iteration": f["iteration"], "subset_label": f["label"],
                      "train_ids": s["train_ids"], "test_ids": s["validation_ids"],
                      "genes_1": f["genes_1"], "genes_2": f["genes_2"]})
        for key in ("training_mean_cross_gene_pearson", "shared_gene_count", "construction_split_id"):
            if key in f:
                tasks[-1][key] = f[key]
    return tasks


def verify_expression(manifest, path):
    if sha256_file(Path(path)) != manifest["expression"]["sha256"]:
        raise ValueError("Expression content differs from the frozen manifest")


def task_arrays(cmap, task):
    if not cmap.index.is_unique or not cmap.columns.is_unique:
        raise ValueError("Expression IDs and columns must be unique")
    validate_holdout(task["train_ids"], task["train_ids"], task["test_ids"], task["test_ids"])
    from revision_metrics import matrix
    return tuple(matrix(cmap.loc[task[split], task[genes]].to_numpy(), split)
                 for split, genes in (("train_ids", "genes_1"), ("train_ids", "genes_2"),
                                      ("test_ids", "genes_1"), ("test_ids", "genes_2")))
