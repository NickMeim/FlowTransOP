"""Validate existing within-cell inputs and save a reusable manifest; no training.

Python 3.9+ and NumPy. Historical CSVs/arrays are read only. Object-dtype gene
arrays are loaded from this trusted local repository, as in the existing runner.
This records random gene partitions, not the corrected easy/difficult brackets.
"""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from input_files import fingerprint

CELLS = ("PC3", "HT29", "MCF7", "A549", "NPC", "HEPG2", "A375", "YAPC",
         "U2OS", "MCF10A", "HA1E", "HCC515", "ASC", "VCAP", "HUVEC", "HELA")


def expression_index(path):
    """Inspect identifiers and CSV shape without retaining expression values."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        genes = header[1:]
        if not genes or any(not g.strip() for g in genes) or len(set(genes)) != len(genes):
            raise ValueError("Expression gene columns are empty or duplicated")
        ids = set()
        for line, row in enumerate(reader, 2):
            if len(row) != len(header):
                raise ValueError(f"Expression CSV record {line}: unexpected column count")
            sample = row[0]
            if not sample.strip() or sample in ids:
                raise ValueError(f"Expression CSV record {line}: empty or duplicate sample ID")
            ids.add(sample)
    if not ids:
        raise ValueError("Expression matrix has no samples")
    return genes, ids


def sample_ids(path, cell):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if len(set(columns)) != len(columns) or not {"sig_id", "cell_iname"}.issubset(columns):
            raise ValueError(f"Missing/duplicate identity columns: {path}")
        ids = []
        for row in reader:
            if row.get("cell_iname") != cell:
                raise ValueError(f"Wrong cell identity in {path}")
            value = row.get("sig_id")
            if not value or not value.strip():
                raise ValueError(f"Missing sample ID in {path}")
            ids.append(value)
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError(f"Too few or duplicate sample IDs: {path}")
    return ids


def validate_split(train, validation, available):
    if set(train) & set(validation):
        raise ValueError("Exact sample IDs occur in both training and validation")
    missing = (set(train) | set(validation)) - available
    if missing:
        raise ValueError(f"{len(missing)} samples absent from expression matrix: {sorted(missing)[:3]}")


def gene_partition(path, columns):
    original = np.load(path, allow_pickle=True)
    if original.ndim != 1:
        raise ValueError(f"Gene array must be one-dimensional: {path}")
    g1 = original.astype(str).tolist()
    if not g1 or len(set(g1)) != len(g1):
        raise ValueError(f"Empty or duplicate gene list: {path}")
    missing = set(g1) - set(columns)
    if missing:
        raise ValueError(f"Genes absent from expression columns: {sorted(missing)[:3]}")
    # Match build_tasks in TRANSACTrandomBaselineScript.py exactly: g1 keeps
    # saved order; np.setdiff1d sorts the complementary domain lexicographically.
    g2 = np.setdiff1d(columns, g1).tolist()
    if not g2:
        raise ValueError(f"Empty complementary gene list: {path}")
    return g1, g2


def build_manifest(repo, cells):
    repo = Path(repo).resolve()
    base = repo / "preprocessing/preprocessed_data/SameCellimputationModel"
    expression = repo / "preprocessing/preprocessed_data/CellPairs/drug_landmarks.csv"
    files = []

    def track(path):
        record = fingerprint(path)
        files.append(record)
        return record

    expression_record = track(expression)
    genes, available = expression_index(expression)
    splits, features, tasks = [], [], []
    for cell in cells:
        for fold in range(5):
            train_path = base / cell / f"train_{fold}.csv"
            val_path = base / cell / f"val_{fold}.csv"
            train_file, val_file = track(train_path), track(val_path)
            train, validation = sample_ids(train_path, cell), sample_ids(val_path, cell)
            validate_split(train, validation, available)
            splits.append({"id": f"{cell}_fold{fold}", "cell": cell, "fold": fold,
                           "train_ids": train, "validation_ids": validation,
                           "train_file": train_file, "validation_file": val_file})
        for iteration in range(5):
            path = base / f"genes_1{cell}_iter{iteration}.npy"
            source = track(path)
            g1, g2 = gene_partition(path, genes)
            feature_id = f"{cell}_random_iter{iteration}"
            features.append({"id": feature_id, "cell": cell, "iteration": iteration,
                             "label": "existing_random_partition", "genes_1": g1,
                             "genes_2": g2, "shared_gene_count": len(set(g1) & set(g2)),
                             "source": source, "construction_provenance": "historical; not certified by this input check"})
            for fold in range(5):
                tasks.append({"id": f"{cell}_iter{iteration}_fold{fold}",
                              "split_id": f"{cell}_fold{fold}", "feature_id": feature_id})
    # Check that the fingerprints still describe the files read above.
    for record in files:
        stat = Path(record["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (record["bytes"], record["mtime_ns"]):
            raise ValueError(f"Input changed during validation: {record['path']}")
    manifest = {"schema_version": 1, "scope": "existing_within_cell_inputs",
                "expression": {**expression_record, "ordered_genes": genes,
                               "sample_count": len(available)},
                "splits": splits, "feature_sets": features, "task_index": tasks,
                "policies": {"historical_splits_modified": False,
                             "condition_disjoint_required": False,
                             "cross_cell_in_scope": False,
                             "task_index_is_training_schedule": False,
                             "corrected_brackets_included": False,
                             "expression_values_validated": False}}
    content = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["content_sha256"] = hashlib.sha256(content).hexdigest()
    manifest["created_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["builder"] = fingerprint(Path(__file__))
    return manifest
