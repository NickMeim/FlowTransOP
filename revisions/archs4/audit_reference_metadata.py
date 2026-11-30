"""Inventory fold-0 cohort metadata on the cluster before freezing tissue/reference membership."""
import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import h5py
import numpy as np


ROLES = ("fold0_train", "fold0_val", "external_liver_related")
STUDY_FIELDS = ("series_id", "geo_series", "series", "gse", "gse_id", "series_accession")
TEXT_FIELDS = ("tissue", "source_name_ch1", "characteristics_ch1", "title")
EMPTY = {"", "na", "n/a", "none", "null", "unknown", "not available", "not provided", "missing"}
# Exact specimen strings and explicit tissue tags are leads for manual review.
TISSUES = {"liver", "kidney", "heart", "lung", "brain", "colon", "skin", "spleen",
           "pancreas", "skeletal muscle", "small intestine", "adipose", "blood"}
CULTURE = re.compile(r"\b(cell lines?|organoids?|cultured|culture|xenografts?|hepg2|huh[- ]?7|hepa1[- ]?6|aml12|ipscs?)\b", re.I)
TISSUE_TAG = re.compile(r"(?:^|[;|,\n\t])\s*(?:tissue(?: of origin)?|organ|source tissue)\s*[:=]\s*([^;|,\n\t]+)", re.I)
GSE = re.compile(r"\bGSE\s*(\d+)\b", re.I)


def decode(value):
    if isinstance(value, (list, tuple, np.ndarray)) and np.ndim(value):
        return " | ".join(decode(v) for v in value)
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8", errors="replace")
    value = str(value).strip()
    return "" if value.lower() in EMPTY else value


def study_ids(values):
    found = set()
    for field, value in values.items():
        found.update("GSE" + s for s in GSE.findall(value))
        if field in ("series_id", "gse", "gse_id") and re.fullmatch(r"\d+(?:[|;,\s]+\d+)*", value):
            found.update("GSE" + s for s in re.findall(r"\d+", value) if int(s) > 0)
    return sorted(found)


def tissue_hint(values):
    labels = [values.get(k, "") for k in ("tissue", "source_name_ch1")]
    labels.extend(TISSUE_TAG.findall(values.get("characteristics_ch1", "")))
    clean = {re.sub(r"\s+tissue$", "", s.strip().casefold()) for s in labels}
    matches = sorted(clean & TISSUES)
    if len(matches) == 1:
        return matches[0]
    return "conflicting" if matches else "unresolved"


def indexed_roles(root, species, n):
    split = json.loads((root / "splits" / f"{species}_split.json").read_bytes())
    prep = root / "preprocessed"
    roles = np.full(n, -1, dtype=np.int8)
    ids = {}
    for key, sidecar in [("train", "sample_ids"), ("test", "test_sample_ids")]:
        cols = np.asarray(split[key + "_indices"], dtype=np.int64)
        order = np.argsort(cols)
        cols = cols[order]
        if not len(cols) or cols[0] < 0 or cols[-1] >= n or np.any(np.diff(cols) == 0) or np.any(roles[cols] != -1):
            raise ValueError(f"{species} invalid or overlapping {key} HDF5 indices")
        ordered = np.asarray(split[key + "_ids"])[order]
        saved = np.load(prep / f"{species}_{sidecar}.npy", mmap_mode="r")
        if not np.array_equal(saved, ordered):
            raise ValueError(f"{species} {sidecar} differs from split accessions")
        ids.update(zip(cols.tolist(), ordered.tolist()))
        if key == "test":
            roles[cols] = 2
        else:
            rows = [np.load(prep / f"{species}_fold0_{name}_idx.npy") for name in ("train", "val")]
            if not np.array_equal(np.sort(np.concatenate(rows)), np.arange(len(cols))):
                raise ValueError(f"{species} fold rows do not partition the matrix")
            for i, idx in enumerate(rows):
                roles[cols[idx]] = i
    if len(set(ids.values())) != len(ids):
        raise ValueError(f"{species} duplicate accessions")
    return roles, ids


def table(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def scan(root, out, species, schema, coverage, hints, hint_studies, studies):
    path = root / f"{species}_gene_v2.latest.h5"
    if not path.exists():
        candidates = sorted(root.glob(f"{species}_gene_v2*.h5"))
        if len(candidates) != 1:
            raise ValueError(f"Expected {path}; alternatives: {candidates}")
        path = candidates[0]
    with h5py.File(path, "r") as handle, gzip.open(out / f"{species}_specimens.csv.gz", "wt", encoding="utf-8", newline="") as dest:
        meta = handle["meta/samples"]
        accessions = meta["geo_accession"]
        n = accessions.size
        roles, ids = indexed_roles(root, species, n)
        fields = {}
        for key, ds in meta.items():
            if not isinstance(ds, h5py.Dataset):
                continue
            axis = next((i for i, length in enumerate(ds.shape) if length == n), None)
            selected = key in ("geo_accession", *STUDY_FIELDS, *TEXT_FIELDS) and axis is not None
            schema.append((species, path.name, key, ds.shape, str(ds.dtype), selected))
            if selected:
                fields[key] = (ds, axis)
        if "geo_accession" not in fields:
            raise ValueError("Expected sample-major or singleton-axis geo_accession")
        writer = csv.writer(dest)
        writer.writerow(["role", "h5_column", "gsm", "gse_ids", "tissue_hint", "culture_term_flag", *fields])
        for start in range(0, n, 4096):
            end = min(n, start + 4096)
            block = {}
            for key, (ds, axis) in fields.items():
                selection = [slice(None)] * ds.ndim
                selection[axis] = slice(start, end)
                block[key] = np.moveaxis(ds[tuple(selection)], axis, 0)
            for i in np.flatnonzero(roles[start:end] >= 0):
                col = start + int(i)
                role = ROLES[roles[col]]
                vals = {k: decode(v[i]) for k, v in block.items()}
                if vals["geo_accession"] != ids[col]:
                    raise ValueError(f"HDF5/split mismatch at {species} column {col}")
                groups = study_ids({k: vals[k] for k in STUDY_FIELDS if k in vals})
                hint = tissue_hint(vals)
                flag = bool(CULTURE.search(" ".join(vals.get(k, "") for k in TEXT_FIELDS)))
                counter = coverage[species, role]
                counter["samples"] += 1
                counter["with_gse"] += bool(groups)
                counter["multiple_gse"] += len(groups) > 1
                for key in TEXT_FIELDS:
                    counter[key] += bool(vals.get(key))
                hints[species, role, hint, flag] += 1
                hint_studies[species, role, hint, flag].update(groups)
                for g in groups:
                    studies[species, g].add(role)
                writer.writerow([role, col, vals["geo_accession"], "|".join(groups), hint, flag, *vals.values()])
    print(f"Checked {len(ids):,} {species} accessions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    coverage, hints, studies, schema = defaultdict(Counter), Counter(), defaultdict(set), []
    hint_studies = defaultdict(set)
    for species in ("human", "mouse"):
        scan(args.root, out, species, schema, coverage, hints, hint_studies, studies)
    table(out / "fields.csv", ["species", "file", "field", "shape", "dtype", "read_values"], schema)
    metrics = ["samples", "with_gse", "multiple_gse", *TEXT_FIELDS]
    table(out / "coverage.csv", ["species", "role", *metrics],
          ([*key, *(counts[m] for m in metrics)] for key, counts in sorted(coverage.items())))
    table(out / "tissue_hints.csv",
          ["species", "role", "tissue_hint", "culture_term_flag", "sample_count", "unique_gse_count"],
          ([*key, count, len(hint_studies[key])] for key, count in sorted(hints.items())))
    overlap = Counter((species, "|".join(sorted(roles))) for (species, gse), roles in studies.items())
    table(out / "study_overlap.csv", ["species", "roles_containing_gse", "unique_gse_count"],
          ([*key, count] for key, count in sorted(overlap.items())))
    pending = out / "metadata_audit.partial"
    with ZipFile(pending, "x", compression=ZIP_DEFLATED) as z:
        for name in ("fields.csv", "coverage.csv", "tissue_hints.csv", "study_overlap.csv"):
            z.write(out / name, name)
    result = out / "metadata_audit.zip"
    pending.rename(result)
    print(f"COMPLETE. Return {result.resolve()}", flush=True)


if __name__ == "__main__":
    main()
