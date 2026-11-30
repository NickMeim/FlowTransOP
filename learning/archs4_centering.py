"""Audit historical ARCHS4 inputs or score both normal directions against their archive."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


SPECIES = ("human", "mouse")
DIRECTIONS = {"h2m": ("human", "mouse"), "m2h": ("mouse", "human")}
PARITY_ATOL = 1e-5
PROJECT = Path(__file__).resolve().parents[1]
ARCHIVED_MAP = PROJECT / "archived" / "liver_mas_fibrosis" / "orthologue_gene_map.csv"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_fold(path, number):
    # Each species' JSON array contains ten large objects. Retain one at a time.
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as handle:
        buffer = ""
        while True:
            buffer = buffer.lstrip(" \t\r\n[,")
            if buffer.startswith("]"):
                raise ValueError(f"No fold {number} in {path}")
            try:
                fold, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk = handle.read(16 * 1024 * 1024)
                if not chunk:
                    raise ValueError(f"Incomplete fold array or missing fold {number}: {path}")
                buffer += chunk
                continue
            if fold["fold"] == number:
                return fold
            buffer = buffer[end:]


def membership(root, species, number, cohort):
    splits = root / "splits"
    split = json.loads((splits / f"{species}_split.json").read_bytes())
    fold = load_fold(splits / f"{species}_folds.json", number)
    # The matrix writer sorts the physical HDF5 columns before writing.
    columns = np.asarray(split["train_indices"])
    order = np.argsort(columns)
    columns = columns[order]
    ids = np.asarray(split["train_ids"])[order]
    check(np.all(np.diff(columns) > 0), f"{species}: nonunique pool columns")
    rows = {}
    for role in ("train", "val"):
        pos = np.searchsorted(columns, fold[role + "_indices"])
        check(np.all(pos < len(ids)) and
              np.array_equal(columns[pos], fold[role + "_indices"]) and
              np.array_equal(ids[pos], fold[role + "_ids"]), f"{species}: {role} ID/index mismatch")
        rows[role] = pos
    check(np.array_equal(np.sort(np.concatenate(list(rows.values()))), np.arange(len(ids))),
          f"{species}: fold membership does not partition the pool")
    external = np.asarray(split["test_ids"])[np.argsort(split["test_indices"])]
    check(len(set(ids)) == len(ids) and len(set(external)) == len(external)
          and set(ids).isdisjoint(external), f"{species}: ambiguous or overlapping accessions")
    query = ids[rows["val"]] if cohort == "cv" else external
    return rows, ids, query


def load_array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def archived_scores(root, prefix, number, direction, count):
    path = root / "evaluation" / f"{prefix}orthologue_{direction}_fold{number}.csv"
    values = np.full(count, np.nan)
    with path.open(newline="") as handle:
        for rec in csv.DictReader(handle):
            if rec["model_type"] != "FlowTransOP":
                continue
            i = int(rec["sample_idx"])
            val = float(rec["pearson"])
            check(0 <= i < count and np.isnan(values[i]) and np.isfinite(val)
                  and int(rec["fold"]) == number and rec["direction"] == direction,
                  f"{path}: invalid archive record {i}")
            values[i] = val
    check(np.isfinite(values).all(), f"{path}: incomplete sample indices")
    summary = path.with_name(f"{prefix}orthologue_{direction}_summary_fold{number}.csv")
    with summary.open(newline="") as handle:
        normal, = [r for r in csv.DictReader(handle) if r["model_type"] == "FlowTransOP"]
    check(int(normal["n_samples"]) == count and
          abs(float(normal["per_sample_mean"]) - values.mean()) <= 1e-6,
          f"{summary}: per-sample summary mismatch")
    return values, int(normal["n_orthologues"])


def inputs(args):
    root = args.root.resolve()
    prep = root / "preprocessed"
    domains, archives, missing, pair_counts = {}, {}, [], []
    for direction, (species, _) in DIRECTIONS.items():
        rows, ids, queries = membership(root, species, args.fold, args.cohort)
        base = prep / species
        paths = {key: Path(str(base) + suffix + ".npy") for key, suffix in {
            "matrix": "_X", "ids": "_sample_ids", "genes": "_genes",
            "train": f"_fold{args.fold}_train_idx", "val": f"_fold{args.fold}_val_idx"}.items()}
        if args.cohort == "liver":
            paths.update(test=prep / f"{species}_test_X.npy", test_ids=prep / f"{species}_test_sample_ids.npy")
        data = {}
        for key, path in paths.items():
            if path.is_file():
                data[key] = load_array(path)
                print(f"{path}  {data[key].shape}  {data[key].dtype}  {path.stat().st_size} bytes")
            else:
                missing.append(path)
        for key, expected in (("ids", ids), ("train", rows["train"]), ("val", rows["val"]), ("test_ids", queries)):
            if key in data:
                check(data[key].ndim == 1 and np.array_equal(data[key], expected),
                      f"{species}: saved {key} differs from split order")
        for key in ("train", "val"):
            if key in data:
                check(np.issubdtype(data[key].dtype, np.integer), f"{species}: noninteger {key}")
        for key, size in (("matrix", len(ids)), ("test", len(queries))):
            if key in data:
                arr = data[key]
                check(arr.ndim == 2 and arr.shape[0] == size and arr.dtype == np.float32,
                      f"{species}: unexpected {key} layout")
                if "genes" in data:
                    check(data["genes"].shape == (arr.shape[1],), f"{species}: gene width mismatch")
        data["queries"] = queries
        domains[species] = data
        prefix = "" if args.cohort == "cv" else "liver_"
        archives[direction], n = archived_scores(root, prefix, args.fold, direction, len(queries))
        pair_counts.append(n)
        print(f"{species}: fold train={len(rows['train'])}, val={len(rows['val'])}, "
              f"{args.cohort} queries={len(queries)}, archived mean r={archives[direction].mean():.8f}, pairs={n}")
    if args.decoded_dir:
        for direction, (src, tgt) in DIRECTIONS.items():
            stem = args.decoded_dir / f"fold{args.fold}_{args.cohort}_{direction}"
            files = [Path(str(stem) + suffix + ".npy") for suffix in ("_mu", "_sample_ids", "_genes")]
            missing.extend(p for p in files if not p.is_file())
            if all(p.is_file() for p in files):
                mu, query_ids, target_genes = map(load_array, files)
                check(np.array_equal(query_ids, domains[src]["queries"]), f"{stem}: prediction order mismatch")
                check(mu.shape == (len(query_ids), len(target_genes)) and target_genes.ndim == 1
                      and np.issubdtype(mu.dtype, np.floating), f"{stem}: decoded schema mismatch")
                if "genes" in domains[tgt]:
                    check(np.array_equal(target_genes, domains[tgt]["genes"]), f"{stem}: target genes mismatch")
                domains[src]["mu"] = mu
    else:
        for suffix in ("normal", "normal_m2h"):
            path = root / "models" / f"fold_{args.fold}_{suffix}.pt"
            if path.is_file():
                print(f"{path}  {path.stat().st_size} bytes")
            else:
                missing.append(path)
    pairs = []
    if all("genes" in domains[s] for s in SPECIES):
        # Same lowercasing, sorted intersection and last-column rule as build_orthologue_map.
        lookups = [{str(g).lower(): i for i, g in enumerate(domains[s]["genes"])} for s in SPECIES]
        for s, lookup in zip(SPECIES, lookups):
            print(f"{s}: duplicate lowercased columns={len(domains[s]['genes']) - len(lookup)}")
        common = sorted(lookups[0].keys() & lookups[1].keys())
        pairs = [(g, lookups[0][g], lookups[1][g]) for g in common]
        check(len(pairs) >= 2 and pair_counts == [len(pairs)] * 2, "Historical symbol-map size mismatch")
        for j, s in enumerate(SPECIES, 1):
            domains[s]["cols"] = np.array([p[j] for p in pairs])
    if args.archived_map:
        with args.archived_map.open(newline="") as handle:
            reference = list(csv.DictReader(handle))
        expected = sorted((r["human_gene"].lower(), int(r["human_gene_index"]), int(r["mouse_gene_index"]))
                          for r in reference)
        check(all(r["human_gene"].lower() == r["mouse_gene"].lower() for r in reference)
              and len({g for g, _, _ in expected}) == len(reference)
              and pair_counts == [len(reference)] * 2, "Archived symbol map differs from score archives")
        if pairs:
            check(pairs == expected, "Rebuilt symbol pairs or column indices differ from archived map")
        print(f"Archived symbol/index table: {len(reference)} pairs; "
              + ("matches both gene arrays" if pairs else "gene-array comparison pending"))
    return domains, archives, pairs, missing


def train_mean(data, batch):
    total = np.zeros(data["matrix"].shape[1], dtype=np.float64)
    rows = np.sort(data["train"])
    for i in range(0, len(rows), batch):
        total += data["matrix"][rows[i:i + batch]].sum(axis=0, dtype=np.float64)
    check(np.isfinite(total).all(), "Nonfinite observed training expression")
    return total / len(rows)


def correlations(a, b):
    a = a.astype(np.float64) - a.mean(axis=1, dtype=np.float64, keepdims=True)
    b = b.astype(np.float64) - b.mean(axis=1, dtype=np.float64, keepdims=True)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(axis=1), den, out=np.full(len(a), np.nan), where=den > 1e-12)


def predictor(args, domains):
    if args.decoded_dir:
        return lambda direction, pos, x: domains[DIRECTIONS[direction][0]]["mu"][pos]
    import torch
    import evaluate_translation as et

    models = args.root / "models"
    def checkpoint(suffix):
        return torch.load(models / f"fold_{args.fold}_{suffix}.pt", map_location="cpu", weights_only=False)

    ck = checkpoint("normal")
    reverse = checkpoint("normal_m2h")
    cfg = ck["args"]
    check(cfg == reverse["args"], "Forward/reverse checkpoint configurations differ")
    check("ensemble_id" not in cfg and cfg.get("fold") == args.fold,
          "Expected the requested CV fold checkpoint, found full-data ensemble or incompatible fold metadata")
    eh, em, dh, dm, forward = et.build_models(cfg, *(len(domains[s]["genes"]) for s in SPECIES), "cpu")
    back = et.Flow(cfg["latent_dim"], cfg["latent_dim"] // 2, dtype=torch.float)
    for model, key in [(eh, "encoder_human"), (em, "encoder_mouse"), (dh, "decoder_human"),
                       (dm, "decoder_mouse"), (forward, "flow_h2m"), (back, "flow_m2h")]:
        model.load_state_dict((reverse if key == "flow_m2h" else ck)[key])
        model.eval().to(args.device)
    legs = {"h2m": (eh, forward, dm), "m2h": (em, back, dh)}

    @torch.inference_mode()
    def predict(direction, pos, x):
        enc, flow, dec = legs[direction]
        z = enc(torch.from_numpy(x).to(args.device, dtype=torch.float32))
        mu, _ = dec(et.flow_step_n(flow, z, n_steps=10))
        return mu.cpu().numpy()
    return predict


def file_record(path, checksum):
    stat = path.stat()
    record = {"path": str(path.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if checksum:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        record["sha256"] = digest.hexdigest()
    return record


def provenance(args, domains):
    records = {}
    for s, domain in domains.items():
        for key, arr in domain.items():
            if isinstance(arr, np.memmap):
                path = Path(arr.filename)
                records[path] = key not in {"matrix", "test", "mu"}
        for label in ("split", "folds"):
            records[args.root / "splits" / f"{s}_{label}.json"] = True
    prefix = "" if args.cohort == "cv" else "liver_"
    for d in DIRECTIONS:
        for suffix in ("", "_summary"):
            records[args.root / "evaluation" / f"{prefix}orthologue_{d}{suffix}_fold{args.fold}.csv"] = True
        if args.decoded_dir:
            for suffix in ("genes", "sample_ids"):
                records[args.decoded_dir / f"fold{args.fold}_{args.cohort}_{d}_{suffix}.npy"] = True
    if not args.decoded_dir:
        for suffix in ("normal", "normal_m2h"):
            records[args.root / "models" / f"fold_{args.fold}_{suffix}.pt"] = True
        for name in ("evaluate_translation.py", "models.py"):
            records[Path(__file__).with_name(name)] = True
    records[Path(__file__)] = True
    if args.archived_map:
        records[args.archived_map] = True
    return [file_record(path, checksum) for path, checksum in records.items()]


def score(args, domains, archives, pairs, *, predict=None, training_means=None):
    output = args.out.resolve()
    check(not output.exists(), f"Choose a new output directory: {output}")
    if predict is None:
        predict = predictor(args, domains)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "complete"
        stage.mkdir()
        with (stage / "symbol_map.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["lowercase_symbol", "human_column", "mouse_column", "human_symbol", "mouse_symbol"])
            for g, h, m in pairs:
                writer.writerow([g, h, m, domains["human"]["genes"][h], domains["mouse"]["genes"][m]])
        for s in SPECIES:
            domains[s]["mean"] = (train_mean(domains[s], args.batch) if training_means is None
                                  else training_means[s])
            np.save(stage / f"{s}_observed_train_mean.npy", domains[s]["mean"])
        info = {"fold": args.fold, "cohort": args.cohort, "root": str(args.root.resolve()),
                "prediction_source": str(args.decoded_dir.resolve()) if args.decoded_dir else "normal checkpoints",
                "parity_atol": PARITY_ATOL, "symbol_pairs": len(pairs), "directions": {},
                "inputs": provenance(args, domains), "batch": args.batch, "query_limit": args.limit,
                "numpy": np.__version__}
        if not args.decoded_dir:
            import torch
            info.update(torch=str(torch.__version__), device=args.device, midpoint_steps=10)
        with (stage / "scores.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["fold", "cohort", "direction", "model_type", "sample_idx", "sample_id",
                             "source_matrix_row", "pearson_raw", "pearson_centered", "archived_raw"])
            for direction, (source, target) in DIRECTIONS.items():
                src, tgt = domains[source], domains[target]
                n = len(src["queries"])
                positions = np.linspace(0, n - 1, min(n, args.limit or n), dtype=np.int64)
                max_error, n_raw_na, n_centered_na = 0.0, 0, 0
                for i in range(0, len(positions), args.batch):
                    pos = positions[i:i + args.batch]
                    rows = src["val"][pos] if args.cohort == "cv" else pos
                    x = (src["matrix"] if args.cohort == "cv" else src["test"])[rows]
                    mu = predict(direction, pos, x)[:, tgt["cols"]]
                    observed = x[:, src["cols"]]
                    check(np.isfinite(observed).all() and np.isfinite(mu).all(), "Nonfinite input or prediction")
                    raw = correlations(mu, observed)
                    centered = correlations(mu - tgt["mean"][tgt["cols"]], observed - src["mean"][src["cols"]])
                    old = archives[direction][pos]
                    # Historical undefined Pearson was written as zero.
                    err = np.abs(np.nan_to_num(raw) - old)
                    j = int(np.argmax(err))
                    check(err[j] <= PARITY_ATOL,
                          f"Raw parity failed: {direction} {src['queries'][pos[j]]}, "
                          f"recomputed={raw[j]}, archive={old[j]}, difference={err[j]}")
                    max_error = max(max_error, float(err[j]))
                    n_raw_na += int(np.isnan(raw).sum())
                    n_centered_na += int(np.isnan(centered).sum())
                    for k, p in enumerate(pos):
                        writer.writerow([args.fold, args.cohort, direction, "FlowTransOP", p, src["queries"][p],
                                         rows[k], raw[k] if np.isfinite(raw[k]) else "NA",
                                         centered[k] if np.isfinite(centered[k]) else "NA", old[k]])
                info["directions"][direction] = dict(rows=len(positions), max_abs_raw_error=max_error,
                                                    raw_na=n_raw_na, centered_na=n_centered_na)
        (stage / "summary.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "score"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "archs4")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--cohort", choices=["cv", "liver"], default="cv")
    parser.add_argument("--decoded-dir", type=Path, help="Matched normal decoder means and ID/gene sidecars")
    parser.add_argument("--archived-map", type=Path, default=ARCHIVED_MAP if ARCHIVED_MAP.is_file() else None,
                        help="Historical symbol/index CSV used to verify the reconstructed map")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--limit", type=int, default=64, help="Queries per direction, equally spaced; 0 selects all")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.fold < 0 or args.batch <= 0 or args.limit < 0 or (args.action == "score" and args.out is None):
        parser.error("Use fold >= 0, batch > 0, limit >= 0 and supply --out for scoring")
    domains, archives, pairs, missing = inputs(args)
    for p in missing:
        print(f"MISSING  {p}")
    if missing:
        raise SystemExit(2)
    if args.action == "score":
        score(args, domains, archives, pairs)
        print(f"Completed {args.out}")
    else:
        print("Required files present and array coordinates checked. Raw-score reproduction requires scoring.")


if __name__ == "__main__":
    main()
