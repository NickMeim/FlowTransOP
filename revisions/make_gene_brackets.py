"""Construct fold-specific L1000 feature brackets from training expression only.

The publication-sized design needs >= 3,912 nonconstant genes (four disjoint
978-gene pools). Reduced landmark-only runs require --engineering-smoke and are
never labeled final benchmark inputs. Historical inputs are not overwritten.
"""
import argparse
import copy
import csv
import hashlib
import json
import platform
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from audit_revision_inputs import prepare_output
from build_revision_metadata import fingerprint
from revision_data import load_manifest
from revision_baselines import validate_holdout


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_training(expression, ids, required_validation_ids=()):
    """Only convert/select training expression. Validation values never enter selection."""
    with Path(expression).open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle))
    genes = header[1:]
    if not genes or any(not g.strip() for g in genes) or len(set(genes)) != len(genes):
        raise ValueError("Expression gene names must be nonempty and unique")
    wanted = set(ids)
    if len(wanted) != len(ids) or not ids:
        raise ValueError("Training IDs must be unique and nonempty")
    found, seen = [], set()
    # dtype=str prevents held-out values from changing type inference or numeric filtering.
    for chunk in pd.read_csv(expression, index_col=0, dtype=str, chunksize=128):
        chunk.index = chunk.index.astype(str)
        chunk_ids = set(chunk.index)
        if len(chunk_ids) != len(chunk) or seen & chunk_ids or any(not s.strip() for s in chunk_ids):
            raise ValueError("Expression sample IDs must be nonempty and unique")
        seen.update(chunk_ids)
        selected = chunk.loc[chunk.index.isin(wanted)]
        if len(selected):
            found.append(selected)
    if not found:
        raise ValueError("No training samples were found")
    frame = pd.concat(found)
    if not frame.index.is_unique or set(frame.index) != wanted:
        raise ValueError("Missing or duplicated training samples in expression matrix")
    frame = frame.loc[ids, genes].astype(np.float64)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Training expression contains nonfinite values")
    if not set(required_validation_ids).issubset(seen):
        raise ValueError("Validation samples are missing from the expression matrix")
    frame.attrs["expression_sample_count"] = len(seen)
    return frame


def normalized_columns(frame):
    x = frame.to_numpy(dtype=float)
    if len(x) < 3 or not np.isfinite(x).all():
        raise ValueError("At least three finite training observations are required")
    centered = x-x.mean(0)
    norms = np.linalg.norm(centered, axis=0)
    valid = norms > 1e-12
    z = np.divide(centered, norms, out=np.zeros_like(centered), where=valid)
    return z, valid


def correlation_stats(z, valid, a, b):
    va, vb = np.asarray(a)[valid[a]], np.asarray(b)[valid[b]]
    count = len(va)*len(vb)
    shared = len(set(va) & set(vb))
    total = float(z[:, va].sum(1) @ z[:, vb].sum(1)) if count else 0.
    return {"training_mean_cross_gene_pearson": total/count if count else None,
            "training_mean_cross_gene_pearson_excluding_identical_genes":
                (total-shared)/(count-shared) if count > shared else None,
            "defined_cross_gene_pairs": count, "identical_gene_pairs": shared,
            "constant_genes_domain1": len(a)-len(va), "constant_genes_domain2": len(b)-len(vb)}


def optimize_partition(z, pool, ranking_scores, n, trials, seed):
    """Deterministic random search; mean cross-correlation without a p-by-p matrix."""
    rng = np.random.default_rng(seed)
    weights = np.exp(ranking_scores-ranking_scores.max())
    weights /= weights.sum()
    pool_z = z[:, pool]
    total = pool_z.sum(1)
    best, best_a, anchor = -np.inf, None, None
    uniform_after = None
    for attempt in range(trials):
        a = rng.choice(len(pool), n, replace=False, p=weights)
        sums = pool_z[:, a].sum(1)
        score = float(sums @ (total-sums)/(n*n))
        if score > best:
            best, best_a = score, a.copy()
        if anchor is None:
            anchor = best
        if weights is not None and (attempt+1) % 200 == 0:
            improvement = (best-anchor)/max(abs(anchor), 1e-12)
            if improvement < .05:
                weights, uniform_after = None, attempt+1
            anchor = best
    a = np.sort(pool[best_a])
    b = np.sort(np.setdiff1d(pool, a))
    return a, b, uniform_after


def construct_brackets(train, n=489, trials=1000, overlap_repeats=5, import_fraction=.3, seed=42):
    if n < 2 or trials < 1 or overlap_repeats < 1 or not 0 < import_fraction < 1:
        raise ValueError("Invalid bracket configuration")
    imported = int(n*import_fraction)
    if imported < 1 or imported >= n:
        raise ValueError("Import fraction must leave imported and retained genes")
    if not train.columns.is_unique or not train.index.is_unique:
        raise ValueError("Training gene/sample IDs must be unique")
    genes = np.asarray(train.columns.astype(str))
    z, valid = normalized_columns(train)
    remaining = np.flatnonzero(valid)
    if len(remaining) < 8*n:
        raise ValueError(f"Four separate {2*n}-gene pools require at least {8*n} nonconstant genes; found {len(remaining)}. Supply the full all-gene matrix; do not shrink the scientific design silently.")
    disjoint = []
    for group in range(4):
        # Mean signed Pearson against other remaining genes; excludes self-correlation.
        scores = (z[:, remaining].T @ z[:, remaining].sum(1)-1)/(len(remaining)-1)
        ranked = np.lexsort((genes[remaining], -scores))[:2*n]
        pool = remaining[ranked]
        group_seed = int(np.random.SeedSequence([seed, group]).generate_state(1)[0])
        a, b, uniform_after = optimize_partition(z, pool, scores[ranked], n, trials, group_seed)
        record = {"greedy_pool_index": group+1, "genes_1": genes[a].tolist(), "genes_2": genes[b].tolist(),
                  "seed": group_seed, "uniform_sampling_after_trial": uniform_after,
                  **correlation_stats(z, valid, a, b)}
        disjoint.append(record)
        remaining = remaining[~np.isin(remaining, pool)]
    # Labels describe achieved TRAINING correlation rank, not an assumed monotonic pool order.
    disjoint.sort(key=lambda r: (-r["training_mean_cross_gene_pearson"], r["greedy_pool_index"]))
    for i, record in enumerate(disjoint, 1):
        record["label"] = f"disjoint_rank{i}"
    best = disjoint[0]
    positions = {gene: i for i, gene in enumerate(genes)}
    original1 = np.array([positions[g] for g in best["genes_1"]])
    original2 = np.array([positions[g] for g in best["genes_2"]])
    overlap = []
    for i in range(overlap_repeats):
        draw_seed = int(np.random.SeedSequence([seed, 4, i]).generate_state(1)[0])
        rng = np.random.default_rng(draw_seed)
        retained1 = rng.choice(original1, n-imported, replace=False)
        retained2 = rng.choice(original2, n-imported, replace=False)
        imported1 = rng.choice(original1, imported, replace=False)
        imported2 = rng.choice(original2, imported, replace=False)
        a = np.sort(np.concatenate((retained1, imported2)))
        b = np.sort(np.concatenate((retained2, imported1)))
        overlap.append({"label": f"overlap_repeat{i}", "genes_1": genes[a].tolist(), "genes_2": genes[b].tolist(),
                        "seed": draw_seed, "imported_genes_per_domain": imported,
                        **correlation_stats(z, valid, a, b)})
    records = disjoint+overlap
    for r in records:
        shared = sorted(set(r["genes_1"]) & set(r["genes_2"]))
        r.update(n_genes_1=len(r["genes_1"]), n_genes_2=len(r["genes_2"]),
                 shared_gene_count=len(shared), shared_fraction_domain1=len(shared)/n,
                 shared_fraction_domain2=len(shared)/n)
        if len(set(r["genes_1"])) != n or len(set(r["genes_2"])) != n:
            raise AssertionError("Generated feature counts/uniqueness changed")
        if r["label"].startswith("overlap") and not shared:
            raise ValueError("Overlap draw has no shared genes; use another construction seed")
    return records, {"eligible_genes": int(valid.sum()), "excluded_constant_genes": genes[~valid].tolist()}


def build(args, training_reader=None):
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("Use a new bracket output directory")
    if args.genes_per_domain != 489 and not args.engineering_smoke:
        raise ValueError("Changing the 489-gene scientific design requires --engineering-smoke")
    if args.engineering_smoke and args.include_random_reference:
        raise ValueError("Reduced smoke runs require --no-include-random-reference")
    base = load_manifest(args.input_manifest)
    split_map = {s["id"]: s for s in base["splits"]}
    if len(set(args.split_ids)) != len(args.split_ids) or not set(args.split_ids).issubset(split_map):
        raise ValueError("Unknown or duplicated split IDs")
    expression_record = fingerprint(args.expression)
    records, tasks, splits, diagnostics = [], [], [], []
    for split_id in args.split_ids:
        split = copy.deepcopy(split_map[split_id])
        validate_holdout(split["train_ids"], split["train_ids"], split["validation_ids"], split["validation_ids"])
        train = (training_reader or read_training)(args.expression, split["train_ids"], split["validation_ids"])
        fold_seed = int(np.random.SeedSequence([args.seed, int(digest(split_id)[:8], 16)]).generate_state(1)[0])
        subsets, stats = construct_brackets(train, args.genes_per_domain, args.trials,
                                           args.overlap_repeats, args.import_fraction, fold_seed)
        if args.include_random_reference:
            matches = [t for t in base["task_index"] if t["split_id"] == split_id and
                       next(f for f in base["feature_sets"] if f["id"] == t["feature_id"])["iteration"] == args.random_reference_iteration]
            if len(matches) != 1:
                raise ValueError("Expected exactly one existing random reference for this split/iteration")
            f = next(f for f in base["feature_sets"] if f["id"] == matches[0]["feature_id"])
            positions = {g: i for i, g in enumerate(train.columns)}
            a, b = [np.array([positions[g] for g in f[k]]) for k in ("genes_1", "genes_2")]
            if len(a) != args.genes_per_domain or len(b) != args.genes_per_domain:
                raise ValueError("Existing random reference feature counts differ from bracket design")
            z, valid = normalized_columns(train)
            shared = len(set(a) & set(b))
            subsets.insert(0, {"label": f"existing_random_iter{args.random_reference_iteration}",
                               "genes_1": f["genes_1"], "genes_2": f["genes_2"], "seed": None,
                               "n_genes_1": len(a), "n_genes_2": len(b), "shared_gene_count": shared,
                               "shared_fraction_domain1": shared/len(a), "shared_fraction_domain2": shared/len(b),
                               "reference_feature_id": f["id"], **correlation_stats(z, valid, a, b)})
        train_data_hash = hashlib.sha256(np.ascontiguousarray(train.to_numpy()).tobytes()).hexdigest()
        for iteration, record in enumerate(subsets):
            record.update(id=split_id+"_"+record["label"], cell=split["cell"], iteration=iteration,
                          construction_split_id=split_id, construction_ids_sha256=digest(split["train_ids"]),
                          construction_scope="training_only", construction_n_samples=len(train),
                          training_expression_sha256=train_data_hash)
            if "reference_feature_id" in record:
                record["feature_selection_provenance"] = "inherited random reference; only difficulty recomputed on training data"
            else:
                record["feature_selection_provenance"] = "new training-only construction"
            records.append(record)
            tasks.append({"id": record["id"], "split_id": split_id, "feature_id": record["id"]})
        splits.append(split)
        diagnostics.append({"split_id": split_id, **stats})
        print(f"Constructed {len(subsets)} feature sets for {split_id} from {len(train)} training samples", flush=True)
    after = args.expression.stat()
    if (after.st_size, after.st_mtime_ns) != (expression_record["bytes"], expression_record["mtime_ns"]):
        raise ValueError("Expression file changed during bracket construction")
    config = {"genes_per_domain": args.genes_per_domain, "trials": args.trials,
              "overlap_repeats": args.overlap_repeats, "import_fraction": args.import_fraction,
              "seed": args.seed, "random_reference_iteration": args.random_reference_iteration,
              "ranking": "sequential_mean_signed_correlation_excluding_diagonal",
              "ordering": "expression_column_order_for_new_arrays; original_order_for_existing_random_reference",
              "labeling": "disjoint pools ranked by achieved training cross-correlation; overlap measured not assumed easiest"}
    manifest = {"schema_version": 1, "scope": "engineering_smoke_brackets" if args.engineering_smoke else "training_only_gene_brackets",
                "expression": {**expression_record, "ordered_genes": train.columns.tolist(),
                               "sample_count": train.attrs["expression_sample_count"]},
                "splits": splits, "feature_sets": records, "task_index": tasks,
                "construction": config, "diagnostics": diagnostics,
                "parent_manifest_sha256": fingerprint(args.input_manifest)["sha256"],
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
                "policies": {"historical_splits_modified": False, "condition_disjoint_required": False,
                             "cross_cell_in_scope": False, "task_index_is_training_schedule": False,
                             "corrected_brackets_included": True, "engineering_smoke_only": args.engineering_smoke,
                             "heldout_expression_used_for_feature_construction": False}}
    manifest["content_sha256"] = digest(manifest)
    manifest["created_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["builder"] = fingerprint(Path(__file__))
    out = prepare_output(args.out)
    for r in records:
        for domain in (1, 2):
            np.save(out/(r["id"]+f"_genes_{domain}.npy"), np.asarray(r[f"genes_{domain}"]), allow_pickle=False)
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    summary = [{k: v for k, v in r.items() if k not in ("genes_1", "genes_2")} for r in records]
    pd.DataFrame(summary).to_csv(out/"bracket_summary.csv", index=False)
    banner = "ENGINEERING SMOKE ONLY — reduced feature counts, not manuscript inputs." if args.engineering_smoke else "Training-only bracket inputs constructed; no models trained."
    lines = ["# Fold-specific bracket construction", "", "**"+banner+"**", "",
             f"Splits: {len(splits)}. Feature sets: {len(records)}. Genes per domain: {args.genes_per_domain}.",
             "Validation expression was not used for gene selection, partition optimization, overlap draws, or difficulty labels.",
             "Existing sample assignments were preserved. New arrays are complete and contain unique genes.", "",
             "Difficulty is the mean signed cross-gene Pearson correlation over training samples. Identical shared-gene correlations are included, with an additional excluding-identical statistic saved.",
             "Overlap fractions are measured. A 30% import fraction is not a 30% final shared-gene fraction.",
             "Pool labels reflect achieved within-fold correlation rank; gene membership can differ across folds.",
             "No correlation threshold, guaranteed gap coverage, or optimal partition claim is inferred.",
             "The manifest is bound to these construction folds; it must not be reused on a different fold.", "",
             "See bracket_summary.csv for correlations and actual overlaps; manifest.json contains IDs, ordered features, input hashes, and configuration."]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-manifest", type=Path, required=True)
    p.add_argument("--expression", type=Path, required=True, help="Full all-gene CSV, sample IDs in first column")
    p.add_argument("--split-ids", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--genes-per-domain", type=int, default=489)
    p.add_argument("--trials", type=int, default=1000)
    p.add_argument("--overlap-repeats", type=int, default=5)
    p.add_argument("--import-fraction", type=float, default=.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--include-random-reference", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--random-reference-iteration", type=int, default=0)
    p.add_argument("--engineering-smoke", action="store_true")
    args = p.parse_args(argv)
    if args.seed < 0 or args.random_reference_iteration < 0:
        p.error("Seeds/iteration IDs must be nonnegative")
    return build(args)


if __name__ == "__main__":
    main()
