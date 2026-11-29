#!/usr/bin/env python3
"""Create the intended mixed gene subsets without replacing historical inputs.

The original generator constructed genes_1/genes_2 but saved only g1/g2.
This version preserves that sampling design, saves the complete mixed arrays,
and records their actual overlap. ratio_selected controls the fraction imported
from the opposite original set; it is not the final shared-gene fraction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE / "../preprocessing/preprocessed_data/SameCellimputationModel/bracketed_difficulty"


def validate_genes(genes, label):
    genes = np.asarray(genes).astype(str)
    if genes.ndim != 1 or not len(genes) or len(set(genes)) != len(genes):
        raise ValueError(f"{label} must be a nonempty one-dimensional list of unique genes.")
    return genes


def make_mixed_subsets(original1, original2, ratio_selected, seed):
    original1 = validate_genes(original1, "Original domain 1")
    original2 = validate_genes(original2, "Original domain 2")
    if set(original1) & set(original2):
        raise ValueError("The original best-bracket gene sets must be disjoint.")
    if not 0 < ratio_selected < 1:
        raise ValueError("ratio_selected must be strictly between zero and one.")
    n1, n2 = int(len(original1) * ratio_selected), int(len(original2) * ratio_selected)
    if not 0 < n2 < len(original1) or not 0 < n1 < len(original2):
        raise ValueError("The ratio and gene-set sizes must leave imported and retained genes in each domain.")
    rng = np.random.default_rng(seed)
    retained1 = rng.choice(original1, len(original1) - n2, replace=False)
    retained2 = rng.choice(original2, len(original2) - n1, replace=False)
    g1 = rng.choice(original1, n1, replace=False)
    g2 = rng.choice(original2, n2, replace=False)
    genes1 = np.union1d(retained1, g2)
    genes2 = np.union1d(retained2, g1)
    if len(genes1) != len(original1) or len(genes2) != len(original2):
        raise AssertionError("Mixed sets changed the original feature counts.")
    if not len(np.intersect1d(genes1, genes2)):
        raise ValueError("This random draw produced no overlap; choose a different seed.")
    return genes1, genes2


def subset_record(root, path1, path2, label, iteration, genes1, genes2, seed=None):
    shared = np.intersect1d(genes1, genes2)
    return {"iteration": iteration, "label": label,
            "genes_1": path1.relative_to(root).as_posix(),
            "genes_2": path2.relative_to(root).as_posix(),
            "n_genes_1": len(genes1), "n_genes_2": len(genes2),
            "n_shared": len(shared), "shared_fraction_domain1": len(shared) / len(genes1),
            "shared_fraction_domain2": len(shared) / len(genes2),
            "shared_genes": shared.tolist(), "seed": seed}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, default=DEFAULT_ROOT,
                        help="Read existing best/second/third/fourth bracket files here.")
    parser.add_argument("--output_dir", type=Path,
                        help="Defaults to a new sibling directory named bracketed_difficulty_fixed.")
    parser.add_argument("--random_iterations", type=int, default=5)
    parser.add_argument("--ratio_selected", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow replacing generated files, but never the original input directory.")
    args = parser.parse_args(argv)
    args.data_root = args.data_root.resolve()
    args.output_dir = (args.output_dir or args.data_root.with_name(args.data_root.name + "_fixed")).resolve()
    if args.output_dir == args.data_root or args.data_root in args.output_dir.parents:
        parser.error("--output_dir must be outside the historical input directory.")
    if args.random_iterations < 1 or not 0 < args.ratio_selected < 1 or args.seed < 0:
        parser.error("Use a positive iteration count, 0 < ratio_selected < 1, and a nonnegative seed.")
    return args


def main():
    args = parse_args()
    root = args.output_dir
    original = {}
    for label in ("best", "second_best", "third_best", "fourth_best"):
        for domain in (1, 2):
            name = f"{label}_genes_{domain}.npy"
            original[name] = validate_genes(np.load(args.data_root / name, allow_pickle=True), name)
    planned = []
    records = []
    for iteration in range(args.random_iterations):
        seed = int(np.random.SeedSequence([args.seed, iteration]).generate_state(1)[0])
        genes1, genes2 = make_mixed_subsets(original["best_genes_1.npy"], original["best_genes_2.npy"],
                                          args.ratio_selected, seed)
        path1 = root / "best_plus_same_features" / f"high_correlation_set_1_iter{iteration}.npy"
        path2 = root / "best_plus_same_features" / f"high_correlation_set_2_iter{iteration}.npy"
        planned.extend([(path1, genes1), (path2, genes2)])
        records.append(subset_record(root, path1, path2, f"mixed_overlap_{iteration}", iteration,
                                     genes1, genes2, seed))
    for offset, label in enumerate(("best", "second_best", "third_best", "fourth_best")):
        path1, path2 = root / f"{label}_genes_1.npy", root / f"{label}_genes_2.npy"
        genes1, genes2 = original[path1.name], original[path2.name]
        planned.extend([(path1, genes1), (path2, genes2)])
        records.append(subset_record(root, path1, path2, label, args.random_iterations + offset,
                                     genes1, genes2))
    output_paths = [path for path, _ in planned] + [root / "gene_subsets_manifest.json", root / "gene_subset_summary.csv"]
    existing = [path for path in output_paths if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"Generated outputs already exist; choose a new directory or --overwrite: {existing[0]}")
    for path, genes in planned:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, genes)
    manifest = {"source_directory": str(args.data_root), "seed": args.seed,
                "ratio_selected": args.ratio_selected,
                "design": "Original sampling design with complete mixed arrays saved; actual overlap is measured.",
                "subsets": records}
    (root / "gene_subsets_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pd.DataFrame([{key: value for key, value in record.items() if key != "shared_genes"}
                  for record in records]).to_csv(root / "gene_subset_summary.csv", index=False)
    for record in records:
        print(f"{record['label']}: {record['n_genes_1']}/{record['n_genes_2']} genes; "
              f"{record['n_shared']} shared ({record['shared_fraction_domain1']:.1%} of domain 1)")
    print(f"Wrote new subsets and manifest to {root}")
    print("Recompute difficulty correlations and retrain before using these as corrected benchmark results.")


if __name__ == "__main__":
    main()
