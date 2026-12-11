"""Rebuild Figure 5A,B from the native target gene axes and normal CV checkpoints."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from evaluation import load_legs


def mean_and_variance(values, weights=None):
    mean = np.average(values, axis=0, weights=weights)
    return mean, np.average((values - mean) ** 2, axis=0, weights=weights)


def load_cohorts(root):
    membership = pd.read_csv(HERE / "moment_membership.csv", dtype={"unit": str})
    cohorts = {}
    for species, members in membership.groupby("species"):
        prep = root / "preprocessed"
        genes = np.load(prep / f"{species}_genes.npy").astype(str)
        ids = pd.Index(np.load(prep / f"{species}_test_sample_ids.npy").astype(str))
        matrix = np.load(prep / f"{species}_test_X.npy", mmap_mode="r")
        # Some frozen reference rows belong to the ordinary split pool.
        pool_ids = pd.Index(np.load(prep / f"{species}_sample_ids.npy").astype(str))
        pool = np.load(prep / f"{species}_X.npy", mmap_mode="r")
        rows = np.empty((len(members), len(genes)), dtype=np.float32)
        positions = ids.get_indexer(members.gsm)
        external = positions >= 0
        rows[external] = matrix[positions[external]]
        remaining = pool_ids.get_indexer(members.gsm[~external])
        if (remaining < 0).any() or members.gsm.duplicated().any():
            raise ValueError(f"{species} frozen accession mismatch")
        rows[~external] = pool[remaining]
        ref = members.role_in_readout.eq("reference")
        test = rows[~ref]
        if len(test) != {"human": 424, "mouse": 712}[species]:
            raise ValueError(f"Unexpected {species} test membership")
        reference = members[ref]
        sizes = reference.groupby(["linked_group", "unit"]).gsm.transform("size")
        units = reference.groupby("linked_group").unit.transform("nunique")
        fixed = mean_and_variance(rows[ref].astype(float), 1 / (sizes * units))
        observed = mean_and_variance(test.astype(float))
        cohorts[species] = dict(genes=genes, test=test, observed_mean=observed[0],
                                observed_variance=observed[1], fixed_reference_mean=fixed[0],
                                fixed_reference_total=fixed[1])
    return cohorts


def predict_moments(data, models, device):
    import torch
    from evaluate_translation import flow_step_n
    encoder, decoder, outward, back, target_decoder = models
    sums = {}
    with torch.inference_mode():
        for start in range(0, len(data), 64):
            batch = torch.from_numpy(data[start:start+64]).to(device)
            latent = encoder(batch)
            translated = flow_step_n(outward, latent)
            for name, pair in [("direct", decoder(latent)), ("translation", target_decoder(translated)),
                               ("cycle", decoder(flow_step_n(back, translated)))]:
                mu, var = (tensor.cpu().numpy().astype(float) for tensor in pair)
                stats = np.stack([mu.sum(0), (mu ** 2).sum(0), var.sum(0)])
                sums[name] = sums.get(name, 0) + stats
    result = {}
    for name, total in sums.items():
        mu, square, conditional = total / len(data)
        between = np.maximum(0, square - mu ** 2)
        result[name] = dict(mean=mu, between=between, conditional=conditional, total=conditional+between)
    return result


def score(arrays, target, fold):
    rows = []
    for path in ("direct", "cycle", "translation", "fixed_reference"):
        for moment in ("mean", "conditional", "between", "total"):
            key = f"{path}_{moment}"
            if key not in arrays:
                continue
            y = arrays["observed_mean" if moment == "mean" else "observed_variance"].astype(float)
            p = arrays[key].astype(float)
            error = np.mean((y-p)**2)
            rows.append(dict(fold=fold, target=target, path=path, moment=moment, n_genes=len(y),
                             pearson=np.corrcoef(y, p)[0, 1], r2=1-error/y.var(), rmse=np.sqrt(error)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parents[1] / "archs4")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(10), required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cohorts = load_cohorts(args.root)
    legs = load_legs(args, cohorts)
    predicted = {s: predict_moments(d["test"], legs[s], args.device) for s, d in cohorts.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for target, source in [("human", "mouse"), ("mouse", "human")]:
        arrays = {k: v for k, v in cohorts[target].items() if k != "test"}
        for path in ("direct", "cycle", "translation"):
            outputs = predicted[source if path == "translation" else target][path]
            arrays.update({f"{path}_{k}": v for k, v in outputs.items()})
        np.savez_compressed(args.out / f"{target}_fold{args.fold}.npz", **arrays)
        rows.extend(score(arrays, target, args.fold))
    pd.DataFrame(rows).to_csv(args.out / f"scores_fold{args.fold}.csv", index=False)


if __name__ == "__main__":
    main()
