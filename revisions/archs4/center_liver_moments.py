"""Compare saved target liver means on raw, liver-centered and training-centered scales."""
import argparse
import csv
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def corr(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def rows(moments, training):
    for species in ("human", "mouse"):
        if training:
            with ZipFile(training) as z:
                genes, means = [np.load(BytesIO(z.read(f"{species}_{name}.npy")), allow_pickle=False)
                                for name in ("genes", "means")]
            if means.shape != (10, len(genes)) or not np.isfinite(means).all():
                raise ValueError(f"{species}: invalid training means")
        for fold in range(10):
            with np.load(BytesIO(moments.read(f"{species}_fold{fold}.npz"))) as data:
                observed = data["observed_mean"].astype(float)
                liver = data["fixed_reference_mean"].astype(float)
                centers = {"raw": 0.0, "target_liver": liver}
                if training:
                    np.testing.assert_array_equal(genes.astype(str), data["genes"].astype(str))
                    centers["target_species_training"] = means[fold]
                for path in ("direct", "cycle", "translation", "fixed_reference"):
                    pred = data[f"{path}_mean"].astype(float)
                    for center, value in centers.items():
                        yield (species, fold, path, center, corr(pred-value, observed-value),
                               np.sqrt(np.mean((pred-observed)**2)), corr(pred-value, liver-value))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, help="ZIP with native gene axes and ten training means per species")
    parser.add_argument("--output", type=Path, default=root / "tenfold_results/liver_gene_mean_comparisons.csv")
    args = parser.parse_args()
    with ZipFile(root / "target_moments.zip") as moments:
        results = list(rows(moments, args.training))
    with args.output.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("target", "fold", "prediction", "center", "r_to_observed", "rmse_to_observed",
                         "r_to_fixed_liver"))
        writer.writerows(results)
