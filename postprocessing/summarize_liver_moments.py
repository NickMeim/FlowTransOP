"""Summarize gene-wise target means and translation variance for each validation fold."""
import argparse
from contextlib import contextmanager, ExitStack
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


@contextmanager
def input_files(path):
    if path.is_dir():
        yield lambda name: path / name
    else:
        with ZipFile(path) as archive:
            yield lambda name: BytesIO(archive.read(name))


def correlation(left, right):
    if np.ptp(left) == 0 or np.ptp(right) == 0:
        return np.nan
    return np.corrcoef(left, right)[0, 1]


def summarize(moments, training, out):
    centered, fractions = [], []
    with ExitStack() as stack:
        values = stack.enter_context(input_files(moments))
        axes = stack.enter_context(input_files(training))
        for target in ("human", "mouse"):
            genes = np.load(axes(f"{target}_genes.npy")).astype(str)
            means = np.load(axes(f"{target}_means.npy"))
            if means.shape != (10, len(genes)) or not np.isfinite(means).all():
                raise ValueError(f"{target}: invalid training means")
            for fold in range(10):
                with np.load(values(f"{target}_fold{fold}.npz")) as data:
                    np.testing.assert_array_equal(genes, data["genes"].astype(str))
                    observed = data["observed_mean"].astype(float)
                    liver = data["fixed_reference_mean"].astype(float)
                    variance = {key: data[key].sum(dtype=float) for key in
                                ("translation_between", "translation_total", "observed_variance")}
                    fractions.append(dict(target=target, fold=fold,
                                          between_fraction=variance["translation_between"] / variance["translation_total"],
                                          predicted_to_observed=variance["translation_total"] / variance["observed_variance"]))
                    for path in ("direct", "cycle", "translation", "fixed_reference"):
                        pred = data[f"{path}_mean"].astype(float)
                        for center, value in (("raw", 0), ("target_liver", liver),
                                              ("target_species_training", means[fold])):
                            centered.append(dict(target=target, fold=fold, prediction=path, center=center,
                                                 r_to_observed=correlation(pred-value, observed-value),
                                                 rmse_to_observed=np.sqrt(np.mean((pred-observed)**2)),
                                                 r_to_fixed_liver=correlation(pred-value, liver-value)))
    out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(centered).to_csv(out / "liver_gene_mean_comparisons.csv", index=False)
    pd.DataFrame(fractions).to_csv(out / "variance_decomposition.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("moments", "training", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    summarize(args.moments, args.training, args.out)
