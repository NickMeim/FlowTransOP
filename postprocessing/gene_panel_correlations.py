"""Rebuild S6 plotting data from the five archived landmark partitions per cell."""
import argparse
from pathlib import Path
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--expression", type=Path, default=root / "preprocessing/preprocessed_data/CellPairs/drug_landmarks.csv")
    parser.add_argument("--splits", type=Path, default=root / "preprocessing/preprocessed_data/SameCellimputationModel")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.expression, index_col=0)
    cells = sorted(p.name for p in args.splits.iterdir() if (p / "train_0.csv").is_file())
    if len(cells) != 16 or not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError("Expected 16 cell lines and unique expression axes")
    args.out.mkdir(parents=True, exist_ok=True)
    tables = []
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work)
        for cell in cells:
            mask = np.zeros((frame.shape[1], frame.shape[1]), dtype=bool)
            for repeat in range(5):
                panel = np.load(args.splits / f"genes_1{cell}_iter{repeat}.npy", allow_pickle=True)
                inside = frame.columns.isin(panel)
                if inside.sum() != len(panel):
                    raise ValueError(f"{cell} partition differs from the expression axis")
                mask |= inside[:, None] & ~inside[None, :]
            # A given ordered pair has the same correlation in every repeat of a fold.
            # The original S6 aggregation averaged repeats within ordered gene pair and fold.
            for split in ("train", "val"):
                with (temp / "r.bin").open("wb") as file:
                    for fold in range(5):
                        ids = pd.read_csv(args.splits / cell / f"{split}_{fold}.csv")["sig_id"]
                        corr = np.corrcoef(frame.loc[ids].to_numpy(), rowvar=False)[mask]
                        corr[np.isfinite(corr)].astype("<f8").tofile(file)
                subprocess.run([os.environ.get("RSCRIPT", "Rscript"), str(Path(__file__).with_name("violin_summary.R")),
                                str(temp / "r.bin"), str(temp / "density.csv")], check=True)
                tables.append(pd.read_csv(temp / "density.csv").assign(cell=cell, split=split))
    pd.concat(tables, ignore_index=True).to_csv(args.out / "gene_panel_correlations.csv", index=False)


if __name__ == "__main__":
    main()
