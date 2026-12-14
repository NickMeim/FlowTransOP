"""Collect freshly scored folds into the same table layout used by render_study.py."""
import argparse
from pathlib import Path
import shutil
from zipfile import ZipFile

import pandas as pd


def collect_l1000(runs, out):
    cross = runs / "cross_cell_revision"
    within = runs / "within_cell_final"
    groups = [
        (cross, "cross_cell", ["figure3a_banks.csv", "figure3b_banks.csv", "figure3d_revised_summary.csv",
                               "figure3d_revised_fold_scores.csv", "cross_cell_curve_summary.csv", "S1_banks.csv",
                               "S3_cross_cell_banks.csv", "S4_banks.csv", "cross_cell_bank_scores.csv",
                               "figure3d_direct_reference.csv", "figure3d_fold_provenance.csv", "figure3d_consensus_scores.csv"]),
        (within, "within_cell", ["cell_means.csv", "bank_size/cell_curves.csv",
                                 "sample_specificity/cell_sample_specificity.csv"]),
        (runs / "wave_a_review/timing", "timing", ["per_task.csv"]),
    ]
    for folder, dest, files in groups:
        for name in files:
            path = out / dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / name, path)
    for name in ("combined_directional_scores.csv", "sample_specificity/directional_sample_specificity.csv",
                 "bank_size/task_bank_summary.csv"):
        path = out / "within_cell" / (name + ".gz")
        pd.read_csv(within / name, low_memory=False).to_csv(path, index=False)
    (out / "feature_order").mkdir(exist_ok=True)
    shutil.copyfile(runs / "wave_a_review/paired_orders.csv", out / "feature_order/l1000.csv")


def collect_liver(args):
    liver = args.out / "liver"
    liver.mkdir(parents=True, exist_ok=True)
    (args.out / "archs4").mkdir(exist_ok=True)
    with ZipFile(args.tenfold) as z:
        for name in z.namelist():
            if Path(name).name != name or not name.endswith(".csv"):
                raise ValueError(f"Unexpected summary table {name}")
            (args.out / "archs4" / name).write_bytes(z.read(name))
        for name in ("species.csv", "tissue_equal_weight.csv"):
            (liver / name).write_bytes(z.read(name))
    with ZipFile(args.interventions) as z:
        for name in ("animal_scores.csv", "contrasts.csv", "historical_parity.csv"):
            (liver / name).write_bytes(z.read(name))
    if args.moments.is_dir():
        scores = pd.concat([pd.read_csv(args.moments / f"scores_fold{f}.csv") for f in range(10)])
    else:
        with ZipFile(args.moments) as z:
            scores = pd.read_csv(z.open("scores.csv"))
    keys = ["fold", "target", "path", "moment"]
    scores = scores[scores.moment.isin(["mean", "total"])][keys + ["pearson"]]
    if len(scores) != 160 or scores.duplicated(keys).any() or set(scores.fold) != set(range(10)):
        raise ValueError("Incomplete target-moment scores")
    if args.check_published:
        expected = pd.read_csv(Path(__file__).resolve().parents[1] / "results/source_data/liver/moments.csv")
        pd.testing.assert_frame_equal(scores.set_index(keys).sort_index(), expected.set_index(keys).sort_index(),
                                      atol=1e-5, rtol=0)
    scores.to_csv(liver / "moments.csv", index=False)
    with ZipFile(args.orders) as z:
        folder = args.out / "feature_order"
        folder.mkdir(exist_ok=True)
        (folder / "archs4.csv").write_bytes(z.read("paired_summary.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="study", required=True)
    l1000 = sub.add_parser("l1000")
    l1000.add_argument("--runs", type=Path, required=True)
    l1000.add_argument("--out", type=Path, required=True)
    liver = sub.add_parser("liver")
    for name in ("tenfold", "moments", "interventions", "orders", "out"):
        liver.add_argument("--" + name, type=Path, required=True)
    liver.add_argument("--check-published", action="store_true", help="Check all 160 correlations against the archived CV scores")
    args = parser.parse_args()
    if args.study == "l1000":
        collect_l1000(args.runs, args.out)
    else:
        collect_liver(args)
