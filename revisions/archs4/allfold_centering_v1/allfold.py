"""Run full-cohort raw and centered ARCHS4 evaluation with fixed CV checkpoints."""
import argparse
import hashlib
from pathlib import Path
from time import monotonic
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

import archs4_centering as ac


def split_labels(prep, species, n):
    labels = np.full(n, -1, dtype=np.int8)
    for fold in range(10):
        train, val = [ac.load_array(prep / f"{species}_fold{fold}_{role}_idx.npy")
                      for role in ("train", "val")]
        both = np.concatenate((train, val))
        ac.check(train.ndim == val.ndim == 1 and np.issubdtype(both.dtype, np.integer)
                 and np.array_equal(np.sort(both), np.arange(n)), "Invalid fold partition")
        ac.check(len(val) > 0 and np.all(labels[val] == -1), "Empty or repeated validation assignment")
        labels[val] = fold
    ac.check(np.all(labels >= 0), "Unassigned validation rows")
    return labels


def training_means(matrix, labels, batch=256):
    sums = np.zeros((10, matrix.shape[1]), dtype=np.float64)
    direct = np.zeros(matrix.shape[1], dtype=np.float64)
    sizes = np.bincount(labels, minlength=10)
    for start in range(0, len(labels), batch):
        block = matrix[start:start+batch]
        assigned = labels[start:start+batch]
        ac.check(np.isfinite(block).all(), "Nonfinite pool expression")
        for fold in np.unique(assigned):
            sums[fold] += block[assigned == fold].sum(axis=0, dtype=np.float64)
        direct += block[assigned != 0].sum(axis=0, dtype=np.float64)
    means = (sums.sum(axis=0) - sums) / (len(labels) - sizes[:, None])
    np.testing.assert_allclose(means[0], direct / (len(labels)-sizes[0]), rtol=1e-10, atol=1e-10)
    return means


def prepare(args):
    prep = args.root / "preprocessed"
    for fold in range(10):
        for suffix in ("normal", "normal_m2h"):
            if not (args.root / "models" / f"fold_{fold}_{suffix}.pt").is_file():
                raise FileNotFoundError(f"Missing fold {fold} checkpoint {suffix}")
        for prefix in ("", "liver_"):
            for direction in ac.DIRECTIONS:
                for kind in ("", "_summary"):
                    path = args.root / "evaluation" / f"{prefix}orthologue_{direction}{kind}_fold{fold}.csv"
                    if not path.is_file():
                        raise FileNotFoundError(path)
    for species in ac.SPECIES:
        print(f"Preparing ten {species} training means", flush=True)
        matrix = ac.load_array(prep / f"{species}_X.npy")
        labels = split_labels(prep, species, len(matrix))
        np.save(args.run / f"{species}_means.npy", training_means(matrix, labels))


def axis_digest(ids):
    digest = hashlib.sha256()
    for gsm in ids:
        digest.update((str(gsm)+"\n").encode())
    return digest.hexdigest()


def evaluate(args):
    import torch

    ac.check(torch.cuda.is_available(), "CUDA unavailable")
    args.device, args.batch, args.limit, args.decoded_dir = "cuda", 128, 0, None
    args.archived_map = Path("reference/orthologue_gene_map.csv")
    means = {s: np.load(args.run / f"{s}_means.npy")[args.fold] for s in ac.SPECIES}
    gpu = torch.cuda.get_device_name(0)
    predict = None
    metrics = []
    for cohort in ("cv", "liver"):
        args.cohort = cohort
        args.out = args.run / f"fold{args.fold}" / cohort
        domains, archives, pairs, missing = ac.inputs(args)
        if missing:
            raise FileNotFoundError(missing)
        if predict is None:
            predict = ac.predictor(args, domains)
        start = monotonic()
        ac.score(args, domains, archives, pairs, predict=predict, training_means=means)
        elapsed = monotonic()-start
        data = pd.read_csv(args.out / "scores.csv")
        for dr, (source, _) in ac.DIRECTIONS.items():
            group = data[data.direction == dr]
            ids = domains[source]["queries"]
            ac.check(np.array_equal(group.sample_id.values, ids) and group.sample_id.is_unique,
                     f"Output membership mismatch for {dr}")
            raw, centered = group.pearson_raw, group.pearson_centered
            metrics.append(dict(fold=args.fold, cohort=cohort, direction=dr, n=len(group),
                                raw_valid=raw.count(), centered_valid=centered.count(),
                                raw_mean=raw.mean(), centered_mean=centered.mean(), centered_median=centered.median(),
                                max_raw_error=(raw.fillna(0)-group.archived_raw).abs().max(),
                                ordered_queries_sha256=axis_digest(ids), gpu=gpu,
                                both_directions_scoring_seconds=elapsed))
    pd.DataFrame(metrics).to_csv(args.run / f"fold{args.fold}" / "metrics.csv", index=False)


def collect(args):
    metrics = pd.concat([pd.read_csv(args.run / f"fold{f}/metrics.csv") for f in range(10)],ignore_index=True)
    ac.check(len(metrics) == 40 and len(metrics.drop_duplicates(["fold","cohort","direction"])) == 40,
             "Incomplete cohort metrics")
    expected = {("cv","h2m"):706103, ("cv","m2h"):644806,
                ("liver","h2m"):329540, ("liver","m2h"):666050}
    ac.check(metrics.groupby(["cohort","direction"]).n.sum().to_dict() == expected, "Unexpected totals")
    external = metrics[metrics.cohort == "liver"]
    ac.check(external.groupby("direction").ordered_queries_sha256.nunique().eq(1).all(),
             "Different external specimens across folds")
    temporary = args.run / "allfold_centering.partial"
    with ZipFile(temporary, "w", ZIP_DEFLATED) as z:
        z.writestr("fold_metrics.csv", metrics.to_csv(index=False))
        for fold in range(10):
            for cohort in ("cv","liver"):
                file = args.run / f"fold{fold}" / cohort / "scores.csv"
                z.write(file, f"fold{fold}/{cohort}_scores.csv")
    final = args.run / "allfold_centering.zip"
    temporary.replace(final)
    print(f"PASS. Return {final.resolve()}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare","evaluate","collect"))
    p.add_argument("--root", type=Path, default=Path("/home/meimetis/meimetis/FlowTransOP/archs4"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--fold", type=int, choices=range(10))
    args = p.parse_args()
    if args.stage == "evaluate" and args.fold is None:
        p.error("--fold required for evaluation")
    {"prepare":prepare,"evaluate":evaluate,"collect":collect}[args.stage](args)
