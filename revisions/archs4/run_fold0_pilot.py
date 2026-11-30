"""Run the packaged fold-0 checkpoint pilot inside a Slurm allocation."""

import argparse
from argparse import Namespace
import csv
import json
from pathlib import Path
import platform
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import torch

import archs4_centering as ac


def inventory_metadata(root, destination):
    """Read small HDF5 schema entries for planning the subsequent tissue analysis."""
    rows = []
    for path in sorted(root.glob("*.h5")):
        try:
            import h5py
            with h5py.File(path, "r") as handle:
                for group in ("meta/samples", "meta/genes", "meta/info"):
                    if group not in handle:
                        rows.append((path.name, group, "", "", "group absent"))
                        continue
                    for key, dataset in handle[group].items():
                        rows.append((path.name, dataset.name, getattr(dataset, "shape", ""),
                                     str(getattr(dataset, "dtype", "")), ""))
        except (ImportError, OSError, ValueError) as exc:
            rows.append((path.name, "", "", "", str(exc)))
    with destination.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "metadata_path", "shape", "dtype", "note"])
        writer.writerows(rows or [("", "", "", "", f"No *.h5 files visible in {root}")])


def export_metrics(out, count):
    frames = [pd.read_csv(out / cohort / "scores.csv") for cohort in ("cv", "liver")]
    data = pd.concat(frames, ignore_index=True)
    rows = []
    for cohort in ("cv", "liver"):
        for direction in ac.DIRECTIONS:
            group = data[(data.cohort == cohort) & (data.direction == direction)]
            ac.check(len(group) == count and group.sample_id.nunique() == count,
                     f"Incomplete pilot output: {cohort} {direction}")
            raw = group.pearson_raw
            centered = group.pearson_centered
            delta = centered - raw
            rows.append(dict(fold=0, cohort=cohort, direction=direction, n_queries=len(group),
                             n_raw=raw.count(), n_centered=centered.count(), n_paired=delta.count(),
                             raw_mean=raw.mean(), centered_mean=centered.mean(),
                             centered_median=centered.median(), mean_paired_centered_minus_raw=delta.mean(),
                             max_abs_raw_archive_difference=(raw.fillna(0.0) - group.archived_raw).abs().max()))
    metrics = out / "pilot_metrics.csv"
    scores = out / "per_sample_metrics.csv"
    pd.DataFrame(rows).to_csv(metrics, index=False, na_rep="NA")
    data.to_csv(scores, index=False, na_rep="NA")
    temporary = out / "fold0_performance.partial"
    with ZipFile(temporary, "x", compression=ZIP_DEFLATED) as archive:
        for path in (metrics, scores):
            archive.write(path, path.name)
    temporary.rename(out / "fold0_performance.zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--archived-map", type=Path, required=True)
    cli = parser.parse_args()
    out = cli.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    ac.check(torch.cuda.is_available(), "CUDA unavailable in the allocated environment")
    device = torch.cuda.get_device_name(0)
    limit = 64
    print(f"Fold 0; GPU {device}; ARCHS4 root {cli.root.resolve()}", flush=True)
    inventory_metadata(cli.root, out / "h5_metadata_fields.csv")

    stages = {}
    cohorts = {}
    for cohort in ("cv", "liver"):
        start = monotonic()
        args = Namespace(root=cli.root, fold=0, cohort=cohort, out=out / cohort,
                         archived_map=cli.archived_map, decoded_dir=None, device="cuda", batch=128, limit=limit)
        domains, archives, pairs, missing = ac.inputs(args)
        if missing:
            raise FileNotFoundError("Missing pilot inputs:\n" + "\n".join(map(str, missing)))
        cohorts[cohort] = (args, domains, archives, pairs)
        stages[f"{cohort}_audit_seconds"] = monotonic() - start

    args, cv, _, _ = cohorts["cv"]
    start = monotonic()
    predict = ac.predictor(args, cv)
    torch.cuda.synchronize()
    stages["checkpoint_load_seconds"] = monotonic() - start
    means = {}
    for species in ac.SPECIES:
        # Both cohorts are audited against the same species matrix and exact training rows.
        print(f"Computing observed fold-0 training means for {species}", flush=True)
        start = monotonic()
        means[species] = ac.train_mean(cv[species], args.batch)
        stages[f"{species}_training_mean_seconds"] = monotonic() - start

    for cohort, (args, domains, archives, pairs) in cohorts.items():
        start = monotonic()
        ac.score(args, domains, archives, pairs, predict=predict, training_means=means)
        torch.cuda.synchronize()
        stages[f"{cohort}_scoring_and_provenance_seconds"] = monotonic() - start

    resources = dict(host=platform.node(), gpu=device, torch=str(torch.__version__), numpy=np.__version__,
                     cuda_runtime=torch.version.cuda, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                     peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(), elapsed_seconds=stages)
    (out / "runtime.json").write_text(json.dumps(resources, indent=2) + "\n", encoding="utf-8")
    export_metrics(out, limit)
    print(f"PASS: {4 * limit} sample scores. Return {out / 'fold0_performance.zip'}", flush=True)


if __name__ == "__main__":
    main()
