"""Replicate frozen tissue controls on folds 0 and 5 and rank reconstructed human liver."""
import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

import archs4_centering as ac
import score as controls


def locate_frozen(panel, domains, fold):
    frame = panel.copy()
    frame["position"] = -1
    frame["in_model_training"] = False
    for (species, role), sub in frame.groupby(["species", "role"]):
        data = domains[species]
        if role == "fold0_val":
            ids = data["ids"]
        elif role == "external_liver_related":
            ids = data["test_ids"]
        else:
            raise ValueError(f"Unknown frozen role {role}")
        positions = pd.Index(ids).get_indexer(sub.gsm)
        ac.check((positions >= 0).all(), f"Fold {fold}: missing frozen accession")
        frame.loc[sub.index, "position"] = positions
        if role == "fold0_val":
            if fold == 0:
                ac.check(np.isin(positions, data["val"]).all(), "Fold-0 validation mismatch")
            frame.loc[sub.index, "in_model_training"] = np.isin(positions, data["train"])
    return frame


def study_training_counts(panel, audit, links):
    # Read the large annotation CSVs once. Retain only pooled GSMs linked to panel studies.
    with links.open(newline="") as stream:
        groups = set(panel.linked_group)
        relevant = {r["gse"]: r["linked_group"] for r in csv.DictReader(stream)
                    if r["linked_group"] in groups}
    ac.check(set(relevant.values()) == groups, "Missing linked study in candidate map")
    pool = {}
    for species in ac.SPECIES:
        pool[species] = {}
        with gzip.open(audit / f"{species}_specimens.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            for r in csv.DictReader(stream):
                if r["role"] not in {"fold0_train", "fold0_val"}:
                    continue
                groups_found = {relevant[g] for g in r["gse_ids"].split("|") if g in relevant}
                if groups_found:
                    group, = groups_found
                    pool[species][r["gsm"]] = group
    return pool


def overlaps(frame, domains, study_pool):
    summary = frame.groupby(["purpose","linked_group","tissue_hint"]).agg(
        included_accessions=("gsm","size"), accessions_in_model_training=("in_model_training","sum")
    ).reset_index()
    for species, mapping in study_pool.items():
        data = domains[species]
        train = set(data["ids"][data["train"]])
        counts = Counter(g for gsm,g in mapping.items() if gsm in train)
        summary[f"{species}_training_accessions_in_linked_group"] = summary.linked_group.map(counts).fillna(0)
    return summary


def human_autoencoder(args, domains):
    import torch
    import evaluate_translation as et

    ck = torch.load(args.root / "models" / f"fold_{args.fold}_normal.pt",
                    map_location="cpu", weights_only=False)
    h, _, decoder, _, _ = et.build_models(ck["args"], *(len(domains[s]["genes"]) for s in ac.SPECIES), "cpu")
    h.load_state_dict(ck["encoder_human"])
    decoder.load_state_dict(ck["decoder_human"])
    h.eval().to(args.device)
    decoder.eval().to(args.device)

    @torch.inference_mode()
    def reconstruct(x):
        mu, _ = decoder(h(torch.from_numpy(x).to(device=args.device, dtype=torch.float32)))
        return mu.cpu().numpy()
    return reconstruct


def home_scores(frame, human, mean, centers, reconstruct):
    rows = frame[frame.purpose == "real_human_liver_control"]
    tables = []
    for i in range(0, len(rows), 128):
        part = rows.iloc[i:i+128]
        x = human["test"][part.position.to_numpy()]
        observed = x[:, human["cols"]]
        decoded = reconstruct(x)[:, human["cols"]]
        ac.check(np.isfinite(decoded).all(), "Nonfinite human reconstruction")
        rec = part[["gsm","linked_group"]].reset_index(drop=True).copy()
        rec["reconstruction_centered_r"] = ac.correlations(observed-mean, decoded-mean)
        tables.append(pd.concat([rec, pd.DataFrame(controls.tissue_rank(decoded, centers, mean))], axis=1))
    return pd.concat(tables, ignore_index=True)


def check_returned(scores, prior):
    with ZipFile(prior) as z:
        old = pd.read_csv(z.open("per_specimen_metrics.csv")).set_index("gsm").sort_index()
    current = scores.set_index("gsm").sort_index()
    ac.check(old.index.equals(current.index), "Fold-0 query membership changed")
    for col in old.select_dtypes(include=np.number):
        discrepancy = np.abs(current[col] - old[col])
        ac.check(current[col].isna().equals(old[col].isna()) and discrepancy.max() <= ac.PARITY_ATOL,
                 f"Fold-0 replication mismatch: {col}")


def main(args):
    import torch

    args.cohort, args.device, args.decoded_dir = "liver", "cuda", None
    ac.check(torch.cuda.is_available(), "CUDA unavailable")
    panel = pd.read_csv("panel.csv", keep_default_na=False)
    panel = panel[panel.decision == "include"]
    pool = study_training_counts(panel, args.audit, args.links)
    args.out.mkdir(exist_ok=False, parents=True)
    results, ae, exposure = [], [], []
    for fold in (0, 5):
        args.fold = fold
        print(f"Scoring fold {fold} on {torch.cuda.get_device_name(0)}", flush=True)
        domains, archives, _, missing = ac.inputs(args)
        if missing:
            raise FileNotFoundError(missing)
        frame = locate_frozen(panel, domains, fold)
        exposure.append(overlaps(frame, domains, pool).assign(fold=fold))
        means = {s: ac.train_mean(domains[s], 128) for s in ac.SPECIES}
        scores = controls.score(frame, domains, means, ac.predictor(args, domains), archives["m2h"], 128)
        if fold == 0:
            check_returned(scores, Path("fold0_liver_controls.zip"))
        expected = set(frame.loc[~frame.purpose.str.endswith("_reference"), "gsm"])
        ac.check(scores.gsm.is_unique and set(scores.gsm) == expected, "Incomplete liver scores")
        results.append(scores.assign(fold=fold))
        refs = frame[frame.purpose.str.endswith("_reference")]
        human = domains["human"]
        centers = controls.centroids(refs, human)
        home = home_scores(frame, human, means["human"][human["cols"]], centers, human_autoencoder(args, domains))
        ac.check(home.gsm.is_unique and set(home.gsm) == set(frame.loc[frame.purpose == "real_human_liver_control","gsm"]),
                 "Incomplete human reconstruction scores")
        ae.append(home.assign(fold=fold))
    pending = args.out / "metrics.partial"
    with ZipFile(pending, "x", ZIP_DEFLATED) as z:
        for name, tables in [("control_scores", results), ("human_reconstruction", ae), ("training_overlap", exposure)]:
            z.writestr(name+".csv", pd.concat(tables).to_csv(index=False, na_rep="NA"))
    final = args.out / "liver_replication.zip"
    pending.rename(final)
    print(f"PASS. Return {final.resolve()}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archived-map", "audit", "links", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    main(p.parse_args())
