"""Score a frozen fold-0 mouse-to-human liver panel in historical expression coordinates."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

import archs4_centering as ac


def locate(frame, domains):
    """Match by accession and independently require membership in the intended fold role."""
    frame = frame.copy()
    frame["position"] = -1
    for (species, role), sub in frame.groupby(["species", "role"]):
        data = domains[species]
        if role == "fold0_val":
            allowed = data["val"]
            ids = data["ids"][allowed]
        elif role == "external_liver_related":
            ids = data["test_ids"]
            allowed = np.arange(len(ids))
        else:
            raise ValueError(f"Unexpected role {role}")
        loc = pd.Index(ids).get_indexer(sub.gsm)
        ac.check((loc >= 0).all(), f"Missing {species} {role} panel accession")
        frame.loc[sub.index, "position"] = allowed[loc]
    return frame


def centroids(ref, human):
    tissues = {}
    for tissue, panel in ref.groupby("tissue_hint"):
        study_means = []
        for study, group in panel.groupby("linked_group"):
            role, = group.role.unique()
            matrix = human["test" if role == "external_liver_related" else "matrix"]
            total = np.zeros(len(human["cols"]))
            units = group.groupby("unit")
            for _, observations in units:
                block = matrix[observations.position.to_numpy()][:, human["cols"]]
                total += block.mean(axis=0, dtype=np.float64)
            study_means.append(total / len(units))
        tissues[tissue] = np.mean(study_means, axis=0)
    return tissues


def tissue_rank(query, centers, human_mean):
    names = list(centers)
    delta = query.astype(np.float64) - human_mean
    refs = np.stack(list(centers.values())) - human_mean
    den = np.linalg.norm(delta, axis=1)[:, None] * np.linalg.norm(refs, axis=1)
    sim = np.divide(delta @ refs.T, den, out=np.full(den.shape, np.nan), where=den > 1e-12)
    liver = sim[:, [names.index("liver")]]
    greater = (sim > liver + 1e-8).sum(axis=1)
    ties = (np.abs(sim - liver) <= 1e-8).sum(axis=1)
    valid = np.isfinite(sim).all(axis=1)
    result = {f"cosine_{name.replace(' ', '_')}": sim[:, j] for j, name in enumerate(names)}
    result.update(liver_midrank=np.where(valid, 1 + greater + (ties-1)/2, np.nan),
                  liver_unique_first=np.where(valid, (greater == 0) & (ties == 1), np.nan),
                  liver_tied_first=np.where(valid, (greater == 0) & (ties > 1), np.nan))
    return result


def score(frame, domains, means, predict, archived, batch):
    refs = frame[frame.purpose.str.endswith("_reference")]
    centers = centroids(refs, domains["human"])
    ac.check(len(centers) == 7 and all(np.isfinite(v).all() for v in centers.values()), "Invalid reference panel")
    human = domains["human"]
    mouse = domains["mouse"]
    hm = means["human"][human["cols"]]
    mm = means["mouse"][mouse["cols"]]
    tables = []
    for (species, study), sub in frame[~frame.index.isin(refs.index)].groupby(["species", "linked_group"]):
        for start in range(0, len(sub), batch):
            part = sub.iloc[start:start+batch]
            pos = part.position.to_numpy()
            data = domains[species]["test"][pos]
            scores = part[["gsm", "unit", "purpose", "linked_group"]].reset_index(drop=True).copy()
            if species == "mouse":
                query = predict("m2h", pos, data)[:, human["cols"]]
                src = data[:, mouse["cols"]]
                fixed = np.broadcast_to(centers["liver"], query.shape)
                scores["archived_raw"] = archived[pos]
                for label, target in [("model", query), ("fixed", fixed)]:
                    scores[label+"_raw"] = ac.correlations(target, src)
                    scores[label+"_centered"] = ac.correlations(target-hm, src-mm)
                err = (scores.model_raw.fillna(0) - scores.archived_raw).abs()
                ac.check(err.max() <= ac.PARITY_ATOL, f"{study}: raw parity error {err.max()}")
                for metric in ("raw","centered"):
                    scores["delta_"+metric] = scores["model_"+metric] - scores["fixed_"+metric]
            else:
                query = data[:, human["cols"]]
            ac.check(np.isfinite(query).all() and np.isfinite(data).all(), "Nonfinite query data")
            tables.append(pd.concat([scores, pd.DataFrame(tissue_rank(query, centers, hm))], axis=1))
    return pd.concat(tables, ignore_index=True)


def main(args):
    import torch

    args.fold, args.cohort, args.device, args.decoded_dir = 0, "liver", "cuda", None
    ac.check(torch.cuda.is_available(), "CUDA unavailable")
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    full = pd.read_csv(args.panel, keep_default_na=False)
    frame = full[full.decision == "include"].copy()
    ac.check(frame.gsm.is_unique and frame.groupby("linked_group").purpose.nunique().max() == 1,
             "Ambiguous panel membership")
    domains, archives, _, missing = ac.inputs(args)
    if missing:
        raise FileNotFoundError(missing)
    frame = locate(frame, domains)
    args.out.mkdir(parents=True, exist_ok=False)
    means = {}
    for species in ac.SPECIES:
        print(f"Computing {species} fold-0 training mean", flush=True)
        means[species] = ac.train_mean(domains[species], 128)
    scores = score(frame, domains, means, ac.predictor(args, domains), archives["m2h"], 128)
    expected = frame[~frame.purpose.str.endswith("_reference")]
    ac.check(scores.gsm.is_unique and set(scores.gsm) == set(expected.gsm), "Incomplete scores")
    stats = scores.groupby(["purpose","linked_group"]).agg(
        n=("gsm","size"), valid_rank=("liver_midrank","count"), median_liver_rank=("liver_midrank","median"),
        unique_first_fraction=("liver_unique_first","mean"), tied_first_fraction=("liver_tied_first","mean"),
        valid_delta=("delta_centered","count"), model_centered=("model_centered","mean"),
        fixed_centered=("fixed_centered","mean"), paired_delta=("delta_centered","mean")).reset_index()
    files = {"per_specimen_metrics.csv": scores, "study_metrics.csv": stats}
    pending = args.out / "metrics.partial"
    with ZipFile(pending, "x", ZIP_DEFLATED) as z:
        for name, table in files.items():
            z.writestr(name, table.to_csv(index=False, na_rep="NA"))
    final = args.out / "fold0_liver_controls.zip"
    pending.rename(final)
    print(f"PASS: {len(scores)} query profiles. Return {final.resolve()}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archived-map", "panel", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    main(p.parse_args())
