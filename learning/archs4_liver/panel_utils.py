"""Frozen accession locations and target-tissue comparisons."""
import numpy as np
import pandas as pd

import archs4_centering as ac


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
