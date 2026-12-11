"""Freeze metadata-only mouse multi-organ controls and study-disjoint liver readouts."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

import allfold as base
import archs4_centering as ac

CC_STUDY = "GSE199702"
TISSUES = {"brain", "heart", "kidney", "lung", "skin", "liver"}
MOUSE_FIT = {"GSE45684", "GSE190939"}


def fixed_panel():
    frame = pd.read_csv(Path(__file__).with_name("panel.csv"), keep_default_na=False)
    return frame.loc[frame.decision == "include"].copy()


def specimen_sex(row):
    values = set(re.findall(r"(?:^|,)(?:sex|gender|genotyped sex):\s*(male|female)\b",
                            row.characteristics_ch1.lower()))
    if row.linked_group == "GSE266569":
        match = re.match(r"DO\d+_([FM])_", row.title)
        if match:
            values.add({"F":"female", "M":"male"}[match[1]])
    return values.pop() if len(values) == 1 else "unknown"


def prepare(args):
    panel = fixed_panel()
    atlas = pd.read_csv(Path(__file__).with_name("reference") / "atlas.csv", dtype={"unit": str})
    ac.check(len(atlas) > 0 and atlas.gsm.is_unique, "No usable multi-organ GSMs or duplicate IDs")
    ac.check(set(atlas.linked_group).isdisjoint(panel.linked_group), "Atlas overlaps frozen liver studies")
    prep = args.root / "preprocessed"
    ids = pd.Index(ac.load_array(prep / "mouse_sample_ids.npy"))
    external = pd.Index(ac.load_array(prep / "mouse_test_sample_ids.npy"))
    pooled = atlas.role.ne("external_liver_related")
    atlas["position"] = -1
    atlas["validation_fold"] = -1
    atlas.loc[pooled, "position"] = ids.get_indexer(atlas.loc[pooled,"gsm"])
    atlas.loc[~pooled, "position"] = external.get_indexer(atlas.loc[~pooled,"gsm"])
    ac.check(atlas.position.ge(0).all(), "Atlas accession absent from expected matrix")
    ac.check(not atlas.loc[~pooled,"gsm"].isin(ids).any(), "External atlas accession also present in training pool")
    labels = base.split_labels(prep, "mouse", len(ids))
    atlas.loc[pooled,"validation_fold"] = labels[atlas.loc[pooled,"position"]]
    atlas.to_csv(args.run/"atlas.csv", index=False)
    coverage = []
    for f in range(10):
        sub = atlas[atlas.validation_fold.isin([-1,f])]
        for tissue in sorted(TISSUES):
            eligible = sub[sub.tissue_hint.eq(tissue)]
            external_n = int(eligible.validation_fold.eq(-1).sum())
            coverage.append(dict(fold=f, tissue=tissue, n_external=external_n, n_cv=len(eligible)-external_n,
                                 n_total=len(eligible), n_linked_studies=eligible.linked_group.nunique()))
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(args.run/"atlas_coverage.csv", index=False)
    print(coverage.pivot(index="fold", columns="tissue", values="n_total").to_string(), flush=True)
    counts_by_unit = pd.crosstab(atlas.loc[atlas.series.eq(CC_STUDY), "unit"],
                                 atlas.loc[atlas.series.eq(CC_STUDY), "tissue_hint"])
    ac.check(set(counts_by_unit.columns) == {"heart", "kidney", "liver"}
             and len(counts_by_unit) == 116 and counts_by_unit.eq(1).all().all(),
             f"{CC_STUDY}: expected one heart, kidney and liver per strain/sex unit; see atlas.csv")
    exposure = pd.read_csv(Path(__file__).with_name("reference") / "study_overlap.csv")
    exposure.to_csv(args.run / "study_overlap.csv", index=False)
    print(atlas.groupby(["series","tissue_hint"]).size(), flush=True)
    base.prepare(args)


def unit_vectors(group, data):
    vectors, sexes = [], []
    for _, obs in group.groupby("unit"):
        x = data["test"][obs.position.to_numpy()][:,data["cols"]]
        vectors.append(x.mean(axis=0,dtype=np.float64))
        sex, = obs.sex.unique()
        sexes.append(sex)
    return np.stack(vectors), np.array(sexes)


def readouts(panel, domains):
    """Equal-weight study centroids in a common matched-gene coordinate system."""
    anchors = {}
    sex_weights = None
    for species in ac.SPECIES:
        fit = panel[panel.purpose == "human_liver_reference"] if species == "human" else panel[panel.linked_group.isin(MOUSE_FIT)]
        study_vectors = []
        for study, group in fit.groupby("linked_group"):
            x, sexes = unit_vectors(group, domains[species])
            study_vectors.append(x.mean(axis=0))
            if study == "GSE179250":
                ac.check(set(sexes) == {"female","male"}, "Missing human sex reference labels")
                sex_weights = x[sexes=="male"].mean(axis=0)-x[sexes=="female"].mean(axis=0)
        ac.check(len(study_vectors)==2, "Expected two species-fit studies per species")
        anchors[species] = np.mean(study_vectors, axis=0)
    axis = anchors["mouse"] - anchors["human"]
    ac.check(np.linalg.norm(axis)>0 and sex_weights is not None and np.linalg.norm(sex_weights)>0,
             "Degenerate species or sex reference")
    return anchors, axis / np.dot(axis,axis), sex_weights/np.linalg.norm(sex_weights)
