"""Freeze metadata-only mouse multi-organ controls and study-disjoint liver readouts."""
import csv
import gzip
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

import allfold as base
import archs4_centering as ac
from replicate import study_training_counts

PROJECT = Path("/orcd/pool/005/meimetis/FlowTransOP")
AUDIT = PROJECT / "archs4_reference_metadata_v1/runs/job_31075480_attempt_0"
LINKS = PROJECT / "archs4_reference_candidates_v2.FVPWXJ/archs4_reference_candidates_v2/runs/job_31174337_attempt_0/linked_series.csv"
ATLASES = {"GSE132040", "GSE225576"}
CC_STUDY = "GSE199702"
TISSUES = {"brain", "heart", "kidney", "lung", "skin", "liver"}
MOUSE_FIT = {"GSE45684", "GSE190939"}


def fixed_panel():
    frame = pd.read_csv("panel.csv", keep_default_na=False)
    return frame.loc[frame.decision == "include"].copy()


def specimen_sex(row):
    values = set(re.findall(r"(?:^|,)(?:sex|gender|genotyped sex):\s*(male|female)\b",
                            row.characteristics_ch1.lower()))
    if row.linked_group == "GSE266569":
        match = re.match(r"DO\d+_([FM])_", row.title)
        if match:
            values.add({"F":"female", "M":"male"}[match[1]])
    return values.pop() if len(values) == 1 else "unknown"


def atlas_rows(audit, links):
    memberships = links.set_index("gse").linked_group.to_dict()
    fixed = pd.read_csv(Path(__file__).with_name("gse199702_external.csv")).set_index("gsm", verify_integrity=True)
    remaining = set(fixed.index)
    records = []
    with gzip.open(audit / "mouse_specimens.csv.gz", "rt", encoding="utf-8", newline="") as src:
        for r in csv.DictReader(src):
            gsm = r["gsm"]
            if gsm in fixed.index:
                organ, unit = fixed.loc[gsm, ["tissue_hint", "unit"]]
                ac.check(gsm in remaining and CC_STUDY in r["gse_ids"].split("|")
                         and r["role"] == "external_liver_related" and r["culture_term_flag"] == "False"
                         and r["tissue_hint"] == organ and r["source_name_ch1"].strip().lower() == organ + " tissue"
                         and r["title"].strip().casefold() == f"{organ} {unit}".casefold(),
                         f"{CC_STUDY}: accession, organ, unit or external role differs from frozen metadata for {gsm}")
                remaining.remove(gsm)
                records.append(dict(gsm=gsm, linked_group=memberships[CC_STUDY], series=CC_STUDY,
                                    tissue_hint=organ, role=r["role"], unit=unit,
                                    source_name=r["source_name_ch1"], title=r["title"],
                                    characteristics=r["characteristics_ch1"]))
                continue
            matches = ATLASES.intersection(r["gse_ids"].split("|"))
            if not matches or r["culture_term_flag"] != "False":
                continue
            study, = matches
            # Submitted source names are organ names, optionally followed by an animal number.
            match = re.fullmatch(r"([a-z]+)(?:[_ -](\d+))?", r["source_name_ch1"].strip().lower())
            if not match or match[1] not in TISSUES:
                continue
            tissue = match[1]
            if r["tissue_hint"] not in (tissue, "unresolved"):
                continue
            records.append(dict(gsm=r["gsm"], linked_group=memberships[study], series=study,
                                tissue_hint=tissue, role=r["role"], unit=match[2] or r["gsm"],
                                source_name=r["source_name_ch1"], title=r["title"],
                                characteristics=r["characteristics_ch1"]))
    ac.check(not remaining, f"{CC_STUDY}: missing {len(remaining)} frozen accessions, e.g. {sorted(remaining)[:5]}")
    return pd.DataFrame(records)


def prepare(args):
    audit = Path(os.environ.get("AUDIT_DIR", AUDIT))
    linkfile = Path(os.environ.get("LINKED_SERIES", LINKS))
    panel = fixed_panel()
    links = pd.read_csv(linkfile)
    atlas = atlas_rows(audit, links)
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
    groups = pd.concat([panel.linked_group, atlas.linked_group]).drop_duplicates().to_frame()
    mapping = study_training_counts(groups, audit, linkfile)
    counts = []
    for species in ac.SPECIES:
        poolids = pd.Index(ac.load_array(prep / f"{species}_sample_ids.npy"))
        fold = base.split_labels(prep, species, len(poolids))
        meta = pd.Series(mapping[species], dtype=str).rename("linked_group").to_frame()
        positions = poolids.get_indexer(meta.index)
        ac.check((positions >= 0).all(), "Audit and pool IDs disagree")
        for f in range(10):
            freq = meta.loc[fold[positions] != f, "linked_group"].value_counts()
            for group in groups.linked_group:
                counts.append((species,f,group,int(freq.get(group,0))))
    pd.DataFrame(counts, columns=["training_species","fold","linked_group","training_accessions"]).to_csv(
        args.run/"study_overlap.csv", index=False)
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
