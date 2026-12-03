"""Freeze the fold-0 liver control panel using the returned annotation CSVs only."""
import argparse
import re
from zipfile import ZipFile

import pandas as pd


def curate(row):
    title = row.title
    attrs = dict(re.findall(r"(?:^|,)([^,:]+):\s*([^,]*)", row.characteristics_ch1))
    study = row.linked_group
    # Return eligibility, the grouping key, and the criterion used for this study.
    if study == "GSE128072":
        return "_RNA-Seq " in title, attrs["individual"], "Penn liver RNA-seq, mean within individual"
    if study == "GSE45684":
        animal = attrs["sample id"]
        return bool(re.fullmatch(r"[FM]\d+", animal)) and title.startswith(animal + "_"), animal, "Diversity Outbred mouse with matching title and animal ID"
    if study == "GSE192959":
        return attrs.get("biopsy") == "1st biopsy" and title.startswith("HUnafld"), title.split("_")[0], "HU first liver biopsy"
    if study == "GSE146508":
        return "_RNA_Liver_" in title and "_biorep" in title, title, "liver RNA biological replicate"
    if study == "GSE266569":
        return "_Liver_" in title, title.split("_")[0], "DO mouse identifier"
    if study in {"GSE179250", "GSE190939", "GSE162694", "GSE276114", "GSE45159"}:
        return True, title, "whole tissue, submitted specimen title"
    if study == "GSE95640":
        return attrs["time"].startswith("CID1 "), title, "baseline adipose"
    if study == "GSE80655":
        return attrs["clinical diagnosis"] == "Control", title.split("_")[0], "control brain, subject prefix"
    if study == "GSE64810":
        return attrs["diagnosis"] == "Neurologically normal", title, "neurologically normal brain"
    if study == "GSE180440":
        return attrs["tissue"] == "Normal colon", title.split(": ")[-1], "normal colon"
    if study == "GSE304649":
        return attrs["disease"] == "NIBD", title, "non-IBD colon"
    if study in {"GSE174330", "GSE57148"}:
        return attrs["disease state"] == "Normal", title, "histologically annotated normal lung"
    if study == "GSE209880":
        return attrs["timepoint"] == "w0pre", title.split("_")[2], "pre-exercise muscle"
    if study == "GSE249921":
        return attrs["training time_point"] == "rest", title.split("-")[0], "resting muscle"
    if study == "GSE193309":
        return attrs["skin type"] == "HC", attrs["subject_id"], "control skin"
    if study == "GSE218810":
        return attrs["condition"] == "Unexposed", attrs["individual"], "unexposed skin"
    return False, title, "outside two selected comparator studies per tissue"


def main(args):
    with ZipFile(args.review) as z:
        d = pd.read_csv(z.open("specimen_review.csv"), keep_default_na=False)
        groups = pd.read_csv(z.open("selected_groups.csv"), keep_default_na=False)
    assert d.gsm.is_unique and groups.linked_group.is_unique
    for g in groups.itertuples():
        rows = d[d.linked_group == g.linked_group]
        assert len(rows) == g.specimens
        for col in ["species", "purpose", "role", "tissue_hint", "species_with_training_in_linked_group"]:
            assert set(rows[col]) == {getattr(g, col)}
    assert len(d) == groups.specimens.sum()
    d[["eligible", "unit", "criterion"]] = [curate(r) for r in d.itertuples()]
    d["decision"] = "excluded by metadata criterion"
    eligible = d[d.eligible].copy()
    assert eligible.unit.ne("").all()
    assert eligible.loc[eligible.tissue_hint.eq("liver"), "species_with_training_in_linked_group"].eq("").all()
    # Deterministic representative preserves the historical per-GSM raw-score comparison.
    eligible["gsm_number"] = eligible.gsm.str.removeprefix("GSM").astype(int)
    eligible = eligible.sort_values("gsm_number")
    representatives = ~eligible.duplicated(["linked_group", "unit"])
    d.loc[eligible.index, "decision"] = "additional accession of same unit"
    use = eligible.index[representatives | eligible.purpose.str.endswith("_reference")]
    d.loc[use, "decision"] = "include"
    d.to_csv(args.out, index=False)
    inc = d.loc[use]
    print(inc.groupby("purpose").agg(accessions=("gsm","size"), groups=("linked_group","nunique")))
    print(inc.drop_duplicates(["linked_group","unit"]).groupby(["purpose","tissue_hint"]).size())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("review")
    p.add_argument("out")
    main(p.parse_args())
