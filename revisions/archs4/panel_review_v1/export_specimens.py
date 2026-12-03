"""Export complete audit annotations for preselected fold-0 candidate rows."""
import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def read_table(path):
    with path.open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def export(audit, candidates, out, selection):
    groups = {r["linked_group"]: r for r in read_table(selection)}
    links = {r["gse"]: r["linked_group"] for r in read_table(candidates / "linked_series.csv")}
    out.mkdir(parents=True, exist_ok=False)
    manifest = out / "specimen_review.csv"
    counts = Counter()
    seen = set()
    with manifest.open("w", encoding="utf-8", newline="") as dest:
        writer = None
        for species in ("human", "mouse"):
            with gzip.open(audit / f"{species}_specimens.csv.gz", "rt", encoding="utf-8", newline="") as src:
                for row in csv.DictReader(src):
                    linked = {links[g] for g in row["gse_ids"].split("|") if g}
                    if len(linked) > 1:
                        raise ValueError(f"Inconsistent series mapping for {row['gsm']}")
                    group = groups.get(next(iter(linked), None))
                    if group is None or group["species"] != species or group["role"] != row["role"]:
                        continue
                    if row["tissue_hint"] != group["tissue_hint"] or row["culture_term_flag"] != "False":
                        continue
                    gsm = row["gsm"]
                    if gsm in seen:
                        raise ValueError(f"Duplicate candidate {gsm}")
                    seen.add(gsm)
                    record = {**group, **{k: row[k] for k in ("gsm", "gse_ids", "h5_column", "source_name_ch1", "characteristics_ch1", "title")}}
                    if writer is None:
                        writer = csv.DictWriter(dest, fieldnames=list(record))
                        writer.writeheader()
                    writer.writerow(record)
                    counts[group["linked_group"]] += 1
    for group, r in groups.items():
        if counts[group] != int(r["specimens"]):
            raise ValueError(f"{group}: expected {r['specimens']} rows, found {counts[group]}")
    pending = out / "review.partial"
    with ZipFile(pending, "x", ZIP_DEFLATED) as z:
        z.write(manifest, manifest.name)
        z.write(selection, selection.name)
    final = out / "specimen_review.zip"
    pending.rename(final)
    print(f"Checked {sum(counts.values())} candidate records in {len(groups)} groups", flush=True)
    print(f"COMPLETE. Return {final.resolve()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "candidates", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    export(args.audit, args.candidates, args.out, Path(__file__).with_name("selected_groups.csv"))
