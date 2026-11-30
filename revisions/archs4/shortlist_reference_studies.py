"""Summarize candidate tissues and linked GEO studies from the cluster metadata audit."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import blake2b
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


SPECIES = ("human", "mouse")
EXTERNAL = "external_liver_related"
TRAIN = "fold0_train"
REVIEW_LIMIT = 12


def records(audit, species):
    with gzip.open(audit / f"{species}_specimens.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            yield row, [gse for gse in row["gse_ids"].split("|") if gse]


def representative(parents, key):
    while parents[key] != key:
        parents[key] = parents[parents[key]]
        key = parents[key]
    return key


def write_table(out, name, header, rows):
    with (out / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    # Join series whenever the same audited GSM belongs to both, even if that
    # GSM will never be eligible as a reference or query.
    parents = {}
    size = {}
    direct_roles = defaultdict(set)
    missing = Counter()
    for species in SPECIES:
        for row, series in records(args.audit, species):
            role = (species, row["role"])
            if not series:
                missing[role] += 1
                continue
            for gse in series:
                direct_roles[gse].add(role)
                if gse not in parents:
                    parents[gse] = gse
                    size[gse] = 1
            head = representative(parents, series[0])
            for gse in series[1:]:
                other = representative(parents, gse)
                if head != other:
                    if size[head] < size[other]:
                        head, other = other, head
                    parents[other] = head
                    size[head] += size[other]
    linked = defaultdict(list)
    for gse in sorted(parents):
        linked[representative(parents, gse)].append(gse)
    membership = {gse: group[0] for group in linked.values() for gse in group}
    linked_roles = {group[0]: set().union(*(direct_roles[gse] for gse in group))
                    for group in linked.values()}
    print(f"Grouped {len(parents):,} series into {len(linked):,} linked sets", flush=True)

    counts = Counter()
    examples = defaultdict(list)
    candidate_series = defaultdict(Counter)
    for species in SPECIES:
        for row, series in records(args.audit, species):
            role, tissue = row["role"], row["tissue_hint"]
            if not series or row["culture_term_flag"] != "False" or tissue in {"unresolved", "conflicting"}:
                continue
            if species == "mouse" and (role != EXTERNAL or tissue != "liver"):
                continue
            if species == "human" and (tissue == "liver") != (role == EXTERNAL):
                continue
            key = (species, role, tissue, membership[series[0]])
            counts[key] += 1
            candidate_series[key].update(series)
            rank = blake2b(row["gsm"].encode(), digest_size=8).digest()
            if len(examples[key]) < 3 or rank < examples[key][-1][0]:
                record = [row.get(field, "")[:360] for field in
                          ("gsm", "gse_ids", "source_name_ch1", "characteristics_ch1", "title")]
                examples[key].append((rank, record))
                examples[key].sort(key=lambda pair: (pair[0], pair[1][0]))
                del examples[key][3:]

    args.out.mkdir(parents=True, exist_ok=False)
    grouped = defaultdict(list)
    for key, count in counts.items():
        grouped[key[:3]].append((key[-1], count))

    def summary_rows():
        for (species, role, tissue), candidates in sorted(grouped.items()):
            clean = [n for group, n in candidates if all(r != TRAIN for _, r in linked_roles[group])]
            yield species, role, tissue, len(candidates), sum(n for _, n in candidates), len(clean), sum(clean)

    write_table(args.out, "candidate_coverage.csv",
                ("species", "role", "tissue_hint", "linked_groups", "specimens",
                 "groups_with_no_training_series_either_species", "specimens_in_those_groups"), summary_rows())
    write_table(args.out, "missing_series.csv", ("species", "role", "missing_gse"),
                ((s, r, n) for (s, r), n in sorted(missing.items())))
    write_table(args.out, "linked_series.csv", ("gse", "linked_group", "direct_roles"),
                ((gse, membership[gse], "|".join(f"{s}:{r}" for s, r in sorted(direct_roles[gse])))
                 for gse in sorted(membership)))

    def candidate_order(item):
        group, count = item
        return any(r == TRAIN for _, r in linked_roles[group]), -count, group

    def candidate_rows(review_only):
        for label, candidates in sorted(grouped.items()):
            ordered = sorted(candidates, key=candidate_order)
            for group, count in (ordered[:REVIEW_LIMIT] if review_only else ordered):
                key = (*label, group)
                training = "|".join(sorted(s for s, r in linked_roles[group] if r == TRAIN))
                series = "|".join(gse for gse, _ in sorted(candidate_series[key].items(),
                                  key=lambda item: (-item[1], item[0]))[:8])
                common = [*key, count, training, size[representative(parents, group)], series]
                if review_only:
                    for _, fields in examples[key]:
                        yield [*common, *fields]
                else:
                    yield common

    columns = ("species", "role", "tissue_hint", "linked_group", "specimens",
               "species_with_training_in_linked_group", "linked_series_count", "candidate_gse_top8")
    write_table(args.out, "candidate_groups.csv", columns, candidate_rows(False))
    write_table(args.out, "review_examples.csv", (*columns, "gsm", "gse_ids", "source_name_ch1",
                "characteristics_ch1", "title"), candidate_rows(True))
    pending = args.out / "reference_candidates.partial"
    with ZipFile(pending, "x", compression=ZIP_DEFLATED) as result:
        for name in ("candidate_coverage.csv", "candidate_groups.csv", "review_examples.csv", "missing_series.csv"):
            result.write(args.out / name, name)
    final = args.out / "reference_candidates.zip"
    pending.rename(final)
    print(f"COMPLETE. Return {final.resolve()}", flush=True)


if __name__ == "__main__":
    main()
