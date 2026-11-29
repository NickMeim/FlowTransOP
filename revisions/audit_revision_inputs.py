#!/usr/bin/env python3
"""Read-only Stage 1 inventory and L1000 split audit (Python 3.9+, stdlib only).

This audits current local inputs, not the inputs used for any historical result.
It never certifies training readiness, repairs splits, or starts training.
Exit codes: 0 = all required checks complete, no findings; 2 = completed with
findings; 1 = incomplete audit / input or execution errors.
"""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


CELLS = ("PC3", "HT29", "MCF7", "A549", "NPC", "HEPG2", "A375", "YAPC",
         "U2OS", "MCF10A", "HA1E", "HCC515", "ASC", "VCAP", "HUVEC", "HELA")
PAIRS = ("A375_HT29", "A375_PC3", "HA1E_VCAP", "HT29_MCF7", "HT29_PC3",
         "MCF7_HA1E", "MCF7_PC3", "PC3_HA1E")
SUMMARY_FIELDS = (
    "benchmark", "task", "group", "fold", "domain", "selected_sample_dir",
    "training_rows", "training_unique_ids", "training_duplicate_ids",
    "scored_eval_rows", "scored_unique_ids", "scored_duplicate_ids",
    "scored_signature_overlap_count", "scored_condition_overlap_count",
    "scored_signature_check", "scored_condition_check", "unpaired_eval_rows",
    "unpaired_unique_ids", "unpaired_duplicate_ids",
    "unpaired_signature_overlap_count", "unpaired_condition_overlap_count",
    "unpaired_signature_check", "unpaired_condition_check", "status")
DETAIL_FIELDS = ("benchmark", "task", "domain", "evaluation_pool", "match_type", "key",
                 "training_occurrence_count", "evaluation_occurrence_count",
                 "training_occurrences", "evaluation_occurrences")
LIMITATIONS = [
    "TRAINING READINESS: NOT CERTIFIED. This is an input inventory and split-boundary audit only.",
    "Git revision, status and hashes describe current local files; they do not establish which files produced submitted results.",
    "conditionId is compared as a raw string. It is not a verified canonical perturbation identity: pert_id, dose, duration, aliases, technical replicates and source studies need separate harmonization/checks.",
    "A raw conditionId overlap can occur without an exact signature overlap. These are reported separately; neither test establishes biological independence.",
    "Cross-cell training is the union of paired and unpaired training observations in each domain. Scored validation means val_paired; val_<domain> is reported separately as validation exposure, not silently treated as scored pairs.",
    "Repeated observations remain in occurrence counts. Set comparisons detect overlap; they do not reproduce training weights or pair-index semantics.",
    "Only the largest numeric sample_len DIRECTORY per listed cell pair is audited. Smaller-size, low-pair-percentage, and corrected future experiments require separate manifests/audits.",
    "Gene arrays are hashed, not loaded or validated. Their ordered feature membership, train-only selection, and expression-column compatibility are not certified.",
    "Expression matrices are inventoried without loading or checking their rows/columns/values. Hashing them is optional. ARCHS4 artifacts are inventoried only; sample/study independence, preprocessing leakage, label validity and checkpoint provenance are not checked.",
    "Counts are per fold/domain task and can count the same observation in multiple folds. They are not counts of independent biological replicates.",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_largest_sample_dir(pair_dir):
    """Ignore files, non-numeric names, and numeric substrings in other names."""
    candidates = [(int(match.group(1)), path) for path in pair_dir.iterdir()
                  if path.is_dir() and (match := re.fullmatch(r"sample_len(\d+)", path.name))]
    if not candidates:
        raise ValueError("No numeric sample_len directory in {}".format(pair_dir))
    largest = max(number for number, _ in candidates)
    winners = [path for number, path in candidates if number == largest]
    if len(winners) != 1:
        raise ValueError("Ambiguous largest numeric sample_len directory in {}".format(pair_dir))
    return winners[0]


def prepare_output(path, protected_files=()):
    """Never reuse an output path, including an existing empty directory."""
    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError("Output must be a NEW directory; refusing existing path: {}".format(path))
    for source in protected_files:
        if path.resolve() == Path(source).resolve():
            raise ValueError("Output may not replace an input: {}".format(path))
    path.mkdir(parents=True, exist_ok=False)
    return path


class Audit:
    def __init__(self, repo_root, submission_root, hash_expression=False):
        self.repo = Path(repo_root).resolve()
        self.submission = Path(submission_root).resolve()
        self.hash_expression = hash_expression
        self.files = {}
        self.errors = []
        self.findings = []
        self.summaries = []
        self.details = []
        self.archs4_artifacts = []
        self.selected_sample_dirs = {}
        self.git = {}

    def error(self, code, message, path=None, task=None):
        self.errors.append({"code": code, "message": message,
                            "path": str(path) if path else "", "task": task or ""})

    def finding(self, code, message, path=None, task=None):
        self.findings.append({"code": code, "message": message,
                              "path": str(path) if path else "", "task": task or ""})

    def inventory(self, path, role, hash_contents=True, required=False):
        path = Path(path).resolve()
        key = str(path)
        if key in self.files:
            entry = self.files[key]
            if role not in entry["roles"]:
                entry["roles"].append(role)
            return entry
        entry = {"path": key, "roles": [role], "exists": path.is_file(),
                 "bytes": None, "sha256": None, "hash_status": "not_available"}
        self.files[key] = entry
        if not entry["exists"]:
            if required:
                self.error("missing_required_file", "Required file is missing", path)
            return entry
        try:
            before = path.stat()
            entry["bytes"] = before.st_size
            entry["mtime_ns"] = before.st_mtime_ns
            entry["hash_status"] = "omitted_by_policy"
            if hash_contents:
                entry["sha256"] = sha256_file(path)
                entry["hash_status"] = "hashed"
                after = path.stat()
                if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
                    self.error("input_changed", "File changed while hashing", path)
        except OSError as exc:
            entry["hash_status"] = "error"
            self.error("inventory_error", str(exc), path)
        return entry

    def read_observations(self, path, sig_column, role, task):
        """Return observations and separate completeness flags for both identities."""
        path = Path(path).resolve()
        entry = self.inventory(path, "audited_split", required=True)
        result = {"rows": [], "signature_complete": True, "condition_complete": True}
        if not entry["exists"]:
            result.update(signature_complete=False, condition_complete=False)
            return result
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                fields = reader.fieldnames or []
                if len(fields) != len(set(fields)):
                    self.error("duplicate_columns", "CSV has duplicate column names", path, task)
                    result.update(signature_complete=False, condition_complete=False)
                for column, flag in ((sig_column, "signature_complete"),
                                     ("conditionId", "condition_complete")):
                    if column not in fields:
                        result[flag] = False
                        self.error("missing_column", "Missing required column: " + column, path, task)
                for number, row in enumerate(reader, start=2):
                    if None in row:
                        self.error("malformed_csv", "Extra fields at CSV record {}".format(number), path, task)
                        result.update(signature_complete=False, condition_complete=False)
                    sig = row.get(sig_column)
                    condition = row.get("conditionId")
                    for value, column, flag in ((sig, sig_column, "signature_complete"),
                                                (condition, "conditionId", "condition_complete")):
                        if value is None or not value.strip():
                            result[flag] = False
                            # Missing-column errors already explain every missing value.
                            if column in fields:
                                self.error("empty_identity", "Empty {} at CSV record {}".format(column, number), path, task)
                    result["rows"].append({"sample_id": sig if sig and sig.strip() else None,
                                           "condition_id": condition if condition and condition.strip() else None,
                                           "file": str(path), "csv_record": number,
                                           "role": role, "signature_column": sig_column})
            after = path.stat()
            if entry.get("mtime_ns") != after.st_mtime_ns or entry.get("bytes") != after.st_size:
                self.error("input_changed", "File changed between inventory and CSV read", path, task)
                result.update(signature_complete=False, condition_complete=False)
        except (OSError, UnicodeError, csv.Error) as exc:
            self.error("csv_read_error", str(exc), path, task)
            result.update(signature_complete=False, condition_complete=False)
        if not result["rows"]:
            self.error("empty_split", "Required audited split contains no observations", path, task)
            result.update(signature_complete=False, condition_complete=False)
        return result

    @staticmethod
    def union(*pools):
        return {"rows": [row for pool in pools for row in pool["rows"]],
                "signature_complete": all(pool["signature_complete"] for pool in pools),
                "condition_complete": all(pool["condition_complete"] for pool in pools)}

    def compare(self, training, evaluation, context, pool_name):
        output = {}
        for field, label, flag in (("sample_id", "signature", "signature_complete"),
                                   ("condition_id", "condition", "condition_complete")):
            train_by_key, eval_by_key = defaultdict(list), defaultdict(list)
            for row in training["rows"]:
                if row[field] is not None:
                    train_by_key[row[field]].append(row)
            for row in evaluation["rows"]:
                if row[field] is not None:
                    eval_by_key[row[field]].append(row)
            overlap = sorted(train_by_key.keys() & eval_by_key.keys())
            complete = training[flag] and evaluation[flag]
            output[label + "_overlap_count"] = len(overlap)
            output[label + "_check"] = ("UNKNOWN" if not complete else "FAIL" if overlap else "PASS")
            for key in overlap:
                self.details.append({**context, "evaluation_pool": pool_name,
                                     "match_type": "exact_signature" if label == "signature" else "raw_conditionId",
                                     "key": key, "training_occurrence_count": len(train_by_key[key]),
                                     "evaluation_occurrence_count": len(eval_by_key[key]),
                                     "training_occurrences": train_by_key[key],
                                     "evaluation_occurrences": eval_by_key[key]})
            if overlap:
                self.finding("{}_{}_overlap".format(pool_name, label),
                             "{} shared {} keys in {}".format(len(overlap), label, pool_name),
                             task=context["task"])
        return output

    def record_duplicates(self, observations, context, pool_name):
        """Report within-pool repeats even when no train/evaluation overlap exists."""
        ids = Counter(row["sample_id"] for row in observations["rows"] if row["sample_id"] is not None)
        duplicates = sorted(key for key, count in ids.items() if count > 1)
        if duplicates:
            self.finding("duplicate_{}_signatures".format(pool_name),
                         "{} repeated {} signature IDs; weights need review".format(len(duplicates), pool_name),
                         task=context["task"])
            indexed = defaultdict(list)
            for row in observations["rows"]:
                if row["sample_id"] in ids and ids[row["sample_id"]] > 1:
                    indexed[row["sample_id"]].append(row)
            for key in duplicates:
                is_training = pool_name == "training"
                self.details.append({**context, "evaluation_pool": pool_name,
                                     "match_type": "duplicate_{}_signature".format(pool_name),
                                     "key": key,
                                     "training_occurrence_count": len(indexed[key]) if is_training else 0,
                                     "evaluation_occurrence_count": 0 if is_training else len(indexed[key]),
                                     "training_occurrences": indexed[key] if is_training else [],
                                     "evaluation_occurrences": [] if is_training else indexed[key]})
        return len(ids), len(duplicates)

    def summarize_task(self, benchmark, group, fold, domain, training, scored,
                       unpaired=None, selected_sample_dir=""):
        task = "{}:{}:fold{}:{}".format(benchmark, group, fold, domain)
        context = {"benchmark": benchmark, "task": task, "domain": domain}
        training_unique, training_duplicates = self.record_duplicates(training, context, "training")
        scored_unique, scored_duplicates = self.record_duplicates(scored, context, "scored")
        unpaired_unique, unpaired_duplicates = (self.record_duplicates(unpaired, context, "unpaired")
                                               if unpaired is not None else (0, 0))
        summary = {**context, "group": group, "fold": fold,
                   "selected_sample_dir": str(selected_sample_dir),
                   "training_rows": len(training["rows"]), "training_unique_ids": training_unique,
                   "training_duplicate_ids": training_duplicates, "scored_eval_rows": len(scored["rows"]),
                   "scored_unique_ids": scored_unique, "scored_duplicate_ids": scored_duplicates,
                   "unpaired_unique_ids": unpaired_unique, "unpaired_duplicate_ids": unpaired_duplicates}
        for key, value in self.compare(training, scored, context, "scored").items():
            summary["scored_" + key] = value
        summary["unpaired_eval_rows"] = len(unpaired["rows"]) if unpaired is not None else 0
        if unpaired is not None:
            for key, value in self.compare(training, unpaired, context, "unpaired").items():
                summary["unpaired_" + key] = value
        else:
            for label in ("signature", "condition"):
                summary["unpaired_" + label + "_overlap_count"] = 0
                summary["unpaired_" + label + "_check"] = "NOT_APPLICABLE"
        checks = [value for key, value in summary.items() if key.endswith("_check")]
        has_duplicates = any((training_duplicates, scored_duplicates, unpaired_duplicates))
        summary["status"] = "ERROR" if "UNKNOWN" in checks else "FINDINGS" if "FAIL" in checks or has_duplicates else "PASS"
        self.summaries.append(summary)
        return summary

    def audit_same_cell(self):
        base = self.repo / "preprocessing/preprocessed_data/SameCellimputationModel"
        for cell in CELLS:
            for fold in range(5):
                task = "same_cell:{}:fold{}:{}".format(cell, fold, cell)
                training = self.read_observations(base / cell / "train_{}.csv".format(fold), "sig_id", "train", task)
                scored = self.read_observations(base / cell / "val_{}.csv".format(fold), "sig_id", "val", task)
                self.summarize_task("same_cell", cell, fold, cell, training, scored)
                self.inventory(base / "genes_1{}_iter{}.npy".format(cell, fold), "same_cell_gene_manifest", required=True)
        for path in sorted((base / "bracketed_difficulty").rglob("*.npy")):
            self.inventory(path, "bracket_gene_manifest")

    def audit_cross_cell(self):
        base = self.repo / "preprocessing/preprocessed_data/CellPairs"
        for pair in PAIRS:
            try:
                selected = select_largest_sample_dir(base / pair)
                self.selected_sample_dirs[pair] = str(selected)
            except (OSError, ValueError) as exc:
                self.error("sample_directory_error", str(exc), base / pair)
                continue
            for fold in range(1, 6):
                for domain, sig_column in zip(pair.split("_"), ("sig_id.x", "sig_id.y")):
                    task = "cross_cell:{}:fold{}:{}".format(pair, fold, domain)
                    paired_train = self.read_observations(selected / "train_paired_{}.csv".format(fold), sig_column, "train_paired", task)
                    unpaired_train = self.read_observations(selected / "train_{}_{}.csv".format(domain, fold), "sig_id", "train_unpaired", task)
                    scored = self.read_observations(selected / "val_paired_{}.csv".format(fold), sig_column, "val_paired", task)
                    unpaired_val = self.read_observations(selected / "val_{}_{}.csv".format(domain, fold), "sig_id", "val_unpaired", task)
                    self.summarize_task("cross_cell", pair, fold, domain,
                                        self.union(paired_train, unpaired_train), scored, unpaired_val, selected)

    def inventory_other_inputs(self):
        for name in ("main manuscript.docx", "S1_File.docx", "revisions.txt"):
            self.inventory(self.submission / name, "submitted_document", required=True)
        self.inventory(self.submission / "REVISION_IMPLEMENTATION_AND_ARCHS4_PLAN.md", "revision_plan", required=True)
        # Hash source/configuration files, never execute or import training code.
        source_suffixes = {".py", ".r", ".sh", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".md"}
        for folder in ("learning", "preprocessing", "postprocessing", "src"):
            directory = self.repo / folder
            if not directory.is_dir():
                continue
            for path in sorted(directory.rglob("*")):
                if not path.is_file() or "preprocessed_data" in path.relative_to(directory).parts:
                    continue
                if path.suffix.lower() in source_suffixes:
                    self.inventory(path, "source_or_configuration")
        for pattern in ("README*", "requirements*.txt", "environment*.yml", "pyproject.toml", "setup.cfg", ".gitignore"):
            for path in sorted(self.repo.glob(pattern)):
                if path.is_file():
                    self.inventory(path, "source_or_configuration")
        for name in ("audit_revision_inputs.py", "test_audit_revision_inputs.py"):
            self.inventory(self.repo / "revisions" / name, "audit_source", required=True)
        for relative in ("preprocessing/preprocessed_data/CellPairs/drug_landmarks.csv",
                         "preprocessing/preprocessed_data/CellPairs/cmap_all_genes_q1_tas03.csv"):
            entry = self.inventory(self.repo / relative, "expression_matrix", self.hash_expression)
            if not entry["exists"]:
                self.finding("missing_expression_matrix", "Expected expression matrix is absent locally; cluster availability not checked", entry["path"])
        low_pairs = self.repo / "preprocessing/preprocessed_data/pairedPercs"
        if not low_pairs.is_dir():
            self.finding("missing_low_pair_root", "Existing low-percentage loader's default input root is absent locally; not audited", low_pairs)
        archs4 = self.repo / "archs4"
        if archs4.is_dir():
            for path in sorted(archs4.rglob("*")):
                if path.is_file():
                    stat = path.stat()
                    self.archs4_artifacts.append({"path": str(path.resolve()), "bytes": stat.st_size,
                                                "role": path.relative_to(archs4).parts[0]})
        else:
            self.finding("missing_archs4_root", "Local ARCHS4 workspace is absent", archs4)
        # Paths are defaults in archs4_workflow.py, preprocess_archs4.py and
        # train_ARCHS4_fold.py. Absence here says nothing about cluster storage.
        for species in ("human", "mouse"):
            raw = self.inventory(archs4 / "{}_gene_v2.latest.h5".format(species),
                                 "archs4_raw_expression_default", hash_contents=False)
            if not raw["exists"]:
                self.finding("missing_archs4_raw_expression",
                             "Raw ARCHS4 HDF5 is absent at the script's local default path; alternate versions/paths and cluster storage are not verified",
                             raw["path"])
            for suffix in ("X.npy", "test_X.npy"):
                matrix = self.inventory(archs4 / "preprocessed" / "{}_{}".format(species, suffix),
                                        "archs4_preprocessed_expression_default", hash_contents=False)
                if not matrix["exists"]:
                    self.finding("missing_archs4_preprocessed_expression",
                                 "Preprocessed ARCHS4 matrix is absent at the script's local default path; cluster storage is not verified",
                                 matrix["path"])
        if not any(path.is_file() for path in (archs4 / "models").rglob("*.pt")):
            self.finding("missing_archs4_checkpoints",
                         "No .pt checkpoint is present under the scripts' local default models directory; latent arrays do not substitute for checkpoints and cluster storage is not verified",
                         archs4 / "models")
        for name in ("human_split.json", "mouse_split.json", "human_folds.json", "mouse_folds.json",
                     "liver_metadata_human.csv", "liver_metadata_mouse.csv"):
            entry = self.inventory(archs4 / "splits" / name, "archs4_split_or_metadata")
            if not entry["exists"]:
                self.finding("missing_archs4_split", "Expected ARCHS4 split/metadata file is absent locally", entry["path"])
        scorer = self.inventory(self.repo / "learning/score_liver_mas_fibrosis.py", "expected_archs4_scorer")
        if not scorer["exists"]:
            self.finding("missing_archs4_scorer", "Expected score_liver_mas_fibrosis.py is absent; similarly named alternative scripts are separate artifacts, not verified substitutes", scorer["path"])

    def read_git(self):
        for label, args in (("head", ["rev-parse", "HEAD"]),
                            ("status", ["status", "--short", "--untracked-files=all"])):
            command = ["git", "-c", "safe.directory=" + self.repo.as_posix(), "-C", str(self.repo)] + args
            try:
                run = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
                self.git[label] = {"command": command, "returncode": run.returncode,
                                   "stdout": run.stdout, "stderr": run.stderr}
                if run.returncode:
                    self.error("git_read_error", "Cannot read current Git {}: {}".format(label, run.stderr.strip()), self.repo)
            except (OSError, subprocess.TimeoutExpired) as exc:
                self.error("git_read_error", str(exc), self.repo)
        self.git["historical_attribution"] = "UNKNOWN: current state does not establish submitted-run provenance"
        self.git["status_scope"] = "Tracked changes and non-ignored untracked files; ignored artifacts are inventoried separately. Captured before report outputs are written."

    def counts(self):
        result = {"summary_rows": len(self.summaries), "detail_rows": len(self.details),
                  "error_count": len(self.errors), "finding_count": len(self.findings),
                  "inventoried_files": len(self.files), "archs4_artifact_files": len(self.archs4_artifacts)}
        for benchmark in ("same_cell", "cross_cell"):
            rows = [row for row in self.summaries if row["benchmark"] == benchmark]
            counts = {"task_rows": len(rows), "status_counts": dict(Counter(row["status"] for row in rows))}
            for pool in ("scored", "unpaired"):
                for identity in ("signature", "condition"):
                    field = "{}_{}_overlap_count".format(pool, identity)
                    counts[field + "_tasks"] = sum(row[field] > 0 for row in rows)
                    counts[field + "_sum"] = sum(row[field] for row in rows)
                    counts["{}_{}_unknown_tasks".format(pool, identity)] = sum(row["{}_{}_check".format(pool, identity)] == "UNKNOWN" for row in rows)
            result[benchmark] = counts
        return result

    def exit_code(self):
        if self.errors or len(self.summaries) != 160 or any(row["status"] == "ERROR" for row in self.summaries):
            return 1
        return 2 if self.findings else 0

    def write_results(self, out, started_utc):
        counts = self.counts()
        code = self.exit_code()
        payload = {"schema_version": 1, "started_utc": started_utc,
                   "finished_utc": datetime.now(timezone.utc).isoformat(), "repo_root": str(self.repo),
                   "submission_root": str(self.submission), "output_directory": str(out),
                   "exit_code": code, "training_readiness": "NOT CERTIFIED",
                   "required_scope": {"same_cell_tasks": 80, "cross_cell_pair_folds": 40,
                                      "cross_cell_domain_tasks": 80, "total_summary_rows": 160},
                   "hash_expression": self.hash_expression, "git": self.git,
                   "selected_sample_dirs": self.selected_sample_dirs, "counts": counts,
                   "limitations": LIMITATIONS, "files": sorted(self.files.values(), key=lambda row: row["path"]),
                   "archs4_artifacts": self.archs4_artifacts, "errors": self.errors, "findings": self.findings}
        with (out / "provenance.json").open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        write_csv(out / "task_summary.csv", SUMMARY_FIELDS, self.summaries)
        write_csv(out / "overlap_details.csv", DETAIL_FIELDS, self.details)
        write_csv(out / "findings.csv", ("severity", "code", "message", "path", "task"),
                  [{"severity": "ERROR", **row} for row in self.errors] +
                  [{"severity": "FINDING", **row} for row in self.findings])
        write_csv(out / "archs4_artifacts.csv", ("path", "bytes", "role"), self.archs4_artifacts)
        lines = ["# Stage 1: current-input audit", "", "**TRAINING READINESS: NOT CERTIFIED.**", "",
                 "Audit exit code: **{}** (0 = complete, no findings; 2 = complete with findings; 1 = incomplete/errors).".format(code),
                 "", "This report covers current local files only. It does not attribute historical manuscript results.", "",
                 "## Split checks", "",
                 "One same-cell row represents one cell/fold. One cross-cell row represents one pair/fold/domain; the 40 pair-folds produce 80 domain rows.", "",
                 "| Scope | Rows | Exact signature overlap with scored validation | Raw conditionId overlap with scored validation | Exact overlap with unpaired validation | Raw condition overlap with unpaired validation |",
                 "|---|---:|---:|---:|---:|---:|"]
        for name in ("same_cell", "cross_cell"):
            item = counts[name]
            lines.append("| {} | {} | {} | {} | {} | {} |".format(name, item["task_rows"],
                item["scored_signature_overlap_count_tasks"], item["scored_condition_overlap_count_tasks"],
                item["unpaired_signature_overlap_count_tasks"] if name == "cross_cell" else "N/A",
                item["unpaired_condition_overlap_count_tasks"] if name == "cross_cell" else "N/A"))
        lines += ["", "Overlap table entries are numbers of task rows with at least one observed match. UNKNOWN checks remain unknown even if the known subset has zero matches; see task_summary.csv.", "",
                  "Errors: **{}**. Findings: **{}**. Exhaustive overlap/duplicate key records: **{}**.".format(len(self.errors), len(self.findings), len(self.details)), "",
                  "## How to inspect the outputs", "",
                  "- task_summary.csv: every audited fold/domain, overlap counts and PASS/FAIL/UNKNOWN status for each identity and validation pool.",
                  "- overlap_details.csv: every offending key and all corresponding CSV occurrences, including file, record, role and signature column. Occurrences are JSON arrays; raw condition matches are not exact signature matches.",
                  "- findings.csv: errors and findings, including missing local prerequisites.",
                  "- provenance.json: hashes, sizes, current Git revision/status, selected input directories, counts and limitations.",
                  "- archs4_artifacts.csv: local ARCHS4 artifact inventory; no independence or checkpoint-validity claim.", "",
                  "## Prerequisites and interpretation", ""]
        for row in self.errors + [row for row in self.findings if row["code"].startswith("missing_")]:
            lines.append("- {}: {}{}".format(row["code"], row["message"], " (`{}`)".format(row["path"]) if row["path"] else ""))
        lines += ["", "The audit does not repair or replace any input. Resolve identity definitions and split policy before generating corrected manifests or launching pilots.", "", "## Limits", ""]
        lines += ["- " + item for item in LIMITATIONS]
        with (out / "REPORT.md").open("x", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        return code


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True, help="FlowTransOP repository root")
    parser.add_argument("--submission-root", type=Path, required=True, help="PLOS_COMP_BIO_SUBMISSION directory")
    parser.add_argument("--out", type=Path, required=True, help="New output directory; existing paths are refused")
    parser.add_argument("--hash-expression", action="store_true", help="Also hash known expression CSVs (can be slow on large cluster files)")
    args = parser.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    if not args.repo_root.is_dir() or not args.submission_root.is_dir():
        print("Audit error: --repo-root and --submission-root must be existing directories.", file=sys.stderr)
        return 1
    try:
        out = prepare_output(args.out)
    except (OSError, ValueError) as exc:
        print("Audit error: {}".format(exc), file=sys.stderr)
        return 1
    audit = Audit(args.repo_root, args.submission_root, args.hash_expression)
    try:
        audit.read_git()
        audit.inventory_other_inputs()
        audit.audit_same_cell()
        audit.audit_cross_cell()
    except Exception as exc:
        # Preserve the partial inventory and an explicit failed audit, never a clean status.
        audit.error("unexpected_audit_error", "{}: {}".format(type(exc).__name__, exc))
    try:
        code = audit.write_results(out, started)
    except (OSError, ValueError) as exc:
        print("Audit output error: {}; partial output may exist at {}".format(exc, out), file=sys.stderr)
        return 1
    print(json.dumps({"output": str(out), "exit_code": code,
                      "training_readiness": "NOT CERTIFIED", "counts": audit.counts()}, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
