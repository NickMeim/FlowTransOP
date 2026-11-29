"""Focused behavioral tests for the read-only Stage 1 audit (stdlib unittest)."""

import csv
import tempfile
import unittest
from pathlib import Path

from audit_revision_inputs import Audit, main, prepare_output, select_largest_sample_dir


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.audit = Audit(self.root, self.root)

    def tearDown(self):
        self.temp.cleanup()

    def pool(self, name, rows, columns=("sig_id", "conditionId"), signature_column="sig_id"):
        path = self.root / name
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)
        return self.audit.read_observations(path, signature_column, name, "test")

    def test_exact_signatures_and_condition_only_overlap_are_distinct(self):
        training = self.pool("train.csv", [("same_sig", "condition1"), ("train_only", "condition2")])
        scored = self.pool("val.csv", [("same_sig", "condition1"), ("different_sig", "condition2")])
        row = self.audit.summarize_task("same_cell", "PC3", 0, "PC3", training, scored)
        self.assertEqual(row["scored_signature_overlap_count"], 1)
        self.assertEqual(row["scored_condition_overlap_count"], 2)
        raw = [item for item in self.audit.details if item["match_type"] == "raw_conditionId" and item["key"] == "condition2"][0]
        self.assertEqual(raw["training_occurrences"][0]["sample_id"], "train_only")
        self.assertEqual(raw["evaluation_occurrences"][0]["sample_id"], "different_sig")

    def test_training_union_includes_unpaired_and_validation_pools_stay_separate(self):
        paired = self.pool("paired.csv", [("pair_train", "A")])
        unpaired = self.pool("unpaired.csv", [("heldout_pair", "B"), ("heldout_unpaired", "C")])
        scored = self.pool("valpaired.csv", [("heldout_pair", "B")])
        val_unpaired = self.pool("valunpaired.csv", [("heldout_unpaired", "C")])
        row = self.audit.summarize_task("cross_cell", "A_B", 1, "A",
                                        self.audit.union(paired, unpaired), scored, val_unpaired)
        self.assertEqual(row["training_rows"], 3)
        self.assertEqual(row["scored_signature_overlap_count"], 1)
        self.assertEqual(row["unpaired_signature_overlap_count"], 1)
        scored_detail = [item for item in self.audit.details if item["evaluation_pool"] == "scored" and item["match_type"] == "exact_signature"][0]
        self.assertEqual(scored_detail["training_occurrences"][0]["role"], "unpaired.csv")

    def test_missing_field_is_unknown_not_false_clean(self):
        training = self.pool("train.csv", [("train",)], columns=("sig_id",))
        scored = self.pool("val.csv", [("val", "condition")])
        row = self.audit.summarize_task("same_cell", "PC3", 0, "PC3", training, scored)
        self.assertEqual(row["scored_signature_check"], "PASS")
        self.assertEqual(row["scored_condition_overlap_count"], 0)
        self.assertEqual(row["scored_condition_check"], "UNKNOWN")
        self.assertEqual(row["status"], "ERROR")
        self.assertTrue(any(error["code"] == "missing_column" for error in self.audit.errors))
        self.assertEqual(self.audit.exit_code(), 1)

    def test_empty_signature_is_unknown_even_when_known_subset_has_overlap(self):
        training = self.pool("train.csv", [("same", "C"), ("", "D")])
        scored = self.pool("val.csv", [("same", "C")])
        row = self.audit.summarize_task("same_cell", "PC3", 0, "PC3", training, scored)
        self.assertEqual(row["scored_signature_overlap_count"], 1)
        self.assertEqual(row["scored_signature_check"], "UNKNOWN")
        self.assertEqual(row["status"], "ERROR")

    def test_numeric_directory_selection_ignores_files_and_malformed_names(self):
        for name in ("sample_len9", "sample_len100", "sample_len20", "sample_len999_extra"):
            (self.root / name).mkdir()
        (self.root / "sample_len9999").write_text("a file", encoding="utf-8")
        (self.root / "sample_len8888_landmarks.csv").write_text("data", encoding="utf-8")
        self.assertEqual(select_largest_sample_dir(self.root).name, "sample_len100")

    def test_duplicate_numeric_maximum_is_ambiguous(self):
        (self.root / "sample_len10").mkdir()
        (self.root / "sample_len010").mkdir()
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            select_largest_sample_dir(self.root)

    def test_refuses_existing_output_without_modifying_files(self):
        out = self.root / "existing"
        out.mkdir()
        sentinel = out / "source.csv"
        sentinel.write_bytes(b"unchanged\n")
        with self.assertRaises(FileExistsError):
            prepare_output(out)
        with self.assertRaises(FileExistsError):
            prepare_output(sentinel)
        code = main(["--repo-root", str(self.root), "--submission-root", str(self.root), "--out", str(out)])
        self.assertEqual(code, 1)
        self.assertEqual(sentinel.read_bytes(), b"unchanged\n")
        self.assertEqual([path.name for path in out.iterdir()], ["source.csv"])

    def test_all_occurrences_preserved_for_duplicate_id(self):
        training = self.pool("train.csv", [("same", "C"), ("same", "C")])
        scored = self.pool("val.csv", [("same", "C"), ("same", "C")])
        row = self.audit.summarize_task("same_cell", "PC3", 0, "PC3", training, scored)
        self.assertEqual(row["training_unique_ids"], 1)
        self.assertEqual(row["training_rows"], 2)
        self.assertEqual(row["training_duplicate_ids"], 1)
        match = [item for item in self.audit.details if item["match_type"] == "exact_signature"][0]
        self.assertEqual(match["training_occurrence_count"], 2)
        self.assertEqual(match["evaluation_occurrence_count"], 2)
        self.assertEqual([item["csv_record"] for item in match["training_occurrences"]], [2, 3])

    def test_validation_duplicates_are_findings_without_training_overlap(self):
        training = self.pool("train.csv", [("train", "A")])
        scored = self.pool("val.csv", [("scored", "B"), ("scored", "B")])
        unpaired = self.pool("val_unpaired.csv", [("unpaired", "C"), ("unpaired", "C")])
        row = self.audit.summarize_task("cross_cell", "A_B", 1, "A", training, scored, unpaired)
        self.assertEqual(row["scored_signature_check"], "PASS")
        self.assertEqual(row["unpaired_signature_check"], "PASS")
        self.assertEqual(row["scored_unique_ids"], 1)
        self.assertEqual(row["scored_duplicate_ids"], 1)
        self.assertEqual(row["unpaired_unique_ids"], 1)
        self.assertEqual(row["unpaired_duplicate_ids"], 1)
        self.assertEqual(row["status"], "FINDINGS")
        for pool_name in ("scored", "unpaired"):
            item = next(item for item in self.audit.details
                        if item["match_type"] == "duplicate_{}_signature".format(pool_name))
            self.assertEqual(item["evaluation_pool"], pool_name)
            self.assertEqual(item["training_occurrences"], [])
            self.assertEqual(item["evaluation_occurrence_count"], 2)
            self.assertEqual([occ["csv_record"] for occ in item["evaluation_occurrences"]], [2, 3])

    def test_packaged_source_is_hashed_and_absent_archs4_prerequisites_are_findings(self):
        source = self.root / "src" / "flowtransop" / "inference.py"
        source.parent.mkdir(parents=True)
        source.write_text("# fixture\n", encoding="utf-8")
        self.audit.inventory_other_inputs()
        entry = self.audit.files[str(source.resolve())]
        self.assertEqual(entry["hash_status"], "hashed")
        self.assertEqual(len(entry["sha256"]), 64)
        codes = [item["code"] for item in self.audit.findings]
        self.assertEqual(codes.count("missing_archs4_raw_expression"), 2)
        self.assertEqual(codes.count("missing_archs4_preprocessed_expression"), 4)
        self.assertIn("missing_archs4_checkpoints", codes)
        self.assertFalse(any(item["code"].startswith("missing_archs4") for item in self.audit.errors))


if __name__ == "__main__":
    unittest.main()
