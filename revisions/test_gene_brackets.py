import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from make_gene_brackets import (construct_brackets, correlation_stats, normalized_columns,
                                read_training, digest, main)
from revision_data import load_manifest, manifest_tasks


class BracketTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        values = rng.normal(size=(36, 80)) + rng.normal(size=(36, 1))*.8
        self.frame = pd.DataFrame(values, index=[f"s{i}" for i in range(36)],
                                  columns=[f"g{i}" for i in range(80)])

    def test_mean_correlation_matches_explicit_matrix_including_shared_genes(self):
        z, valid = normalized_columns(self.frame)
        a, b = np.array([0, 1, 2]), np.array([2, 3, 4])
        actual = correlation_stats(z, valid, a, b)
        corr = np.corrcoef(self.frame.to_numpy(), rowvar=False)[np.ix_(a, b)]
        self.assertAlmostEqual(actual["training_mean_cross_gene_pearson"], corr.mean())
        self.assertAlmostEqual(actual["training_mean_cross_gene_pearson_excluding_identical_genes"], (corr.sum()-1)/8)
        self.assertEqual(actual["identical_gene_pairs"], 1)

    def test_complete_sizes_disjoint_pools_measured_overlap_and_reproducibility(self):
        records, _ = construct_brackets(self.frame, n=8, trials=20, overlap_repeats=3, seed=42)
        again, _ = construct_brackets(self.frame, n=8, trials=20, overlap_repeats=3, seed=42)
        self.assertEqual(records, again)
        pools = []
        for r in records:
            a, b = set(r["genes_1"]), set(r["genes_2"])
            self.assertEqual((len(a), len(b)), (8, 8))
            self.assertEqual(r["shared_gene_count"], len(a & b))
            self.assertEqual(r["shared_fraction_domain1"], len(a & b)/8)
            if r["label"].startswith("disjoint"):
                self.assertFalse(a & b)
                pools.append(a | b)
            else:
                self.assertGreater(len(a & b), 0)
        self.assertEqual(len(set.union(*pools)), 4*16)
        scores = [r["training_mean_cross_gene_pearson"] for r in records[:4]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_constant_genes_excluded_from_learned_brackets(self):
        frame = self.frame.copy()
        frame["constant"] = 4.
        records, stats = construct_brackets(frame, n=8, trials=5, overlap_repeats=1)
        self.assertEqual(stats["excluded_constant_genes"], ["constant"])
        self.assertTrue(all("constant" not in r["genes_1"]+r["genes_2"] for r in records))

    def test_insufficient_genes_cannot_silently_shrink_design(self):
        with self.assertRaisesRegex(ValueError, "3,?912|3912"):
            construct_brackets(self.frame, n=489, trials=2)

    def fixture(self, root):
        expression = root/"expression.csv"
        self.frame.to_csv(expression)
        s = {"id": "PC3_fold0", "cell": "PC3", "fold": 0,
             "train_ids": self.frame.index[:28].tolist(), "validation_ids": self.frame.index[28:].tolist()}
        manifest = {"schema_version": 1, "splits": [s], "feature_sets": [], "task_index": []}
        manifest["content_sha256"] = digest(manifest)
        path = root/"inputs.json"
        path.write_text(json.dumps(manifest))
        return expression, path, s

    def argv(self, root, expression, source, output="out"):
        return ["--input-manifest", str(source), "--expression", str(expression),
                "--split-ids", "PC3_fold0", "--out", str(root/output),
                "--genes-per-domain", "8", "--trials", "20", "--overlap-repeats", "2",
                "--no-include-random-reference", "--engineering-smoke"]

    def test_heldout_expression_cannot_change_features_or_difficulty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expression, source, split = self.fixture(root)
            before = main(self.argv(root, expression, source, "before"))
            changed = self.frame.astype(object)
            changed.loc[split["validation_ids"], :] = "heldout-must-not-be-parsed"
            changed.to_csv(expression)
            after = main(self.argv(root, expression, source, "after"))
            self.assertEqual(before["feature_sets"], after["feature_sets"])
            self.assertNotEqual(before["expression"]["sha256"], after["expression"]["sha256"])

    def test_manifest_roundtrip_fold_binding_and_saved_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expression, source, split = self.fixture(root)
            main(self.argv(root, expression, source))
            manifest = load_manifest(root/"out/manifest.json")
            tasks = manifest_tasks(manifest, self.frame.columns.tolist())
            self.assertEqual(len(tasks), 6)
            self.assertEqual(tasks[0]["train_ids"], split["train_ids"])
            for f in manifest["feature_sets"]:
                for domain in (1, 2):
                    a = np.load(root/"out"/(f["id"]+f"_genes_{domain}.npy"), allow_pickle=False)
                    np.testing.assert_array_equal(a, f[f"genes_{domain}"])
            wrong_fold = copy.deepcopy(manifest)
            wrong_fold["feature_sets"][0]["construction_split_id"] = "PC3_fold1"
            with self.assertRaisesRegex(ValueError, "construction fold"):
                manifest_tasks(wrong_fold, self.frame.columns.tolist())
            wrong_ids = copy.deepcopy(manifest)
            wrong_ids["splits"][0]["train_ids"] = split["train_ids"][::-1]
            with self.assertRaisesRegex(ValueError, "construction fold"):
                manifest_tasks(wrong_ids, self.frame.columns.tolist())
            with self.assertRaises(FileExistsError):
                main(self.argv(root, expression, source))

    def test_bad_sample_boundaries_and_missing_validation_rows_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expression, source, split = self.fixture(root)
            with self.assertRaisesRegex(ValueError, "Validation samples"):
                read_training(expression, split["train_ids"], ["missing"])
            manifest = json.loads(source.read_text())
            manifest["splits"][0]["validation_ids"][0] = split["train_ids"][0]
            del manifest["content_sha256"]
            manifest["content_sha256"] = digest(manifest)
            source.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "overlap"):
                main(self.argv(root, expression, source))

    def test_reduced_sizes_require_explicit_engineering_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expression, source, _ = self.fixture(root)
            args = self.argv(root, expression, source)
            args.remove("--engineering-smoke")
            with self.assertRaisesRegex(ValueError, "engineering-smoke"):
                main(args)


if __name__ == "__main__":
    unittest.main()
