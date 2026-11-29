"""Small CPU-only checks; these do not import torch or train any models."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import CreateHighCorrelationSets_fixed as generator
import TRANSACTrandomBaselineScript as baseline


class BaselineTests(unittest.TestCase):
    def test_transact_permutation_changes_only_the_requested_branch(self):
        x1 = np.arange(36).reshape(6, 6)
        x2 = np.arange(42).reshape(6, 7)
        fixed_x1, fixed_x2 = x1.copy(), x2.copy()
        permutation = np.array([3, 1, 5, 0, 6, 4, 2])
        a1, a2 = baseline.prealignment_inputs(x1, x2, permutation, domain=2)
        self.assertIs(a1, x1)
        np.testing.assert_array_equal(a2, fixed_x2[:, permutation])
        np.testing.assert_array_equal(x1, fixed_x1)
        np.testing.assert_array_equal(x2, fixed_x2)
        # The within-domain kernel is invariant, but the cross-kernel changes.
        def kernel(a, b):
            return np.exp(-0.01 * ((a[:, None, :] - b[None, :, :])**2).sum(axis=-1))
        np.testing.assert_allclose(kernel(x2, x2), kernel(a2, a2))
        self.assertFalse(np.allclose(kernel(x1, x2[:, :6]), kernel(a1, a2[:, :6])))

    def test_stage_order_and_seeds(self):
        args = baseline.parse_args(["--baselines", "random_x", "shuffled_x", "transact_only"])
        self.assertEqual(args.baselines, ["transact_only", "shuffled_x", "random_x"])
        self.assertEqual(args.n_permutations, 10)
        self.assertTrue(args.matched_reference)
        seeds = [baseline.derived_seed(42, "PC3_iter0_fold0", "flow", r) for r in range(10)]
        self.assertEqual(len(set(seeds)), 10)
        self.assertEqual(seeds[0], baseline.derived_seed(42, "PC3_iter0_fold0", "flow", 0))

    def test_random_matrix_uses_training_statistics(self):
        x = np.arange(48, dtype=np.float32).reshape(12, 4)
        original = x.copy()
        sample = baseline.random_expression(x, 9, "feature_matched_normal")
        expected = np.random.default_rng(9).standard_normal(x.shape) * x.std(axis=0) + x.mean(axis=0)
        np.testing.assert_allclose(sample, expected.astype(np.float32))
        np.testing.assert_array_equal(x, original)

    def test_per_gene_centering_removes_a_mean_only_prediction(self):
        train = np.array([[0., 2., 4.], [2., 4., 6.]])
        truth = np.array([[0., 3., 4.], [2., 3., 6.]])
        pred = np.broadcast_to(train.mean(axis=0), truth.shape)
        metrics, _, _ = baseline.score_predictions(pred, truth, train)
        self.assertGreater(metrics["pearson_flat"], 0.8)
        self.assertIsNone(metrics["pearson_training_mean_removed"])
        self.assertEqual(metrics["prediction_variance_ratio"], 0)

    def test_same_fold_ids_and_gene_order_are_loaded(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            root = Path(temporary)
            (root / "PC3").mkdir()
            np.save(root / "genes_1PC3_iter0.npy", np.array(["C", "A"]))
            pd.DataFrame({"sig_id": ["s2", "s0"]}).to_csv(root / "PC3/train_0.csv", index=False)
            pd.DataFrame({"sig_id": ["s3", "s1"]}).to_csv(root / "PC3/val_0.csv", index=False)
            args = baseline.parse_args(["--data_root", str(root), "--cell_lines", "PC3",
                                        "--iteration_ids", "0", "--fold_ids", "0"])
            columns = np.array(["A", "B", "C", "D"])
            tasks = baseline.build_tasks(args, columns)
            self.assertEqual(len(tasks), 1)
            task = tasks[0]
            self.assertEqual(task["genes_1"], ["C", "A"])
            self.assertEqual(task["genes_2"], ["B", "D"])
            expression = pd.DataFrame(np.arange(16).reshape(4, 4),
                                      index=["s0", "s1", "s2", "s3"], columns=columns)
            train1, train2, test1, _ = baseline.task_arrays(expression, task)
            np.testing.assert_array_equal(train1, expression.loc[["s2", "s0"], ["C", "A"]])
            np.testing.assert_array_equal(train2, expression.loc[["s2", "s0"], ["B", "D"]])
            np.testing.assert_array_equal(test1, expression.loc[["s3", "s1"], ["C", "A"]])

    def test_summary_pairs_repeats_with_their_matching_reference(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            root = Path(temporary)
            for stage, value in (("reference", 0.8), ("transact_only", 0.6)):
                path = root / "tasks" / "PC3_iter0_fold0" / stage / "repeat_00" / "completed.json"
                baseline.atomic_json({"metrics": [{"cell": "PC3", "iteration": 0, "fold": 0,
                    "repeat": 0, "direction": "1to2", "split": "test", "baseline": stage,
                    "evaluation_protocol": "original_inputs_and_targets", "pearson_flat": value,
                    "pearson_training_mean_removed": value - 0.2, "rmse": 1 - value}]}, path)
            baseline.write_summary(root)
            paired = pd.read_csv(root / "transact_permutation_paired_differences.csv")
            self.assertEqual(len(paired), 1)
            self.assertAlmostEqual(paired["pearson_flat_difference_permuted_minus_reference"].iloc[0], -0.2)


class FixedSubsetTests(unittest.TestCase):
    def test_complete_arrays_preserve_size_and_introduce_overlap(self):
        a = np.array([f"A{i}" for i in range(489)])
        b = np.array([f"B{i}" for i in range(489)])
        for seed in range(10):
            g1, g2 = generator.make_mixed_subsets(a, b, 0.3, seed)
            self.assertEqual((len(g1), len(g2)), (489, 489))
            self.assertGreater(len(set(g1) & set(g2)), 0)
            self.assertEqual(len(set(g1)), 489)
            self.assertEqual(len(set(g2)), 489)
            self.assertEqual(len(set(g1) & set(b)), 146)
            again1, again2 = generator.make_mixed_subsets(a, b, 0.3, seed)
            np.testing.assert_array_equal(g1, again1)
            np.testing.assert_array_equal(g2, again2)

    def test_generator_writes_new_files_and_a_loadable_manifest(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            root = Path(temporary)
            source, target = root / "original", root / "fixed"
            source.mkdir()
            for label in ("best", "second_best", "third_best", "fourth_best"):
                for domain in (1, 2):
                    np.save(source / f"{label}_genes_{domain}.npy",
                            np.array([f"{label}_D{domain}_{i}" for i in range(40)]))
            original_bytes = {p.name: p.read_bytes() for p in source.glob("*.npy")}
            args = generator.parse_args(["--data_root", str(source), "--output_dir", str(target)])
            with patch.object(generator, "parse_args", return_value=args):
                generator.main()
            records = json.loads((target / "gene_subsets_manifest.json").read_text())["subsets"]
            self.assertEqual(len(records), 9)
            for record in records[:5]:
                self.assertEqual(record["n_genes_1"], 40)
                self.assertGreater(record["n_shared"], 0)
                self.assertTrue((target / record["genes_1"]).is_file())
            self.assertEqual(original_bytes, {p.name: p.read_bytes() for p in source.glob("*.npy")})
            with patch.object(generator, "parse_args", return_value=args):
                with self.assertRaises(FileExistsError):
                    generator.main()


if __name__ == "__main__":
    unittest.main()
