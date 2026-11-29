import json
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from audit_revision_inputs import sha256_file
from revision_baselines import (FrozenReferenceAlignment, mean_predictor, predict_weighted,
                                validate_holdout, weighted_average)
from revision_metrics import evaluate_predictions
from run_within_cell_baselines import main


class BaselineTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.x = rng.normal(size=(21, 5))
        self.y = rng.normal(size=(17, 7))
        self.q = rng.normal(size=(6, 5))

    def fit(self):
        return FrozenReferenceAlignment(gamma=.2, n_pcs=8, n_pv=4).fit(self.x, self.y)

    def test_leakage_rejected_on_either_side_and_pair_order_checked(self):
        validate_holdout(["a", "b"], ["a", "b"], ["c", "d"], ["c", "d"])
        for args in [(["a"], ["b"], ["a"], ["a"]),
                     (["a"], ["b"], ["b"], ["b"]),
                     (["a"], ["b"], ["c", "d"], ["d", "c"]),
                     (["a", "a"], ["b"], ["c"], ["c"])]:
            with self.assertRaises(ValueError):
                validate_holdout(*args)

    def test_weighted_average_and_zero_weight_fallback(self):
        target = np.array([[1., 3.], [5., 7.]])
        pred, fallback, weights = weighted_average([[1, 3], [0, 0]], target)
        np.testing.assert_allclose(pred, [[4, 6], [3, 5]])
        np.testing.assert_array_equal(fallback, [False, True])
        np.testing.assert_allclose(weights.sum(1), 1)
        with self.assertRaises(ValueError):
            weighted_average([[1, -1]], target)

    def test_training_projection_reproduces_fitted_scores_with_unequal_sample_counts(self):
        fit = self.fit()
        np.testing.assert_allclose(fit.transform(self.x, "source"), fit.fitted_source_scores, atol=1e-10)
        np.testing.assert_allclose(fit.transform(self.y, "target"), fit.fitted_target_scores, atol=1e-10)

    def test_query_order_batch_size_and_saved_state_do_not_change_predictions(self):
        fit = self.fit()
        pred, _, _ = predict_weighted(fit, self.q, self.y, "source_to_target")
        reordered, _, _ = predict_weighted(fit, self.q[::-1], self.y, "source_to_target")
        single = np.vstack([predict_weighted(fit, q[None], self.y, "source_to_target")[0] for q in self.q])
        np.testing.assert_allclose(pred, reordered[::-1], atol=1e-10)
        np.testing.assert_allclose(pred, single, atol=1e-10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fit.npz"
            fit.save(path)
            restored = FrozenReferenceAlignment.load(path)
            np.testing.assert_allclose(pred, predict_weighted(restored, self.q, self.y, "source_to_target")[0])

    def test_training_target_row_order_does_not_supply_pair_labels(self):
        fit = self.fit()
        order = np.random.default_rng(8).permutation(len(self.y))
        other = FrozenReferenceAlignment(.2, 8, 4).fit(self.x, self.y[order])
        a = predict_weighted(fit, self.q, self.y, "source_to_target")[0]
        b = predict_weighted(other, self.q, self.y[order], "source_to_target")[0]
        np.testing.assert_allclose(a, b, atol=1e-8)

    def test_validation_target_changes_affect_scores_not_predictions(self):
        fit = self.fit()
        pred = predict_weighted(fit, self.q, self.y, "source_to_target")[0]
        before = pred.copy()
        a = evaluate_predictions(pred, np.zeros_like(pred), self.y)[0]
        b = evaluate_predictions(pred, np.ones_like(pred)*100, self.y)[0]
        self.assertNotEqual(a["mse"], b["mse"])
        np.testing.assert_array_equal(pred, before)
        np.testing.assert_allclose(predict_weighted(fit, self.q, self.y, "source_to_target")[0], before)

    def test_mean_baseline_and_perfect_predictions_have_correct_errors(self):
        truth = self.y[:6]+.25
        mean = mean_predictor(self.y, len(truth))
        metrics, sample, _ = evaluate_predictions(mean, truth, self.y)
        self.assertAlmostEqual(metrics["mse_improvement_over_mean"], 0)
        self.assertIsNone(metrics["pearson_training_mean_removed"])
        self.assertTrue(np.isnan(sample["pearson_training_mean_removed"]).all())
        perfect, _, _ = evaluate_predictions(truth, truth, self.y)
        self.assertEqual(perfect["mse"], 0)
        self.assertEqual(perfect["mse_improvement_over_mean"], 1)
        self.assertAlmostEqual(perfect["pearson_training_mean_removed"], 1)

    def test_repeated_nonbinary_means_have_no_defined_gene_correlations(self):
        rng = np.random.default_rng(37)
        train = rng.normal(2, 1, (1174, 489))
        truth = rng.normal(2, 1, (286, 489))
        prediction = mean_predictor(train, len(truth))
        metrics, _, genes = evaluate_predictions(prediction, truth, train)
        self.assertEqual(metrics["gene_pearson_defined_count"], 0)
        self.assertIsNone(metrics["pearson_per_gene_mean"])
        self.assertTrue(np.isnan(genes["pearson"]).all())
        self.assertAlmostEqual(metrics["mse_improvement_over_mean"], 0)

    def test_centering_uses_training_means_and_handles_undefined_metrics(self):
        train = np.array([[0., 10.], [2., 14.]])
        truth = np.array([[4., 11.], [7., 20.], [2., 18.]])
        pred = np.array([[3., 13.], [6., 19.], [4., 17.]])
        metrics, _, gene = evaluate_predictions(pred, truth, train)
        expected = np.corrcoef((pred-train.mean(0)).ravel(), (truth-train.mean(0)).ravel())[0, 1]
        self.assertAlmostEqual(metrics["pearson_training_mean_removed"], expected)
        np.testing.assert_array_equal(gene["training_mean"], [1, 12])
        zero, _, _ = evaluate_predictions(np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((2, 2)))
        self.assertIsNone(zero["mse_improvement_over_mean"])
        self.assertIsNone(zero["pearson_flat"])
        with self.assertRaises(ValueError):
            evaluate_predictions([[np.nan, 1]], [[0, 1]], train)

    def test_cli_preserves_sample_identity_and_writes_both_directions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expression = root/"expression.csv"
            ids = [f"s{i}" for i in range(12)]
            genes = ["a", "b", "c", "d"]
            pd.DataFrame(np.random.default_rng(17).normal(size=(12, 4)), index=ids, columns=genes).to_csv(expression)
            record = {"schema_version": 1, "expression": {"path": str(expression), "sha256": sha256_file(expression), "ordered_genes": genes},
                      "splits": [{"id": "split", "cell": "PC3", "fold": 0, "train_ids": ids[:8], "validation_ids": ids[8:]}],
                      "feature_sets": [{"id": "features", "cell": "PC3", "iteration": 0, "label": "fixture", "genes_1": genes[:2], "genes_2": genes[2:]}],
                      "task_index": [{"id": "PC3_iter0_fold0", "split_id": "split", "feature_id": "features"}]}
            record["content_sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            path = root/"manifest.json"
            path.write_text(json.dumps(record))
            out = root/"output"
            argv = ["--manifest", str(path), "--task-ids", "PC3_iter0_fold0", "--out", str(out), "--n-pcs", "5", "--n-pv", "2"]
            main(argv)
            metrics = pd.read_csv(out/"metrics.csv")
            self.assertEqual(len(metrics), 4)
            artifact = out/"PC3_iter0_fold0/1to2_training_reference_weighted_predictions.npz"
            with np.load(artifact, allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays["sample_ids"], ids[8:])
                np.testing.assert_array_equal(arrays["genes"], genes[2:])
            with self.assertRaises(FileExistsError):
                main(argv)


if __name__ == "__main__":
    unittest.main()
