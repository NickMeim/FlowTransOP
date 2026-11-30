"""Regression checks for sample/feature alignment, training-only centering and raw-score parity."""

import csv
import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import archs4_centering as ac


class CenteringTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        for name in ("splits", "evaluation", "preprocessed", "decoded"):
            (root / name).mkdir()
        self.args = Namespace(root=root, fold=0, cohort="cv", decoded_dir=root / "decoded",
                              out=root / "result", limit=0, device="cpu", batch=1, archived_map=None)
        self.matrices = {}
        self.predictions = {}
        rng = np.random.default_rng(5)
        gene_names = {"human": ["B", "a", "C", "A", "D"], "mouse": ["C", "b", "a", "E"]}
        self.cols = {"human": [3, 0, 2], "mouse": [2, 1, 0]}  # last case-insensitive duplicate
        for species in ac.SPECIES:
            ids = np.array([f"{species}{i}" for i in range(4)])
            cols = np.array([4, 8, 12, 21])
            train, val = [1, 3], [2, 0]
            split_order = [2, 0, 3, 1]  # HDF5 coordinates differ from sorted matrix row numbers
            split = dict(train_ids=ids[split_order].tolist(), train_indices=cols[split_order].tolist(),
                         test_ids=[species + "ext"], test_indices=[33])
            fold = dict(fold=0, train_ids=ids[train].tolist(), train_indices=cols[train].tolist(),
                        val_ids=ids[val].tolist(), val_indices=cols[val].tolist())
            for label, value in [("split", split), ("folds", [fold])]:
                (root / "splits" / f"{species}_{label}.json").write_text(json.dumps(value))
            X = rng.normal(size=(4, len(gene_names[species]))).astype("float32")
            X[train] += np.arange(X.shape[1]) * (2 if species == "human" else 3)
            self.matrices[species] = X
            for key, value in [("X", X), ("genes", gene_names[species]), ("sample_ids", ids),
                               ("fold0_train_idx", train), ("fold0_val_idx", val)]:
                np.save(root / "preprocessed" / f"{species}_{key}.npy", value)
        for direction, (src, tgt) in ac.DIRECTIONS.items():
            mu = rng.normal(size=(2, len(gene_names[tgt]))).astype("float32")
            mu[1] = 8
            self.predictions[direction] = mu
            for key, value in [("mu", mu), ("sample_ids", [src + "2", src + "0"]), ("genes", gene_names[tgt])]:
                np.save(root / "decoded" / f"fold0_cv_{direction}_{key}.npy", value)
            raw = np.corrcoef(mu[0, self.cols[tgt]], self.matrices[src][2, self.cols[src]])[0, 1]
            prefix = root / "evaluation"
            (prefix / f"orthologue_{direction}_fold0.csv").write_text(
                "fold,direction,model_type,sample_idx,pearson\n"
                f"0,{direction},FlowTransOP,0,{raw}\n0,{direction},FlowTransOP,1,0\n")
            (prefix / f"orthologue_{direction}_summary_fold0.csv").write_text(
                f"model_type,n_samples,per_sample_mean,n_orthologues\nFlowTransOP,2,{raw/2},3\n")

    def test_both_directions_and_undefined_raw(self):
        domains, archives, pairs, missing = ac.inputs(self.args)
        self.assertFalse(missing)
        ac.score(self.args, domains, archives, pairs)
        with (self.args.out / "scores.csv").open() as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(len(records), 4)
        for row in records:
            d, i = row["direction"], int(row["sample_idx"])
            s, t = ac.DIRECTIONS[d]
            pos = (2, 0)[i]
            self.assertEqual(row["sample_id"], s + str(pos))
            x = self.matrices[s].astype(float)
            y = self.matrices[t].astype(float)
            expected = np.corrcoef((x[pos] - x[[1, 3]].mean(0))[self.cols[s]],
                                   (self.predictions[d][i] - y[[1, 3]].mean(0))[self.cols[t]])[0, 1]
            self.assertAlmostEqual(float(row["pearson_centered"]), expected, places=12)
            if i == 1:
                self.assertEqual(row["pearson_raw"], "NA")

    def test_shuffled_predictions_rejected_by_id(self):
        np.save(self.args.decoded_dir / "fold0_cv_h2m_sample_ids.npy", ["human0", "human2"])
        with self.assertRaisesRegex(ValueError, "prediction order"):
            ac.inputs(self.args)

    def test_external_uses_fold_training_means(self):
        root = self.args.root
        self.args.cohort = "liver"
        for d, (s, t) in ac.DIRECTIONS.items():
            ext = self.matrices[s][[2]] + 12.0
            ids = [s + "ext"]
            np.save(root / "preprocessed" / f"{s}_test_X.npy", ext)
            np.save(root / "preprocessed" / f"{s}_test_sample_ids.npy", ids)
            mu = self.predictions[d][[0]]
            genes = np.load(root / "preprocessed" / f"{t}_genes.npy")
            for key, arr in (("mu", mu), ("sample_ids", ids), ("genes", genes)):
                np.save(root / "decoded" / f"fold0_liver_{d}_{key}.npy", arr)
            r = np.corrcoef(ext[0, self.cols[s]], mu[0, self.cols[t]])[0, 1]
            (root / "evaluation" / f"liver_orthologue_{d}_fold0.csv").write_text(
                f"fold,direction,model_type,sample_idx,pearson\n0,{d},FlowTransOP,0,{r}\n")
            (root / "evaluation" / f"liver_orthologue_{d}_summary_fold0.csv").write_text(
                f"model_type,n_samples,per_sample_mean,n_orthologues\nFlowTransOP,1,{r},3\n")
        domains, archives, pairs, missing = ac.inputs(self.args)
        self.assertFalse(missing)
        ac.score(self.args, domains, archives, pairs)
        for s in ac.SPECIES:
            actual = np.load(self.args.out / f"{s}_observed_train_mean.npy")
            np.testing.assert_array_equal(actual, self.matrices[s][[1, 3]].mean(0, dtype=float))

    def test_raw_parity_failure_leaves_no_result(self):
        domains, archives, pairs, _ = ac.inputs(self.args)
        archives["h2m"][0] += 0.25
        with self.assertRaisesRegex(ValueError, "Raw parity failed"):
            ac.score(self.args, domains, archives, pairs)
        self.assertFalse(self.args.out.exists())


if __name__ == "__main__":
    unittest.main()
