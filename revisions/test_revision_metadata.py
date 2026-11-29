import tempfile
import unittest
from pathlib import Path

import numpy as np

from build_revision_metadata import expression_index, gene_partition, sample_ids, validate_split, main


class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_overlap_rejected_but_new_ids_allowed(self):
        with self.assertRaisesRegex(ValueError, "both"):
            validate_split(["a", "b"], ["b", "c"], {"a", "b", "c"})
        validate_split(["a"], ["b"], {"a", "b"})

    def test_missing_expression_sample_rejected(self):
        with self.assertRaisesRegex(ValueError, "absent"):
            validate_split(["a"], ["b"], {"a"})

    def test_expression_duplicate_id_and_malformed_row_rejected(self):
        p = self.root / "expression.csv"
        for text in [",g1,g2\na,1,2\na,3,4\n", ",g1,g2\na,1\n", ",g1,g1\na,1,2\n"]:
            p.write_text(text)
            with self.assertRaises(ValueError):
                expression_index(p)

    def test_feature_order_matches_existing_runner(self):
        p = self.root / "genes.npy"
        np.save(p, np.array(["9", "2"], dtype=object))
        a, b = gene_partition(p, ["9", "3", "2", "10"])
        self.assertEqual(a, ["9", "2"])
        self.assertEqual(b, ["10", "3"])

    def test_duplicate_or_unknown_genes_rejected(self):
        p = self.root / "genes.npy"
        for genes in [["a", "a"], ["unknown"]]:
            np.save(p, np.array(genes))
            with self.assertRaises(ValueError):
                gene_partition(p, ["a", "b"])

    def test_sample_order_preserved_and_conditions_not_grouped(self):
        p = self.root / "split.csv"
        p.write_text("sig_id,cell_iname,conditionId\nb,PC3,same\na,PC3,same\n")
        self.assertEqual(sample_ids(p, "PC3"), ["b", "a"])
        with self.assertRaisesRegex(ValueError, "cell"):
            sample_ids(p, "A375")

    def test_existing_output_refused(self):
        sentinel = self.root / "keep.txt"
        sentinel.write_text("unchanged")
        self.assertEqual(main(["--repo-root", str(self.root), "--out", str(self.root)]), 1)
        self.assertEqual(sentinel.read_text(), "unchanged")


if __name__ == "__main__":
    unittest.main()
