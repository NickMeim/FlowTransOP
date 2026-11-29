import copy
import unittest
from run_paper_epoch_pilot import make_settings


class PaperEpochTests(unittest.TestCase):
    def setUp(self):
        self.parent = dict(ae_epochs=100, flow_epochs=100, epochs=100, resume=1,
                           batch_size=256, conditional_flow_lambda=.001, seed=20261102)

    def test_epoch_only_preserves_all_other_settings_and_parent(self):
        before = copy.deepcopy(self.parent)
        child = vars(make_settings(self.parent, "epochs_only"))
        self.assertEqual(self.parent, before)
        self.assertEqual([child[k] for k in ("epochs", "ae_epochs", "flow_epochs")], [1000]*3)
        for key in set(before)-{"epochs", "ae_epochs", "flow_epochs"}:
            self.assertEqual(child[key], before[key])

    def test_launcher_mode_is_explicit_and_invalid_parents_rejected(self):
        child = make_settings(self.parent, "launcher_settings")
        self.assertEqual(child.batch_size, 512)
        self.assertEqual(child.conditional_flow_lambda, .01)
        with self.assertRaises(ValueError):
            make_settings({**self.parent, "ae_epochs":300}, "epochs_only")
        with self.assertRaises(ValueError):
            make_settings(self.parent, "unknown")


if __name__ == "__main__":
    unittest.main()
