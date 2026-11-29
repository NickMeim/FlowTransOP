"""Continuation must validate lineage and preserve optimizer/RNG state."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from continue_scientific_pilot import continuation_arguments, fork_checkpoint


class ContinuationTests(unittest.TestCase):
    def test_only_epoch_budget_changes(self):
        parent = {"flow_epochs": 100, "ae_epochs": 100, "device": "cuda", "n_permutations": 1,
                  "matched_reference": True, "resume": 1, "seed": 37, "conditional_flow_lambda": .001,
                  "encoder_1_hiddens": [384, 256]}
        before = copy.deepcopy(parent)
        child = vars(continuation_arguments(parent, 300))
        self.assertEqual(parent, before)
        self.assertEqual({k: v for k, v in child.items() if k != "flow_epochs"},
                         {k: v for k, v in parent.items() if k != "flow_epochs"})
        with self.assertRaises(ValueError):
            continuation_arguments(parent, 100)
        with self.assertRaises(ValueError):
            continuation_arguments({**parent, "flow_epochs": 99}, 300)

    def test_fork_preserves_state_and_rejects_wrong_identity(self):
        import torch
        from audit_revision_inputs import sha256_file
        state = {"signature": "parent", "completed_epochs": 100, "model": {"w": torch.tensor([1.])},
                 "optimizer": {"lr": .001}, "scheduler": {"last_epoch": 100}, "python_rng": (1, 2),
                 "numpy_rng": np.arange(5), "torch_rng": torch.get_rng_state(), "cuda_rng": None}
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp)/"parent.pt", Path(tmp)/"child.pt"
            torch.save(state, source)
            before = sha256_file(source)
            for signature, epoch in (("wrong", 100), ("parent", 99)):
                with self.assertRaises(ValueError):
                    fork_checkpoint(source, dest, signature, "child", epoch)
            fork_checkpoint(source, dest, "parent", "child", 100)
            child = torch.load(dest, weights_only=False)
            self.assertEqual(sha256_file(source), before)
            self.assertEqual(child["parent_checkpoint_sha256"], before)
            self.assertEqual(child["signature"], "child")
            self.assertEqual(child["parent_signature"], "parent")
            torch.testing.assert_close(child["model"]["w"], state["model"]["w"], rtol=0, atol=0)
            torch.testing.assert_close(child["torch_rng"], state["torch_rng"], rtol=0, atol=0)
            np.testing.assert_array_equal(child["numpy_rng"], state["numpy_rng"])
            for key in ("optimizer", "scheduler", "python_rng", "cuda_rng"):
                self.assertEqual(child[key], state[key])
            with self.assertRaises(FileExistsError):
                fork_checkpoint(source, dest, "parent", "child", 100)


if __name__ == "__main__":
    unittest.main()
