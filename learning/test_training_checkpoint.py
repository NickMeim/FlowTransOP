"""Actual checkpoint/RNG continuation test. Requires an environment with torch."""
import importlib.util
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed in this interpreter")
class CheckpointTests(unittest.TestCase):
    def test_history_discards_epochs_newer_than_checkpoint(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"learning"))
        import TRANSACTrandomBaselineScript as runner
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"checkpoint.pt"
            history = runner.load_epoch_history(path, 0)
            for epoch in (1, 2, 3):
                runner.record_epoch(path, history, {"epoch": epoch, "loss": 10.0/epoch})
            resumed = runner.load_epoch_history(path, 2)
            self.assertEqual([r["epoch"] for r in resumed], [1, 2])
            runner.record_epoch(path, resumed, {"epoch": 3, "loss": 7.0})
            self.assertEqual(runner.load_epoch_history(path, 3)[-1]["loss"], 7.0)
            with self.assertRaisesRegex(ValueError, "monotonically"):
                runner.record_epoch(path, resumed, {"epoch": 3, "loss": 1.0})

    def test_cpu_continuation_matches_uninterrupted_training_exactly(self):
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"learning"))
        import TRANSACTrandomBaselineScript as runner
        runner.torch = torch
        runner.seed_training(37)

        def new_model():
            model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Dropout(.3), torch.nn.Linear(4, 2))
            optimizer = torch.optim.Adam(model.parameters(), lr=.01)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=.8)
            return model, optimizer, scheduler

        def step(model, optimizer, scheduler):
            # Exercise Python, NumPy and torch RNG restoration, not weights alone.
            x = torch.tensor(np.random.normal(size=(8, 3)), dtype=torch.float32)
            y = torch.rand(8, 2) + random.random()
            optimizer.zero_grad()
            loss = (model(x)-y).square().mean()
            loss.backward()
            optimizer.step()
            scheduler.step()
            return loss.item()

        model, optimizer, scheduler = new_model()
        step(model, optimizer, scheduler)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"checkpoint.pt"
            runner.save_training(path, model, optimizer, scheduler, 1, "fixture")
            expected_loss = step(model, optimizer, scheduler)
            expected = {k: v.clone() for k, v in model.state_dict().items()}
            resumed, resumed_opt, resumed_sched = new_model()
            epoch = runner.restore_training(path, resumed, resumed_opt, resumed_sched,
                                            "fixture", torch.device("cpu"), True)
            self.assertEqual(epoch, 1)
            self.assertEqual(step(resumed, resumed_opt, resumed_sched), expected_loss)
            for key, tensor in resumed.state_dict().items():
                torch.testing.assert_close(tensor, expected[key], rtol=0, atol=0)
            self.assertEqual(resumed_sched.state_dict(), scheduler.state_dict())
            with self.assertRaisesRegex(ValueError, "settings/data differ"):
                runner.restore_training(path, resumed, resumed_opt, resumed_sched,
                                        "wrong-signature", torch.device("cpu"), True)
            with self.assertRaises(FileExistsError):
                runner.restore_training(path, resumed, resumed_opt, resumed_sched,
                                        "fixture", torch.device("cpu"), False)


if __name__ == "__main__":
    unittest.main()
