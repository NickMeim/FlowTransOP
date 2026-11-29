import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import run_revision_wave_a as launcher
import revision_runtime

class LaunchTests(unittest.TestCase):
    def test_frozen_settings_and_distinct_smoke_epochs(self):
        import TRANSACTrandomBaselineScript as runner
        for epochs in (2,1000):
            parsed=runner.parse_args(launcher.command({"task_id":"example", "permutations":0},Path("manifest"),Path("expression"),Path("output"),epochs))
            self.assertEqual((parsed.ae_epochs,parsed.flow_epochs),(epochs,epochs))
            self.assertEqual(parsed.conditional_flow_lambda,.01)
            self.assertEqual(parsed.batch_size,512)
            self.assertEqual(parsed.directions,["1to2","2to1"])
            self.assertEqual(set(parsed.baselines),{"reference","shuffled_x"})
            self.assertEqual(parsed.device,"cuda")

    def test_phase_timing_preserves_results_and_labels_cache(self):
        args=SimpleNamespace(ae_epochs=1000,flow_epochs=1000,epochs=1000)
        device=SimpleNamespace(type="cpu")
        result=object()
        def run_trial(args,cmap,task,stage,repeat,settings_hash,device):
            return None
        def train_autoencoder(args,data,domain,seed,path,signature,device,batch_size):
            return result
        def train_flow(args,x1,x2,z1,z2,direction,seed,path,signature,device,batch_size,permutation):
            return result
        def predict(args,ae,flow,source,device):
            return source.copy()
        runner=SimpleNamespace(run_trial=run_trial,train_autoencoder=train_autoencoder,
            train_flow=train_flow,predict=predict,torch=SimpleNamespace(load=lambda *a,**kw:{"completed_epochs":1000}))
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            revision_runtime.attach(runner,out)
            runner.run_trial(args,None,{"id":"task"},"reference",0,"hash",device)
            data=np.zeros((4,3))
            checkpoint=out/"checkpoint.pt"
            checkpoint.write_bytes(b"fixture")
            self.assertIs(runner.train_autoencoder(args,data,1,42,checkpoint,"hash",device,256),result)
            np.testing.assert_array_equal(runner.predict(args,None,None,data,device),data)
            rows=[json.loads(x) for x in (out/"component_timing.jsonl").read_text().splitlines()]
            self.assertEqual([r["status"] for r in rows],["reused","completed"])
            self.assertEqual(rows[0]["starting_checkpoint_epochs"],1000)
            self.assertEqual(rows[0]["configured_batch"],256)
            self.assertEqual(rows[0]["actual_batch"],8)
            self.assertEqual(rows[1]["n_samples"],4)
            self.assertTrue(all(r["task_id"]=="task" and r["seconds"]>=0 for r in rows))

    def test_starter_slurm_keeps_two_tasks_on_one_gpu(self):
        script = Path(__file__).with_name("revision_wave_a.slurm").read_text()
        self.assertIn("#SBATCH --array=0\n", script)
        self.assertIn("#SBATCH --gres=gpu:h200:1\n", script)
        self.assertIn("for index in 0 1; do", script)
        self.assertNotIn("srun ", script)


if __name__=="__main__":
    unittest.main()
