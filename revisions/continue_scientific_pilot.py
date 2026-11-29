"""Explicit, provenance-checked continuation of one saved matched flow pair.

Uses the parent's frozen training source and AEs. Only the flow epoch budget
changes. Writes to a new child run; never changes the parent checkpoints.
"""
import argparse
import copy
import importlib.util
import json
import logging
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from audit_revision_inputs import sha256_file
from revision_data import load_manifest, manifest_tasks, verify_expression
from revision_metrics import evaluate_predictions

TASK = "PC3_fold0_disjoint_rank1"
DIRECTION = "2to1"
STAGES = ("reference", "transact_only")


def continuation_arguments(parent, final_epoch):
    if parent["flow_epochs"] != 100 or final_epoch <= 100:
        raise ValueError("Expected a 100-epoch parent and an increased flow budget")
    if parent["device"] != "cuda" or parent["n_permutations"] != 1 or not parent["matched_reference"]:
        raise ValueError("Unexpected parent pilot protocol")
    result = copy.deepcopy(parent)
    result["flow_epochs"] = final_epoch
    result["resume"] = 1
    return argparse.Namespace(**result)


def fork_checkpoint(source, destination, expected_signature, child_signature, expected_epochs):
    import torch
    if destination.exists():
        raise FileExistsError(destination)
    state = torch.load(source, map_location="cpu", weights_only=False)
    if state["signature"] != expected_signature or state["completed_epochs"] != expected_epochs:
        raise ValueError("Parent checkpoint signature/epoch mismatch")
    for key in ("model", "optimizer", "scheduler", "python_rng", "numpy_rng", "torch_rng", "cuda_rng"):
        if key not in state:
            raise ValueError(f"Incomplete parent checkpoint: {key}")
    state["parent_checkpoint_sha256"] = sha256_file(source)
    state["parent_signature"] = state["signature"]
    state["signature"] = child_signature
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, destination)


def load_frozen_runner(parent, plan):
    for name, expected in plan["source_hashes"].items():
        relative = Path(name) if name.startswith("revisions/") else Path("learning")/name
        if sha256_file(parent/"source_snapshot"/relative) != expected:
            raise ValueError(f"Changed parent training source: {name}")
    directory = parent/"source_snapshot/learning"
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location("continuation_parent_runner", directory/"TRANSACTrandomBaselineScript.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import torch
    module.torch = torch
    return module


def score_checkpoint(runner, settings, ae, flow, arrays, task, folder, epoch, stage, device):
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    x1, x2, q1, q2 = arrays
    for split, source, truth, ids in (("train", x2, x1, task["train_ids"]), ("test", q2, q1, task["test_ids"])):
        pred = runner.predict(settings, [ae[1], ae[0]], flow, source, device)
        metrics, sample, gene = evaluate_predictions(pred, truth, x1)
        records.append({"task_id": TASK, "direction": DIRECTION, "stage": stage, "epoch": epoch, "split": split, **metrics})
        np.savez_compressed(folder/f"{split}_predictions.npz", predicted=pred, observed=truth,
                            sample_ids=np.asarray(ids), genes=np.asarray(task["genes_1"]),
                            training_target_mean=x1.astype(np.float64).mean(0))
        pd.DataFrame({"sample_id": ids, **sample}).to_csv(folder/f"{split}_per_sample.csv", index=False)
        pd.DataFrame({"gene": task["genes_1"], **gene}).to_csv(folder/f"{split}_per_gene.csv", index=False)
    runner.atomic_json({"metrics": records}, folder/"completed.json")
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    parent, out = args.parent.resolve(), args.out.resolve()
    if out == parent or parent in out.parents or out in parent.parents:
        raise ValueError("Child must be in a separate directory, not inside/above the parent")
    if args.epochs != 300:
        raise ValueError("This approved continuation is explicitly limited to epoch 300")
    if out.exists() and not args.resume:
        raise FileExistsError("Use a new output directory or explicitly resume the same continuation")
    for name in ("training_and_baselines_complete.json", "verification.json"):
        if not (parent/name).is_file():
            raise ValueError("Parent pilot must be complete and verified")
    plan = json.loads((parent/"training/run_plan.json").read_text())
    pilot = json.loads((parent/"pilot_spec.json").read_text())
    settings = continuation_arguments(plan["arguments"], args.epochs)
    manifest_path = Path(settings.input_manifest)
    if sha256_file(manifest_path) != pilot["manifest_sha256"]:
        raise ValueError("Parent input manifest changed")
    manifest = load_manifest(manifest_path)
    task = next(t for t in manifest_tasks(manifest, manifest["expression"]["ordered_genes"]) if t["id"] == TASK)
    runner = load_frozen_runner(parent, plan)
    task_folder = parent/"training/tasks"/TASK
    task_hash = runner.digest([plan["settings_hash"], task])
    if json.loads((task_folder/"input_manifest.json").read_text())["signature"] != task_hash:
        raise ValueError("Task does not match parent settings/data")
    tracked = [parent/"training/run_plan.json", parent/"pilot_spec.json", parent/"baselines/completed.json",
               manifest_path, task_folder/"input_manifest.json"]
    tracked += [p for p in task_folder.rglob("*") if p.is_file()]
    parent_hashes = {str(p): sha256_file(p) for p in tracked}
    code_names = ["continue_scientific_pilot.py", "summarize_pilot_continuation.py", "revision_metrics.py", "revision_data.py"]
    specification = {"parent": str(parent), "task_id": TASK, "direction": DIRECTION,
        "parent_epochs": 100, "flow_epochs": args.epochs, "evaluation_epochs": [100, 150, 200, 250, 300],
        "frozen_autoencoders": True, "parent_artifact_hashes": parent_hashes,
        "unchanged_parent_arguments": plan["arguments"], "parent_source_hashes": plan["source_hashes"],
        "extension_source_hashes": {n: sha256_file(Path(__file__).parent/n) for n in code_names}}
    signature = runner.digest(specification)
    specification["signature"] = signature
    out.mkdir(exist_ok=True, parents=True)
    spec_path = out/"continuation_spec.json"
    if spec_path.exists():
        if json.loads(spec_path.read_text()) != specification:
            raise ValueError("Continuation data, settings or source changed; refusing resume")
    else:
        runner.atomic_json(specification, spec_path)
        source_folder = out/"extension_source_snapshot"
        source_folder.mkdir()
        for name in code_names:
            shutil.copyfile(Path(__file__).parent/name, source_folder/name)
    if (out/"completed.json").exists():
        print(f"Already complete: {out}")
        from summarize_pilot_continuation import summarize
        summarize(out)
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out/"training.log")])
    import torch
    from models import Flow
    if not torch.cuda.is_available():
        raise RuntimeError("The matched continuation requires the original CUDA device type")
    device = torch.device("cuda")
    for name in ("SIGTERM", "SIGINT"):
        signal.signal(getattr(signal, name), runner.request_stop)
    logging.info("Verifying original expression matrix and loading the selected features")
    verify_expression(manifest, Path(settings.cmap_file))
    id_column = pd.read_csv(settings.cmap_file, nrows=0).columns[0]
    cmap = pd.read_csv(settings.cmap_file, usecols=[id_column]+task["genes_1"]+task["genes_2"], index_col=0)
    cmap.index = cmap.index.astype(str)
    arrays = runner.task_arrays(cmap, task)
    del cmap
    tensors = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in arrays[:2]]
    ae = []
    for domain in (1, 2):
        path = task_folder/"autoencoders/fixed_original"/f"domain{domain}.pt"
        state = torch.load(path, map_location=device, weights_only=False)
        seed = runner.derived_seed(settings.seed, TASK, "fixed_original", "ae", domain)
        if state["signature"] != runner.digest([task_hash, "fixed_original", domain, seed]) or state["completed_epochs"] != settings.ae_epochs:
            raise ValueError("Parent AE identity mismatch")
        model = runner.make_autoencoder(settings, domain, 489, device)
        model.load_state_dict(state["model"])
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        ae.append(model)
    with torch.no_grad():
        latents = [model["encoder"](x.double()).detach() for model, x in zip(ae, tensors)]
    trial_seed = runner.derived_seed(settings.seed, TASK, "flow", 0)
    flow_seed = runner.derived_seed(trial_seed, DIRECTION)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:
        for stage in STAGES:
            source = task_folder/stage/"repeat_00"/f"flow_{DIRECTION}.pt"
            old_signature = runner.digest([runner.digest([task_hash, stage, 0]), DIRECTION])
            child_signature = runner.digest([signature, stage])
            state = torch.load(source, map_location=device, weights_only=False)
            if state["signature"] != old_signature or state["completed_epochs"] != 100:
                raise ValueError("Parent flow identity mismatch")
            flow = Flow(settings.latent_dim, settings.latent_dim//2).to(device)
            flow.load_state_dict(state["model"])
            flow.eval()
            # Confirm loading/evaluation exactly reproduces the parent's saved outputs.
            pred = runner.predict(settings, [ae[1], ae[0]], flow, arrays[3], device)
            with np.load(source.parent/f"{DIRECTION}_test_original_inputs_and_targets_expression.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["sample_ids"], task["test_ids"])
                np.testing.assert_array_equal(saved["genes"], task["genes_1"])
                np.testing.assert_array_equal(saved["observed"], arrays[2])
                np.testing.assert_allclose(pred, saved["predicted"], rtol=1e-10, atol=1e-10)
            folder = out/stage
            checkpoint = folder/"flow_2to1.pt"
            if not checkpoint.exists():
                fork_checkpoint(source, checkpoint, old_signature, child_signature, 100)
                shutil.copyfile(source.with_suffix(".history.json"), checkpoint.with_suffix(".history.json"))
            if not (folder/"epoch_100/completed.json").exists():
                score_checkpoint(runner, settings, ae, flow, arrays, task, folder/"epoch_100", 100, stage, device)
            del flow
            with np.load(source.parent/"permutations.npz", allow_pickle=False) as data:
                permutation = data[f"domain{settings.transact_permute_domain}"] if stage == "transact_only" else None
            logging.info("Verified parent predictions; continuing %s from its checkpoint", stage)
            for epoch in (150, 200, 250, 300):
                if (folder/f"epoch_{epoch}/completed.json").exists():
                    continue
                settings.flow_epochs = epoch
                flow = runner.train_flow(settings, *tensors, *latents, DIRECTION, flow_seed, checkpoint,
                                         child_signature, device, settings.batch_size, permutation)
                (folder/f"epoch_{epoch}").mkdir(exist_ok=True)
                shutil.copyfile(checkpoint, folder/f"epoch_{epoch}"/"flow.pt")
                score_checkpoint(runner, settings, ae, flow, arrays, task, folder/f"epoch_{epoch}", epoch, stage, device)
                del flow
                logging.info("Saved %s epoch %s predictions and checkpoint", stage, epoch)
        for path, expected in parent_hashes.items():
            if sha256_file(Path(path)) != expected:
                raise AssertionError(f"Parent artifact changed: {path}")
        runner.atomic_json({"parent_artifacts_unchanged": True, "parent_predictions_reproduced": True,
                            "flow_seed": flow_seed, "completed_epochs": args.epochs,
                            "training_evaluation_seconds_this_invocation": time.monotonic()-started,
                            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}, out/"completed.json")
        from summarize_pilot_continuation import summarize
        summarize(out)
    except runner.StopRequested:
        logging.info("Stopped at an epoch boundary; resume with the same command plus --resume")
        raise SystemExit(99)


if __name__ == "__main__":
    main()
