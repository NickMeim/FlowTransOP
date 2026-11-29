"""Bounded 1000-AE/1000-flow epoch check using the original pilot source."""
import argparse
import copy
import json
import logging
import shutil
import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd

from audit_revision_inputs import sha256_file
from continue_scientific_pilot import TASK, DIRECTION, STAGES, fork_checkpoint, load_frozen_runner, score_checkpoint
from revision_data import load_manifest, manifest_tasks, verify_expression


def make_settings(parent, mode):
    if parent["ae_epochs"] != 100 or parent["flow_epochs"] != 100:
        raise ValueError("Expected the original 100-epoch pilot as parent")
    if mode not in ("epochs_only", "launcher_settings"):
        raise ValueError("Unknown configuration mode")
    settings = copy.deepcopy(parent)
    settings.update(ae_epochs=1000, flow_epochs=1000, epochs=1000, resume=1)
    if mode == "launcher_settings":
        settings.update(batch_size=512, conditional_flow_lambda=.01)
    return argparse.Namespace(**settings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("epochs_only", "launcher_settings"), default="epochs_only")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    parent, out = args.parent.resolve(), args.out.resolve()
    if out == parent or parent in out.parents or out in parent.parents:
        raise ValueError("Output must be separate from the parent")
    if out.exists() and not args.resume:
        raise FileExistsError("Use a new output or explicitly resume")
    if not (parent/"verification.json").exists():
        raise ValueError("Parent must be verified")
    plan = json.loads((parent/"training/run_plan.json").read_text())
    pilot = json.loads((parent/"pilot_spec.json").read_text())
    settings = make_settings(plan["arguments"], args.mode)
    manifest_path = Path(settings.input_manifest)
    if sha256_file(manifest_path) != pilot["manifest_sha256"]:
        raise ValueError("Input manifest changed")
    manifest = load_manifest(manifest_path)
    task = next(t for t in manifest_tasks(manifest, manifest["expression"]["ordered_genes"]) if t["id"] == TASK)
    runner = load_frozen_runner(parent, plan)
    task_folder = parent/"training/tasks"/TASK
    task_hash = runner.digest([plan["settings_hash"], task])
    if json.loads((task_folder/"input_manifest.json").read_text())["signature"] != task_hash:
        raise ValueError("Parent task identity mismatch")
    paths = [parent/"training/run_plan.json", parent/"pilot_spec.json", parent/"baselines/completed.json", manifest_path]
    paths += [p for p in task_folder.rglob("*") if p.is_file()]
    parent_hashes = {str(p): sha256_file(p) for p in paths}
    source_names = ["run_paper_epoch_pilot.py", "summarize_paper_epoch_pilot.py", "continue_scientific_pilot.py",
                    "revision_metrics.py", "revision_data.py"]
    evidence_path = Path(__file__).parent/"configs/paper_epoch_evidence.json"
    spec = {"parent": str(parent), "task_id": TASK, "direction": DIRECTION, "mode": args.mode,
            "settings": vars(settings), "evaluation_epochs": [100, 300, 500, 750, 1000],
            "autoencoder_epochs": 1000, "flow_epochs": 1000,
            "autoencoder_initialization": "continue_from_100" if args.mode == "epochs_only" else "fresh",
            "flow_initialization": "fresh_with_original_matched_seeds_after_AE_training",
            "parent_artifact_hashes": parent_hashes, "parent_source_hashes": plan["source_hashes"],
            "source_hashes": {n: sha256_file(Path(__file__).parent/n) for n in source_names},
            "epoch_evidence": json.loads(evidence_path.read_text()),
            "interpretation": "Development epoch check, not exact reproduction of submitted results"}
    signature = runner.digest(spec)
    spec["signature"] = signature
    out.mkdir(exist_ok=True, parents=True)
    if (out/"run_spec.json").exists():
        if json.loads((out/"run_spec.json").read_text()) != spec:
            raise ValueError("Settings, source or parent changed; refusing resume")
    else:
        runner.atomic_json(spec, out/"run_spec.json")
        (out/"source_snapshot").mkdir()
        for name in source_names:
            shutil.copyfile(Path(__file__).parent/name, out/"source_snapshot"/name)
    if (out/"completed.json").exists():
        from summarize_paper_epoch_pilot import summarize
        summarize(out)
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out/"training.log")])
    import torch
    from models import Flow
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required to preserve parent device type")
    device = torch.device("cuda")
    for name in ("SIGTERM", "SIGINT"):
        signal.signal(getattr(signal, name), runner.request_stop)
    logging.info("Checking expression file and loading the single selected task")
    verify_expression(manifest, Path(settings.cmap_file))
    first_column = pd.read_csv(settings.cmap_file, nrows=0).columns[0]
    cmap = pd.read_csv(settings.cmap_file, usecols=[first_column]+task["genes_1"]+task["genes_2"], index_col=0)
    cmap.index = cmap.index.astype(str)
    arrays = runner.task_arrays(cmap, task)
    del cmap
    tensors = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in arrays[:2]]
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:
        ae = []
        for domain in (1, 2):
            seed = runner.derived_seed(settings.seed, TASK, "fixed_original", "ae", domain)
            child_signature = runner.digest([signature, "ae", domain])
            checkpoint = out/"autoencoders"/f"domain{domain}.pt"
            if not checkpoint.exists() and args.mode == "epochs_only":
                source = task_folder/"autoencoders/fixed_original"/f"domain{domain}.pt"
                old_signature = runner.digest([task_hash, "fixed_original", domain, seed])
                fork_checkpoint(source, checkpoint, old_signature, child_signature, 100)
                shutil.copyfile(source.with_suffix(".history.json"), checkpoint.with_suffix(".history.json"))
            model = runner.train_autoencoder(settings, tensors[domain-1], domain, seed, checkpoint,
                                              child_signature, device, settings.batch_size)
            ae.append(model)
            logging.info("AE domain %s complete at 1000 epochs", domain)
        ae_hashes = {str(p): sha256_file(p) for p in (out/"autoencoders").glob("*.pt")}
        with torch.no_grad():
            latents = [model["encoder"](x.double()).detach() for model, x in zip(ae, tensors)]
        # The old flow weights are not compatible with the newly trained AEs.
        flow_seed = runner.derived_seed(runner.derived_seed(settings.seed, TASK, "flow", 0), DIRECTION)
        for stage in STAGES:
            folder = out/stage
            folder.mkdir(exist_ok=True)
            checkpoint = folder/"flow_2to1.pt"
            with np.load(task_folder/stage/"repeat_00/permutations.npz", allow_pickle=False) as values:
                permutation = values[f"domain{settings.transact_permute_domain}"].copy() if stage == "transact_only" else None
            child_signature = runner.digest([signature, "flow", stage])
            for epoch in spec["evaluation_epochs"]:
                destination = folder/f"epoch_{epoch}"
                if (destination/"completed.json").exists():
                    continue
                settings.flow_epochs = epoch
                flow = runner.train_flow(settings, *tensors, *latents, DIRECTION, flow_seed, checkpoint,
                                         child_signature, device, settings.batch_size, permutation)
                destination.mkdir(exist_ok=True)
                shutil.copyfile(checkpoint, destination/"flow.pt")
                score_checkpoint(runner, settings, ae, flow, arrays, task, destination, epoch, stage, device)
                del flow
                logging.info("Saved %s flow epoch %s predictions", stage, epoch)
        for path, expected in {**parent_hashes, **ae_hashes}.items():
            if sha256_file(Path(path)) != expected:
                raise AssertionError(f"Frozen artifact changed: {path}")
        runner.atomic_json({"parent_artifacts_unchanged": True, "AEs_frozen_during_flow_training": True,
                            "ae_checkpoint_hashes": ae_hashes, "flow_seed": flow_seed,
                            "training_evaluation_seconds_this_invocation": time.monotonic()-started,
                            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}, out/"completed.json")
        from summarize_paper_epoch_pilot import summarize
        summarize(out)
    except runner.StopRequested:
        logging.info("Checkpoint saved; repeat the unchanged command with --resume")
        raise SystemExit(99)


if __name__ == "__main__":
    main()
