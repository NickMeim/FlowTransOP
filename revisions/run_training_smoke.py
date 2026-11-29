"""Bounded two-task training smoke and completed-run reuse verification.

Run with a Python environment containing torch and the research dependencies.
No full benchmark is launched. Short-run metrics are engineering diagnostics.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from audit_revision_inputs import prepare_output, sha256_file
from revision_data import load_manifest, manifest_tasks


def artifact_hashes(run):
    return {str(p.relative_to(run)): sha256_file(p)
            for p in sorted((run/"tasks").rglob("*")) if p.is_file()}


def verify(run, tasks, epochs):
    import torch
    expected_tasks = {t["id"]: t for t in tasks}
    checkpoints = sorted((run/"tasks").rglob("*.pt"))
    markers = sorted((run/"tasks").glob("*/*/repeat_00/completed.json"))
    predictions = sorted((run/"tasks").rglob("*_expression.npz"))
    if (len(checkpoints), len(markers), len(predictions)) != (12, 4, 16):
        raise AssertionError(f"Unexpected output counts: {len(checkpoints)}, {len(markers)}, {len(predictions)}")
    for p in checkpoints:
        state = torch.load(p, map_location="cpu", weights_only=False)
        if state["completed_epochs"] != epochs:
            raise AssertionError(f"Incomplete checkpoint: {p}")
        for key, tensor in state["model"].items():
            if not torch.isfinite(tensor).all():
                raise AssertionError(f"Nonfinite checkpoint tensor {key}: {p}")
    for p in predictions:
        task = expected_tasks[p.relative_to(run/"tasks").parts[0]]
        direction, split = p.name.split("_")[:2]
        ids = task["train_ids"] if split == "train" else task["test_ids"]
        genes = task["genes_2"] if direction == "1to2" else task["genes_1"]
        with np.load(p, allow_pickle=False) as data:
            if data["predicted"].shape != (len(ids), len(genes)):
                raise AssertionError(f"Wrong prediction dimensions: {p}")
            np.testing.assert_array_equal(data["sample_ids"], ids)
            np.testing.assert_array_equal(data["genes"], genes)
            if not np.isfinite(data["predicted"]).all() or not np.isfinite(data["observed"]).all():
                raise AssertionError(f"Nonfinite expression: {p}")
    rows = [r for p in markers for r in json.loads(p.read_text())["metrics"]]
    for task in tasks:
        if set(task["train_ids"]) & set(task["test_ids"]):
            raise AssertionError("Sample overlap")
        for direction in ("1to2", "2to1"):
            pair = [r for r in rows if r["cell"] == task["cell"] and r["iteration"] == task["iteration"]
                    and r["direction"] == direction and r["split"] == "test"]
            if len(pair) != 2 or pair[0]["flow_seed"] != pair[1]["flow_seed"]:
                raise AssertionError("Reference/permutation seeds are not matched")
    return {"checkpoint_count": len(checkpoints), "completion_markers": len(markers),
            "prediction_files": len(predictions), "metric_rows": len(rows),
            "finite_checkpoints_and_predictions": True, "sample_ids_and_gene_order_verified": True,
            "reference_permutation_flow_seeds_matched": True, "training_validation_sample_overlap": False}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    manifest = load_manifest(args.manifest)
    wanted = ["PC3_fold0_existing_random_iter0", "PC3_fold0_disjoint_rank1"]
    tasks = [t for t in manifest_tasks(manifest, manifest["expression"]["ordered_genes"]) if t["id"] in wanted]
    if len(tasks) != 2:
        raise ValueError("This bounded smoke expects the PC3 fold 0 random and disjoint-rank1 tasks")
    import torch
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --device cpu explicitly")
        torch.ones(2, device="cuda").sum().item()  # real device execution check
    out = prepare_output(args.out)
    run = out/"training"
    command = [sys.executable, "-u", str(root/"learning/TRANSACTrandomBaselineScript.py"),
               "--input_manifest", str(args.manifest.resolve()),
               "--cmap_file", manifest["expression"]["path"], "--task_ids", *wanted,
               "--baselines", "transact_only", "--n_permutations", "1", "--control_repeats", "1",
               "--matched_reference", "--directions", "1to2", "2to1",
               "--ae_epochs", "2", "--flow_epochs", "2", "--flow_steps", "2",
               "--batch_size", "256", "--eval_batch_size", "256", "--seed", "20261101",
               "--checkpoint_every", "1", "--log_every", "1", "--save_expression_predictions",
               "--device", args.device, "--output_dir", str(run.resolve())]
    specification = {"purpose": "engineering_smoke_only_not_scientific_evidence", "command": command,
                     "task_ids": wanted, "expected_autoencoder_fits": 4, "expected_directional_flow_fits": 8,
                     "epochs_each": 2, "solver_steps": 2, "preserved_sample_splits": True,
                     "manifest_sha256": sha256_file(args.manifest), "python": sys.executable,
                     "torch": torch.__version__, "device": args.device}
    (out/"smoke_spec.json").write_text(json.dumps(specification, indent=2)+"\n")
    started = time.monotonic()
    subprocess.run(command, cwd=root, check=True)
    first_runtime = json.loads((run/"runtime.json").read_text())
    verification = verify(run, tasks, 2)
    first_hashes = artifact_hashes(run)
    subprocess.run(command, cwd=root, check=True)
    if artifact_hashes(run) != first_hashes:
        raise AssertionError("Completed-run reuse modified task artifacts")
    verification.update(completed_run_reused_without_artifact_changes=True,
                        first_run_runtime=first_runtime, total_wall_seconds=time.monotonic()-started)
    (out/"verification.json").write_text(json.dumps(verification, indent=2)+"\n")
    (out/"REPORT.md").write_text("\n".join([
        "# Two-task training smoke", "", "**PASS — engineering check only.**", "",
        "Tasks: PC3 fold 0 existing random partition and disjoint correlation rank 1.",
        "Four autoencoders and eight directional flows completed two epochs each on the declared device.",
        "Reference and one pre-alignment-only permutation share autoencoders and matched flow seeds.",
        "Training/validation IDs are disjoint. All checkpoint tensors and prediction arrays are finite.",
        "All saved sample IDs, gene order and prediction dimensions match the input manifest.",
        "The completed command was rerun; all task artifacts remained byte-identical.", "",
        f"First run training/evaluation: {first_runtime['training_evaluation_seconds']:.2f} seconds (excludes input loading).",
        f"Peak allocated CUDA memory: {first_runtime['peak_cuda_allocated_bytes']} bytes.",
        f"Peak reserved CUDA memory: {first_runtime['peak_cuda_reserved_bytes']} bytes.", "",
        "See smoke_spec.json for the exact command and verification.json for checks.",
        "Metrics are not convergence results and cannot support performance or permutation-robustness claims.",
        "The legacy minibatch guidance remains unchanged; the new weighted baseline is a separate frozen-reference implementation.",
    ])+"\n", encoding="utf-8")
    print(f"Training smoke and completed-run reuse checks passed: {out}", flush=True)


if __name__ == "__main__":
    main()
