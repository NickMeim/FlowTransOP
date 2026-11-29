"""CPU mean/weighted baselines on explicitly selected frozen within-cell tasks."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from audit_revision_inputs import prepare_output, sha256_file
from revision_data import load_manifest, manifest_tasks, verify_expression, task_arrays
from revision_baselines import FrozenReferenceAlignment, mean_predictor, predict_weighted
from revision_metrics import evaluate_predictions


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--expression", type=Path, help="Optional relocated CSV with the same content hash")
    p.add_argument("--task-ids", nargs="+", required=True, help="Explicit IDs; no implicit full grid")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-pcs", type=int, default=75)
    p.add_argument("--n-pv", type=int, default=30)
    p.add_argument("--gamma", type=float, default=5e-4)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.out.exists():
        raise FileExistsError("Use a new output directory")
    FrozenReferenceAlignment(args.gamma, args.n_pcs, args.n_pv)  # validate configuration
    manifest = load_manifest(args.manifest)
    expression = args.expression or Path(manifest["expression"]["path"])
    verify_expression(manifest, expression)
    columns = pd.read_csv(expression, nrows=0, index_col=0).columns.astype(str).tolist()
    tasks = {t["id"]: t for t in manifest_tasks(manifest, columns)}
    if len(set(args.task_ids)) != len(args.task_ids) or not set(args.task_ids).issubset(tasks):
        raise ValueError("Unknown or duplicated task IDs")
    out = prepare_output(args.out)
    plan = {"manifest_sha256": sha256_file(args.manifest), "input_content_sha256": manifest["content_sha256"],
            "input_scope": manifest.get("scope", "unspecified"),
            "expression_sha256": manifest["expression"]["sha256"],
            "task_ids": args.task_ids, "gamma": args.gamma, "n_pcs": args.n_pcs, "n_pv": args.n_pv,
            "alignment": "frozen_training_reference_positional_rbf_v1",
            "legacy_minibatch_guidance_reproduction": False,
            "validation_targets_used_for_prediction": False,
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "source_hashes": {name: sha256_file(Path(__file__).parent/name) for name in
                              ("run_within_cell_baselines.py", "revision_baselines.py", "revision_data.py", "revision_metrics.py")},
            "dry_run": args.dry_run}
    (out/"run_plan.json").write_text(json.dumps(plan, indent=2)+"\n")
    if args.dry_run:
        print(f"Validated {len(args.task_ids)} tasks; no predictors fitted. {out}")
        return
    cmap = pd.read_csv(expression, index_col=0)
    cmap.index = cmap.index.astype(str)
    results = []
    started = time.monotonic()
    for task_id in args.task_ids:
        task = tasks[task_id]
        x1, x2, q1, q2 = task_arrays(cmap, task)
        folder = out/task_id
        folder.mkdir()
        # Match the domain orientation passed to the legacy guidance helper:
        # domain 2 is alignment source, domain 1 is alignment target.
        fit = FrozenReferenceAlignment(args.gamma, args.n_pcs, args.n_pv).fit(x2, x1)
        fit.save(folder/"training_alignment.npz")
        (folder/"task.json").write_text(json.dumps(task, indent=2)+"\n")
        for direction, query, truth, target, features, alignment_direction in (
                ("1to2", q1, q2, x2, task["genes_2"], "target_to_source"),
                ("2to1", q2, q1, x1, task["genes_1"], "source_to_target")):
            weighted, fallback, weights = predict_weighted(fit, query, target, alignment_direction)
            # Only now use validation target expression for scoring, never fitting/weighting.
            for name, prediction in (("target_training_mean", mean_predictor(target, len(query))),
                                     ("training_reference_weighted", weighted)):
                metrics, sample, gene = evaluate_predictions(prediction, truth, target)
                record = {"task_id": task_id, "direction": direction, "predictor": name,
                          "n_validation": len(query), "n_target_features": len(features),
                          "fallback_count": int(fallback.sum()) if name.endswith("weighted") else 0,
                          **metrics}
                results.append(record)
                stem = direction+"_"+name
                np.savez_compressed(folder/(stem+"_predictions.npz"), predicted=prediction, observed=truth,
                                    sample_ids=np.asarray(task["test_ids"]), genes=np.asarray(features),
                                    training_target_mean=target.mean(0))
                pd.DataFrame({"sample_id": task["test_ids"], **sample}).to_csv(folder/(stem+"_per_sample.csv"), index=False)
                pd.DataFrame({"gene": features, **gene}).to_csv(folder/(stem+"_per_gene.csv"), index=False)
            np.savez_compressed(folder/(direction+"_weights.npz"), normalized_weights=weights,
                                fallback=fallback, query_ids=np.asarray(task["test_ids"]),
                                reference_ids=np.asarray(task["train_ids"]))
    pd.DataFrame(results).to_csv(out/"metrics.csv", index=False)
    (out/"completed.json").write_text(json.dumps({"elapsed_seconds": time.monotonic()-started,
                                                "metrics": results}, indent=2, allow_nan=False)+"\n")
    print(f"Completed {len(args.task_ids)} tasks, both directions; no AEs/flows trained. {out}")


if __name__ == "__main__":
    main()
