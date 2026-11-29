"""Verify a completed bounded pilot and report descriptive metrics/convergence."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from audit_revision_inputs import sha256_file
from revision_data import load_manifest, manifest_tasks
from revision_metrics import evaluate_predictions
from run_training_smoke import verify


METRICS = ["mse_improvement_over_mean", "pearson_training_mean_removed",
           "pearson_per_sample_training_mean_removed", "pearson_flat", "rmse",
           "prediction_variance_ratio"]


def window_diagnostic(values, window, threshold):
    values = np.asarray(values, dtype=float)
    if len(values) < 2*window or not np.isfinite(values).all():
        raise ValueError("Need two complete finite windows")
    before, last = values[-2*window:-window], values[-window:]
    change = (last.mean()-before.mean())/max(abs(before.mean()), 1e-12)
    return {"previous_window_mean": float(before.mean()), "last_window_mean": float(last.mean()),
            "relative_window_change": float(change), "last_window_sd": float(last.std()),
            "within_stability_threshold": bool(abs(change) <= threshold)}


def markdown_table(frame):
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            return "undefined" if not np.isfinite(value) else f"{value:.4f}"
        return str(value)
    return "\n".join(["| "+" | ".join(map(str, frame.columns))+" |",
                      "| "+" | ".join(["---"]*len(frame.columns))+" |"]+
                     ["| "+" | ".join(fmt(v) for v in row)+" |" for row in frame.itertuples(index=False, name=None)])


def reconstruction_diagnostic(run, tasks):
    """Read saved AEs on CPU; this has access to the target and is NOT translation."""
    import torch
    torch.set_num_threads(2)
    snapshot = run/"source_snapshot/learning"
    sys.path.insert(0, str(snapshot))
    module_spec = importlib.util.spec_from_file_location("pilot_runner_snapshot", snapshot/"TRANSACTrandomBaselineScript.py")
    runner = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(runner)
    runner.torch = torch
    settings = argparse.Namespace(**json.loads((run/"training/run_plan.json").read_text())["arguments"])
    results = []
    destination = run/"reconstruction_diagnostics"
    destination.mkdir(exist_ok=True)
    for task in tasks:
        folder = run/"training/tasks"/task["id"]
        for domain, direction in ((1, "2to1"), (2, "1to2")):
            with np.load(folder/"reference/repeat_00"/(direction+"_test_original_inputs_and_targets_expression.npz"), allow_pickle=False) as data:
                truth, center, ids, genes = (data[key] for key in ("observed", "training_target_mean", "sample_ids", "genes"))
            with np.load(folder/"reference/repeat_00"/(direction+"_train_original_inputs_and_targets_expression.npz"), allow_pickle=False) as data:
                center = data["observed"].astype(np.float64).mean(axis=0)
            model = runner.make_autoencoder(settings, domain, truth.shape[1], torch.device("cpu"))
            state = torch.load(folder/"autoencoders/fixed_original"/f"domain{domain}.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            model.eval()
            with torch.no_grad():
                x = torch.as_tensor(truth, dtype=torch.double)
                prediction = model["decoder"](model["encoder"](x)).numpy()
            metrics, _, _ = evaluate_predictions(prediction, truth, center[None, :])
            results.append({"task_id": task["id"], "domain": domain, **metrics})
            np.savez_compressed(destination/f"{task['id']}_domain{domain}.npz", predicted=prediction,
                                observed=truth, sample_ids=ids, genes=genes, training_target_mean=center)
    result = pd.DataFrame(results)
    result.to_csv(run/"autoencoder_reconstruction.csv", index=False)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    run = args.run.resolve()
    spec = json.loads((run/"pilot_spec.json").read_text())
    config = spec["config"]
    if sha256_file(args.manifest) != spec["manifest_sha256"]:
        raise ValueError("Manifest differs from pilot specification")
    completion = json.loads((run/"training_and_baselines_complete.json").read_text())
    manifest = load_manifest(args.manifest)
    selected = set(config["task_ids"])
    tasks = [t for t in manifest_tasks(manifest, manifest["expression"]["ordered_genes"]) if t["id"] in selected]
    if len(tasks) != 2 or config["autoencoder_epochs"] != config["flow_epochs"]:
        raise ValueError("This verifier is restricted to the two-task, equal-epoch pilot")
    checks = verify(run/"training", tasks, config["flow_epochs"])
    training_plan = json.loads((run/"training/run_plan.json").read_text())
    for name, expected in training_plan["source_hashes"].items():
        relative = Path(name) if name.startswith("revisions/") else Path("learning")/name
        if sha256_file(run/"source_snapshot"/relative) != expected:
            raise AssertionError(f"Source snapshot differs from training provenance: {name}")
    checks["source_snapshot_matches_training_hashes"] = True
    baselines = pd.DataFrame(json.loads((run/"baselines/completed.json").read_text())["metrics"])
    flow = pd.read_csv(run/"training/baseline_metrics.csv")
    flow = flow.loc[flow.split == "test"].copy()
    if len(baselines) != 8 or len(flow) != 8:
        raise AssertionError("Incomplete comparison rows")
    flow["predictor"] = flow.baseline.map({"reference": "FlowTransOP reference", "transact_only": "FlowTransOP permuted guidance"})
    if flow.predictor.isna().any():
        raise AssertionError("Unexpected training condition")
    frames, recomputed_rows = [], []
    for task in tasks:
        for direction in config["directions"]:
            folder = run/"training/tasks"/task["id"]/"reference/repeat_00"
            stem = direction+"_test_original_inputs_and_targets_expression.npz"
            with np.load(folder/stem, allow_pickle=False) as data:
                truth, center = data["observed"], data["training_target_mean"]
            with np.load(folder/(direction+"_train_original_inputs_and_targets_expression.npz"), allow_pickle=False) as data:
                train_target = data["observed"]
            genes = task["genes_2"] if direction == "1to2" else task["genes_1"]
            for table, names in ((flow, ["reference", "transact_only"]),
                                 (baselines, ["target_training_mean", "training_reference_weighted"])):
                for name in names:
                    is_flow = name in ("reference", "transact_only")
                    path = (run/"training/tasks"/task["id"]/name/"repeat_00"/stem if is_flow else
                            run/"baselines"/task["id"]/(direction+"_"+name+"_predictions.npz"))
                    with np.load(path, allow_pickle=False) as data:
                        np.testing.assert_array_equal(data["sample_ids"], task["test_ids"])
                        np.testing.assert_array_equal(data["genes"], genes)
                        np.testing.assert_allclose(data["observed"], truth, rtol=1e-6, atol=1e-7)
                        np.testing.assert_allclose(data["training_target_mean"], center, rtol=1e-6, atol=1e-7)
                        # The pilot runner saves float32 input arrays/means but scores
                        # with float64 accumulation. Rebuild that exact scoring mean.
                        score_reference = train_target if is_flow else data["training_target_mean"][None, :]
                        computed, _, _ = evaluate_predictions(data["predicted"], data["observed"], score_reference)
                        key = "baseline" if is_flow else "predictor"
                        row = table.loc[(table.task_id == task["id"]) & (table.direction == direction) & (table[key] == name)]
                        if len(row) != 1:
                            raise AssertionError("Duplicate or missing comparison")
                        for metric in METRICS:
                            saved, actual = row.iloc[0][metric], computed[metric]
                            if actual is None:
                                if not pd.isna(saved):
                                    raise AssertionError("Undefined metric was replaced by a number")
                            else:
                                np.testing.assert_allclose(saved, actual, rtol=1e-9, atol=1e-10)
                        recomputed_rows.append({"task_id": task["id"], "direction": direction,
                                                "predictor": row.iloc[0]["predictor"], **computed})
                        frames.append(row[["task_id", "direction", "predictor"]+METRICS])
                        if not is_flow and name.endswith("weighted"):
                            with np.load(path.parent/(direction+"_weights.npz"), allow_pickle=False) as weights:
                                np.testing.assert_array_equal(weights["query_ids"], task["test_ids"])
                                np.testing.assert_array_equal(weights["reference_ids"], task["train_ids"])
                                w = weights["normalized_weights"]
                                if (w < 0).any() or not np.isfinite(w).all():
                                    raise AssertionError("Invalid weighted predictor weights")
                                reconstructed = w @ train_target
                                reconstructed[weights["fallback"]] = train_target.mean(0)
                                np.testing.assert_allclose(reconstructed, data["predicted"], rtol=1e-6, atol=1e-7)
    metrics = pd.concat(frames, ignore_index=True)
    metrics.to_csv(run/"validation_comparison.csv", index=False)
    pd.DataFrame(recomputed_rows).to_csv(run/"validation_metrics_recomputed.csv", index=False)
    checks.update(validation_metrics_recomputed_from_predictions=True,
                  baselines_and_flows_share_validation_truth_and_training_means=True,
                  weighted_predictions_reconstructed_from_training_references=True)
    differences = []
    for (task, direction), group in metrics.groupby(["task_id", "direction"]):
        group = group.set_index("predictor")
        differences.append({"task_id": task, "direction": direction,
            **{m+"_permuted_minus_reference": group.loc["FlowTransOP permuted guidance", m]-group.loc["FlowTransOP reference", m] for m in METRICS}})
    pd.DataFrame(differences).to_csv(run/"permutation_differences.csv", index=False)
    reconstruction = reconstruction_diagnostic(run, tasks)
    guidance = pd.DataFrame([{"task_id": task["id"], **json.loads((run/"training/tasks"/task["id"]/"transact_only/repeat_00/guidance_diagnostic.json").read_text())} for task in tasks])
    guidance.to_csv(run/"guidance_diagnostics.csv", index=False)

    histories = sorted((run/"training/tasks").rglob("*.history.json"))
    if len(histories) != 12:
        raise AssertionError("Expected all 12 training histories")
    convergence, series = [], []
    for path in histories:
        rows = json.loads(path.read_text())
        if [r["epoch"] for r in rows] != list(range(1, config["flow_epochs"]+1)):
            raise AssertionError(f"Incomplete epoch history: {path}")
        relative = path.relative_to(run/"training/tasks")
        task, model = relative.parts[0], "/".join(relative.parts[1:]).replace(".history.json", "")
        series.append((task, model, rows))
        for field in ("loss", "flow_matching_loss", "weighted_structural_loss"):
            if field in rows[0]:
                convergence.append({"task_id": task, "model": model, "component": field,
                    **window_diagnostic([r[field] for r in rows], config["convergence_diagnostic"]["window_epochs"],
                                        config["convergence_diagnostic"]["relative_window_change_threshold"])})
    diagnostics = pd.DataFrame(convergence)
    diagnostics.to_csv(run/"convergence_diagnostics.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), squeeze=False)
    for i, task in enumerate(config["task_ids"]):
        for current, model, rows in series:
            if current != task:
                continue
            epoch = [r["epoch"] for r in rows]
            if "autoencoders" in model:
                axes[i, 0].plot(epoch, [r["loss"] for r in rows], label=model.split("/")[-1])
            else:
                label = model.replace("/repeat_00/flow_", " ")
                for j, field in ((1, "flow_matching_loss"), (2, "weighted_structural_loss")):
                    axes[i, j].plot(epoch, [r[field] for r in rows], label=label, alpha=.8)
        for j, title in enumerate(("Autoencoder loss (includes L2)", "Flow-matching loss", "Weighted structural loss")):
            axes[i, j].set_title(task.replace("PC3_fold0_", "")+"\n"+title, fontsize=10)
            axes[i, j].set_xlabel("Epoch")
            axes[i, j].set_yscale("log")
            axes[i, j].grid(alpha=.2)
            axes[i, j].legend(fontsize=7)
    fig.suptitle("PC3 fold 0 development pilot: training trajectories")
    fig.tight_layout()
    fig.savefig(run/"training_curves.png", dpi=160)
    fig.savefig(run/"training_curves.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), squeeze=False)
    methods = ["target_training_mean", "training_reference_weighted", "FlowTransOP reference", "FlowTransOP permuted guidance"]
    labels = ["Mean", "Weighted", "Flow reference", "Flow permuted"]
    colors = ["#92989C", "#338C75", "#2864A0", "#C87C38"]
    for i, task in enumerate(config["task_ids"]):
        for j, direction in enumerate(config["directions"]):
            group = metrics.loc[(metrics.task_id == task) & (metrics.direction == direction)].set_index("predictor").loc[methods]
            axes[i, j].bar(labels, 100*group.mse_improvement_over_mean, color=colors)
            axes[i, j].axhline(0, color="black", linewidth=.7)
            axes[i, j].set_title(task.replace("PC3_fold0_", "")+" / "+direction, fontsize=10)
            axes[i, j].set_ylabel("MSE improvement over mean (%)")
            axes[i, j].grid(axis="y", alpha=.2)
    fig.suptitle("PC3 fold 0 development pilot: held-out prediction error\nOne seed/permutation; descriptive comparisons only")
    fig.tight_layout()
    fig.savefig(run/"validation_comparison.png", dpi=160)
    fig.savefig(run/"validation_comparison.pdf")
    plt.close(fig)
    unstable = diagnostics.loc[~diagnostics.within_stability_threshold]
    checks["complete_epoch_histories"] = len(histories)
    (run/"verification.json").write_text(json.dumps(checks, indent=2)+"\n")
    runtime = json.loads((run/"training/runtime.json").read_text())
    display = metrics.copy()
    display.task_id = display.task_id.str.replace("PC3_fold0_", "", regex=False)
    display["MSE improvement (%)"] = 100*display.mse_improvement_over_mean
    display = display[["task_id", "direction", "predictor", "MSE improvement (%)", "pearson_training_mean_removed", "pearson_per_sample_training_mean_removed", "pearson_flat", "prediction_variance_ratio"]]
    (run/"REPORT.md").write_text("\n".join([
        "# Limited PC3 development pilot", "", "Execution and output verification: **PASS**.", "",
        "Two PC3 fold-0 tasks; 1,174 training and 286 validation samples; 489 target genes per direction. Exact sample IDs are disjoint across training and validation in both domains. Shared condition labels are allowed.",
        "Four shared AEs and eight directional flows: reference and one pre-alignment-only permutation, with matched flow seeds. Each model trained for 100 epochs; ten midpoint integration steps. All other settings and source snapshots are saved in this folder.", "",
        "## Validation predictions", "",
        "Positive MSE improvement means lower error than the target-training-mean predictor. Negative means worse. Centered correlation removes each gene's target training mean from prediction and observation. Undefined correlation for the mean predictor is expected. Prediction variance ratio compares average across-sample gene variances.", "",
        markdown_table(display), "", "## Guidance and representation diagnostics", "",
        "The guidance comparison uses one fixed diagnostic batch per task. A change here refutes exact guidance invariance for this batch; one batch cannot establish robustness or characterize the whole training distribution.", "",
        markdown_table(guidance), "",
        "Target-domain AE reconstruction on validation samples is a representation diagnostic: it receives the target expression itself. It is not a translation baseline or a guaranteed ceiling on translation performance. No additional models were fitted.", "",
        markdown_table(reconstruction[["task_id", "domain", "mse_improvement_over_mean", "pearson_training_mean_removed", "pearson_per_sample_training_mean_removed"]]), "",
        "## Training-length diagnostic", "",
        f"Compare epochs 91–100 against 81–90: {len(unstable)} of {len(diagnostics)} loss-component trajectories change by more than 5% in their window means. This is a descriptive diagnostic, not proof of convergence or an early-stopping criterion.",
        "Inspect training_curves.png and convergence_diagnostics.csv. The scheduled learning-rate decay begins at epoch 200 and was therefore not reached in this 100-epoch pilot.", "",
        markdown_table(unstable[["task_id", "model", "component", "relative_window_change"]]) if len(unstable) else "All component window means fall within the declared threshold; this alone does not establish convergence.", "",
        "## Verification and resources", "",
        "Verified finite checkpoints/predictions, completed epochs, feature order and sample IDs; matched flow seeds; matching held-out truth/training means within input precision; recomputed reported metrics; reconstructed weighted predictions from training targets and saved weights.",
        "Post-training scoring correction: exactly constant vectors now have undefined correlations even when floating-point centering leaves tiny residuals. Corrected full metrics are in validation_metrics_recomputed.csv; original training/baseline outputs are preserved. This changes the mean predictor's gene-correlation labels/counts, not the primary MSE or centered-correlation comparisons. Training means were reconstructed from saved training observations using the scoring precision.",
        f"Training/evaluation: {runtime['training_evaluation_seconds']/60:.2f} minutes, excluding imports and input loading. Full baseline/training stages: {completion['elapsed_seconds']/60:.2f} minutes.",
        f"Peak PyTorch CUDA allocated/reserved memory: {runtime['peak_cuda_allocated_bytes']/2**20:.1f}/{runtime['peak_cuda_reserved_bytes']/2**20:.1f} MiB; this excludes context and other processes.", "",
        "## Interpretation limits", "",
        "One cell, one fold, one matched seed/permutation and two feature sets support descriptive development decisions only. No significance or robustness claim is justified. Development validation data are not an untouched final evaluation. The other brackets, folds, controls and ARCHS4 tasks remain unrun.",
        "The frozen training-reference weighted baseline is a separately implemented extension, not an exact reproduction of legacy minibatch guidance. Legacy guidance code is unchanged, including its documented ordering/centering concerns. This comparison does not by itself establish which transport step causes a difference, certify feature-mapping independence, or justify freezing the architecture.",
        "Historical cross-cell results and inputs were not changed or rerun. No full grid was launched.",
    ])+"\n", encoding="utf-8")
    source_names = ["summarize_scientific_pilot.py", "revision_metrics.py", "run_training_smoke.py", "revision_data.py"]
    analysis_sources = run/"analysis_source_snapshot"
    analysis_sources.mkdir(exist_ok=True)
    hashes = {}
    for name in source_names:
        source = Path(__file__).parent/name
        hashes[name] = sha256_file(source)
        (analysis_sources/name).write_bytes(source.read_bytes())
    (run/"analysis_provenance.json").write_text(json.dumps({"source_hashes": hashes,
        "original_training_and_baseline_outputs_preserved": True,
        "constant_correlation_labels_corrected_in_recomputed_metrics": True}, indent=2)+"\n")
    print(f"Pilot verified and summarized: {run/'REPORT.md'}")


if __name__ == "__main__":
    main()
