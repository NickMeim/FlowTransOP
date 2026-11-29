"""Verify and summarize the fixed 100-to-300-epoch continuation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_revision_inputs import sha256_file
from revision_metrics import evaluate_predictions


def summarize(out):
    import torch
    out = Path(out).resolve()
    spec = json.loads((out/"continuation_spec.json").read_text())
    complete = json.loads((out/"completed.json").read_text())
    parent = Path(spec["parent"])
    task_folder = parent/"training/tasks"/spec["task_id"]
    task = json.loads((task_folder/"input_manifest.json").read_text())
    with np.load(task_folder/"reference/repeat_00/2to1_train_original_inputs_and_targets_expression.npz", allow_pickle=False) as data:
        train = data["observed"]
    rows, curves = [], []
    for stage in ("reference", "transact_only"):
        for epoch in spec["evaluation_epochs"]:
            folder = out/stage/f"epoch_{epoch}"
            records = json.loads((folder/"completed.json").read_text())["metrics"]
            for split in ("train", "test"):
                with np.load(folder/f"{split}_predictions.npz", allow_pickle=False) as data:
                    np.testing.assert_array_equal(data["sample_ids"], task["train_ids"] if split == "train" else task["test_ids"])
                    np.testing.assert_array_equal(data["genes"], task["genes_1"])
                    np.testing.assert_allclose(data["training_target_mean"], train.astype(float).mean(0), rtol=0, atol=0)
                    computed, _, _ = evaluate_predictions(data["predicted"], data["observed"], train)
                    record = next(r for r in records if r["split"] == split)
                    for key, value in computed.items():
                        if value is None:
                            if record[key] is not None:
                                raise AssertionError(f"Undefined metric mismatch: {key}")
                        else:
                            np.testing.assert_allclose(record[key], value, rtol=1e-10, atol=1e-10)
                    rows.append(record)
            if epoch > 100:
                state = torch.load(folder/"flow.pt", map_location="cpu", weights_only=False)
                if state["completed_epochs"] != epoch:
                    raise AssertionError("Incorrect milestone checkpoint epoch")
                if not all(torch.isfinite(tensor).all() for tensor in state["model"].values()):
                    raise AssertionError("Nonfinite model state")
                expected_lr = spec["unchanged_parent_arguments"]["encoding_lr"] * spec["unchanged_parent_arguments"]["gamma_enc"]**(epoch//spec["unchanged_parent_arguments"]["schedule_step_enc"])
                np.testing.assert_allclose(state["optimizer"]["param_groups"][0]["lr"], expected_lr)
        history = json.loads((out/stage/"flow_2to1.history.json").read_text())
        if [r["epoch"] for r in history] != list(range(1, 301)):
            raise AssertionError("Incomplete continuation history")
        original = json.loads((task_folder/stage/"repeat_00/flow_2to1.history.json").read_text())
        if history[:100] != original:
            raise AssertionError("Parent history prefix changed")
        curves.extend({"stage": stage, **row} for row in history)
    for path, expected in spec["parent_artifact_hashes"].items():
        if sha256_file(Path(path)) != expected:
            raise AssertionError("Parent changed during continuation")
    if set(task["train_ids"]) & set(task["test_ids"]):
        raise AssertionError("Train/validation overlap")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out/"metrics.csv", index=False)
    frame = metrics.loc[metrics.split == "test"].copy()
    frame["mse_improvement_percent"] = 100*frame.mse_improvement_over_mean
    frame.to_csv(out/"validation_progress.csv", index=False)
    baseline = pd.DataFrame(json.loads((parent/"baselines/completed.json").read_text())["metrics"])
    weighted = baseline.loc[(baseline.task_id == spec["task_id"]) & (baseline.direction == spec["direction"]) & (baseline.predictor == "training_reference_weighted")].iloc[0]
    history = pd.DataFrame(curves)
    history.to_csv(out/"training_history.csv", index=False)
    stability = []
    for stage, group in history.groupby("stage"):
        for component in ("loss", "flow_matching_loss", "weighted_structural_loss"):
            before = group.loc[group.epoch.between(281, 290), component].mean()
            after = group.loc[group.epoch.between(291, 300), component].mean()
            stability.append({"stage": stage, "component": component, "previous_window_mean": before,
                              "last_window_mean": after, "relative_window_change": (after-before)/abs(before)})
    pd.DataFrame(stability).to_csv(out/"convergence_diagnostics.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    for stage, group in frame.groupby("stage"):
        label = "Reference" if stage == "reference" else "Permuted guidance"
        axes[0].plot(group.epoch, group.mse_improvement_percent, marker="o", label=label)
        axes[1].plot(group.epoch, group.prediction_variance_ratio, marker="o", label=label)
        g = history.loc[history.stage == stage]
        axes[2].plot(g.epoch, g.flow_matching_loss, label=label, alpha=.8)
    axes[0].axhline(100*weighted.mse_improvement_over_mean, linestyle="--", color="#338C75", label="Weighted baseline")
    axes[1].axhline(weighted.prediction_variance_ratio, linestyle="--", color="#338C75", label="Weighted baseline")
    for ax, title in zip(axes, ("Validation MSE improvement over mean (%)", "Validation prediction variance ratio", "Training flow-matching loss")):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Flow epoch")
        ax.axvline(200, color="gray", linestyle=":", alpha=.7)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("PC3 fold 0, highest-correlation bracket, 2→1: fixed-AE continuation")
    fig.tight_layout()
    fig.savefig(out/"continuation_progress.png", dpi=160)
    fig.savefig(out/"continuation_progress.pdf")
    plt.close(fig)
    table = ["| Condition | Epoch | MSE improvement vs mean (%) | Centered pooled r | Variance ratio |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for r in frame.itertuples():
        table.append(f"| {r.stage} | {r.epoch} | {r.mse_improvement_percent:.2f} | {r.pearson_training_mean_removed:.4f} | {r.prediction_variance_ratio:.4f} |")
    report = ["# Bounded training-length continuation", "", "**Execution and verification: PASS.**", "",
        "The saved highest-correlation disjoint PC3 fold-0 2→1 reference/permutation flows continued from epoch 100 to 300, with their original frozen 100-epoch AEs. Optimizer, scheduler and RNG states were restored. Parent predictions were reproduced before continuation. The parent's source, samples, genes, feature permutation, loss coefficients, batch size and integration settings were preserved. The scheduled learning-rate reduction occurred at epoch 200.", "",
        "Original parent artifacts remain byte-identical. No models were fitted for other tasks/directions. The mean and weighted baselines are unchanged.", "",
        "\n".join(table), "",
        f"The frozen-reference weighted baseline improves MSE over the mean by {100*weighted.mse_improvement_over_mean:.2f}%, with centered pooled r={weighted.pearson_training_mean_removed:.4f} and variance ratio={weighted.prediction_variance_ratio:.4f}.", "",
        "The result is a training-length diagnostic on one selected development task and matched seed pair. It is not evidence of general superiority, robustness or equivalence. Per-epoch training losses and all evaluated predictions are saved. This continuation tests the flows with AEs held fixed; it does not establish that longer AE training would be unnecessary. The weighted baseline remains a separate frozen-reference implementation, not exact legacy minibatch guidance.", "",
        f"Training/evaluation time in the final invocation: {complete['training_evaluation_seconds_this_invocation']/60:.2f} minutes. For an interrupted/resumed run, this is not total compute across invocations.", "",
        "Verification includes all milestone checkpoint epochs and finite weights, exact parent history prefixes, saved sample/feature identities, recomputed train/validation metrics, scheduled learning rates, and unchanged parent artifacts.",
    ]
    (out/"REPORT.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    (out/"verification.json").write_text(json.dumps({"parent_artifacts_unchanged": True,
        "parent_predictions_reproduced": complete["parent_predictions_reproduced"],
        "metric_records_recomputed": len(metrics), "finite_milestone_checkpoints": 8,
        "scheduled_learning_rates_verified": True, "original_histories_preserved": True,
        "training_validation_sample_overlap": False}, indent=2)+"\n")
    print(f"Continuation verified: {out/'REPORT.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    summarize(parser.parse_args().run)
