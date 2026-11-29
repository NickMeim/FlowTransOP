"""Verify the 1000-epoch AE/flow development experiment and save its report."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_revision_inputs import sha256_file
from continue_scientific_pilot import load_frozen_runner
from revision_metrics import evaluate_predictions


def summarize(out):
    import torch
    out = Path(out).resolve()
    spec = json.loads((out/"run_spec.json").read_text())
    completion = json.loads((out/"completed.json").read_text())
    parent = Path(spec["parent"])
    task_folder = parent/"training/tasks"/spec["task_id"]
    task = json.loads((task_folder/"input_manifest.json").read_text())
    with np.load(task_folder/"reference/repeat_00/2to1_train_original_inputs_and_targets_expression.npz", allow_pickle=False) as data:
        train = data["observed"]
    rows, curves, rng_states = [], [], {}
    for stage in ("reference", "transact_only"):
        for epoch in spec["evaluation_epochs"]:
            folder = out/stage/f"epoch_{epoch}"
            state = torch.load(folder/"flow.pt", map_location="cpu", weights_only=False)
            if state["completed_epochs"] != epoch or not all(torch.isfinite(t).all() for t in state["model"].values()):
                raise AssertionError("Invalid flow milestone")
            expected_lr = spec["settings"]["encoding_lr"]*spec["settings"]["gamma_enc"]**(epoch//spec["settings"]["schedule_step_enc"])
            np.testing.assert_allclose(state["optimizer"]["param_groups"][0]["lr"], expected_lr)
            rng_states[(stage, epoch)] = {k: state[k] for k in ("python_rng", "numpy_rng", "torch_rng", "cuda_rng")}
            records = json.loads((folder/"completed.json").read_text())["metrics"]
            for split in ("train", "test"):
                with np.load(folder/f"{split}_predictions.npz", allow_pickle=False) as data:
                    ids = task["train_ids"] if split == "train" else task["test_ids"]
                    np.testing.assert_array_equal(data["sample_ids"], ids)
                    np.testing.assert_array_equal(data["genes"], task["genes_1"])
                    if data["predicted"].shape != (len(ids), len(task["genes_1"])):
                        raise AssertionError("Invalid prediction dimensions")
                    computed, _, _ = evaluate_predictions(data["predicted"], data["observed"], train)
                    row = next(r for r in records if r["split"] == split)
                    for key, value in computed.items():
                        if value is None:
                            if row[key] is not None:
                                raise AssertionError("Undefined metric mismatch")
                        else:
                            np.testing.assert_allclose(row[key], value, rtol=1e-10, atol=1e-10)
                    rows.append(row)
        history = json.loads((out/stage/"flow_2to1.history.json").read_text())
        if [r["epoch"] for r in history] != list(range(1, 1001)):
            raise AssertionError("Incomplete flow history")
        curves.extend({"stage": stage, **r} for r in history)
    for epoch in spec["evaluation_epochs"]:
        a, b = [rng_states[(s, epoch)] for s in ("reference", "transact_only")]
        if not (a["python_rng"] == b["python_rng"] and
                all(np.array_equal(x,y) for x,y in zip(a["numpy_rng"], b["numpy_rng"])) and
                torch.equal(a["torch_rng"], b["torch_rng"]) and
                len(a["cuda_rng"]) == len(b["cuda_rng"]) and
                all(torch.equal(x,y) for x,y in zip(a["cuda_rng"], b["cuda_rng"]))):
            raise AssertionError("Unmatched reference/permutation RNG state")
    runner = load_frozen_runner(parent, json.loads((parent/"training/run_plan.json").read_text()))
    settings = argparse.Namespace(**spec["settings"])
    torch.set_num_threads(2)
    ae_metrics = []
    for domain, direction in ((1, "2to1"), (2, "1to2")):
        checkpoint = out/"autoencoders"/f"domain{domain}.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["completed_epochs"] != 1000 or not all(torch.isfinite(t).all() for t in state["model"].values()):
            raise AssertionError("Invalid AE checkpoint")
        history = json.loads(checkpoint.with_suffix(".history.json").read_text())
        if [r["epoch"] for r in history] != list(range(1,1001)):
            raise AssertionError("Incomplete AE history")
        if spec["mode"] == "epochs_only":
            original = json.loads((task_folder/"autoencoders/fixed_original"/f"domain{domain}.history.json").read_text())
            if history[:100] != original:
                raise AssertionError("AE parent history changed")
        with np.load(task_folder/"reference/repeat_00"/f"{direction}_train_original_inputs_and_targets_expression.npz", allow_pickle=False) as data:
            train_domain = data["observed"]
        with np.load(task_folder/"reference/repeat_00"/f"{direction}_test_original_inputs_and_targets_expression.npz", allow_pickle=False) as data:
            truth = data["observed"]
        model = runner.make_autoencoder(settings, domain, truth.shape[1], torch.device("cpu"))
        model.load_state_dict(state["model"])
        model.eval()
        with torch.no_grad():
            x = torch.as_tensor(truth, dtype=torch.double)
            pred = model["decoder"](model["encoder"](x)).numpy()
        metrics, _, _ = evaluate_predictions(pred, truth, train_domain)
        ae_metrics.append({"domain": domain, **metrics})
    for path, expected in {**spec["parent_artifact_hashes"], **completion["ae_checkpoint_hashes"]}.items():
        if sha256_file(Path(path)) != expected:
            raise AssertionError("A preserved artifact changed")
    if set(task["train_ids"]) & set(task["test_ids"]):
        raise AssertionError("Training/validation overlap")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out/"metrics.csv", index=False)
    frame = metrics.loc[metrics.split == "test"].copy()
    frame.to_csv(out/"validation_progress.csv", index=False)
    pd.DataFrame(ae_metrics).to_csv(out/"AE_reconstruction_metrics.csv", index=False)
    history = pd.DataFrame(curves)
    history.to_csv(out/"flow_history.csv", index=False)
    baseline = pd.DataFrame(json.loads((parent/"baselines/completed.json").read_text())["metrics"])
    weighted = baseline.loc[(baseline.task_id == spec["task_id"]) & (baseline.direction == spec["direction"]) & (baseline.predictor == "training_reference_weighted")].iloc[0]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7))
    for stage, group in frame.groupby("stage"):
        label = "Reference" if stage == "reference" else "Permuted guidance"
        axes[0].plot(group.epoch, 100*group.mse_improvement_over_mean, marker="o", label=label)
        axes[1].plot(group.epoch, group.prediction_variance_ratio, marker="o", label=label)
        g = history.loc[history.stage == stage]
        axes[2].plot(g.epoch, g.flow_matching_loss, label=label, alpha=.75)
    axes[0].axhline(100*weighted.mse_improvement_over_mean, linestyle="--", color="green", label="Weighted baseline")
    axes[1].axhline(weighted.prediction_variance_ratio, linestyle="--", color="green", label="Weighted baseline")
    for ax, title in zip(axes, ("Validation MSE reduction versus mean (%)", "Validation prediction variance ratio", "Training flow-matching loss")):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Flow epoch")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("PC3 disjoint-rank1, 2→1: 1000-epoch AEs and 1000-epoch flows")
    fig.tight_layout()
    fig.savefig(out/"progress.png", dpi=160)
    fig.savefig(out/"progress.pdf")
    plt.close(fig)
    table = ["| Condition | Flow epoch | MSE reduction vs mean (%) | Centered pooled r | Variance ratio |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for row in frame.itertuples():
        table.append(f"| {row.stage} | {row.epoch} | {100*row.mse_improvement_over_mean:.2f} | {row.pearson_training_mean_removed:.4f} | {row.prediction_variance_ratio:.4f} |")
    report = ["# 1000-epoch AE/flow development check", "", "**Execution and verification: PASS.**", "",
        f"Configuration mode: {spec['mode']}. Batch size {settings.batch_size}; structural coefficient {settings.conditional_flow_lambda}; 1000 epochs per AE and per flow. Two AEs and two flows, one PC3 fold-0 task, direction 2→1. The flows were trained afresh with matched original seeds after the AEs reached 1000 epochs. Original flow weights were not reused in the changed latent spaces.", "",
        "The manuscript and original bracket code support 1000 epochs for AEs and flows. The manuscript lists structural coefficient 0.001; the supplied launcher specifies 0.01. Historical execution is not established solely by a launcher. This is a revised development task, not exact reproduction of submitted results.", "",
        "\n".join(table), "",
        f"Unchanged training-only weighted baseline: {100*weighted.mse_improvement_over_mean:.2f}% MSE reduction versus the mean, centered pooled r={weighted.pearson_training_mean_removed:.4f}.", "",
        "AE reconstruction receives the target profile itself and is not translation performance. Reconstruction metrics are saved in AE_reconstruction_metrics.csv.", "",
        "One task, direction and matched seed pair cannot establish general performance, convergence or feature-order independence. The weighted predictor is a separate frozen-reference extension, not exact legacy minibatch guidance. All intermediate evaluation points are retained; the planned endpoint is 1000 epochs.", "",
        f"Training/evaluation time in this final invocation: {completion['training_evaluation_seconds_this_invocation']/60:.2f} minutes (not total compute if resumed across invocations).",
        "Verified finite AE/flow checkpoints, epochs, scheduled flow learning rates, complete histories, matching RNG states at milestones, sample/feature identities, recomputed metrics and unchanged parent/frozen-AE artifacts."]
    (out/"REPORT.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    (out/"verification.json").write_text(json.dumps({"autoencoders_at_1000_epochs":2,"flow_milestones_verified":10,
        "metric_rows_recomputed":len(metrics),"matched_rng_states_at_all_milestones":True,
        "parent_and_frozen_ae_artifacts_unchanged":True,"training_validation_sample_overlap":False},indent=2)+"\n")
    print(f"1000-epoch experiment verified: {out/'REPORT.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    summarize(parser.parse_args().run)
