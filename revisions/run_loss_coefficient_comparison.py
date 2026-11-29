"""Compare structural loss weights on the saved PC3 and MCF7 pilot tasks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "revisions/runs"
OUTPUT = RUNS / "structural_loss_comparison_v1"
SOURCES = {
    "PC3": RUNS / "paper_hard_pc3_v1",
    "MCF7": RUNS / "mcf7_fold1_paper_v1/training",
}
FOLDS = {"PC3": 0, "MCF7": 1}
PREDICTIONS = "2to1_test_original_inputs_and_targets_expression.npz"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference(run, task_id):
    return run / "tasks" / task_id / "reference/repeat_00"


def train(cell):
    sys.path.insert(0, str(ROOT / "learning"))
    import TRANSACTrandomBaselineScript as runner
    from audit_revision_inputs import sha256_file
    from revision_data import load_manifest, verify_expression

    source = SOURCES[cell]
    plan = read_json(source / "run_plan.json")
    settings = plan["arguments"].copy()
    task_id, = settings["task_ids"]
    if (settings["conditional_flow_lambda"], settings["flow_epochs"], settings["ae_epochs"], settings["directions"]) != (0.01, 1000, 1000, ["2to1"]):
        raise ValueError("The saved comparator has unexpected settings")
    original_trial = reference(source, task_id)
    if read_json(original_trial / "flow_2to1.history.json")[-1]["epoch"] != settings["flow_epochs"]:
        raise ValueError("The saved comparator did not complete its training")
    for name, expected in plan["source_hashes"].items():
        path = ROOT / name if name.startswith("revisions/") else ROOT / "learning" / name
        if sha256_file(path) != expected:
            raise ValueError(f"Training implementation differs from the saved comparator: {name}")
    for name in ("cmap_file", "input_manifest", "data_root", "gene_manifest"):
        if settings.get(name) is not None:
            settings[name] = ROOT / settings[name]
    manifest = load_manifest(settings["input_manifest"])
    verify_expression(manifest, settings["cmap_file"])
    tasks = runner.build_tasks(runner.parse_args([], defaults=settings), runner.np.asarray(manifest["expression"]["ordered_genes"]))
    task, = tasks
    task_hash = runner.digest([plan["settings_hash"], task])
    if read_json(original_trial / "completed.json")["signature"] != runner.digest([task_hash, "reference", 0]):
        raise ValueError("Saved reference does not match the sample and feature manifest")
    output = OUTPUT / cell
    output.mkdir(parents=True, exist_ok=True)
    ae_dir = source / "tasks" / task_id / "autoencoders/fixed_original"
    ae_paths = {f"domain{domain}.pt": ae_dir / f"domain{domain}.pt" for domain in (1, 2)}
    ae_signatures = {
        f"domain{domain}.pt": runner.digest([task_hash, "fixed_original", domain,
            runner.derived_seed(settings["seed"], task_id, "fixed_original", "ae", domain)])
        for domain in (1, 2)
    }
    provenance = {
        "reference_run": str(source), "reference_run_plan_sha256": sha256_file(source / "run_plan.json"),
        "task_id": task_id, "expression_sha256": manifest["expression"]["sha256"],
        "new_structural_coefficient": 0.001, "fixed_autoencoder_sha256": {n: sha256_file(p) for n,p in ae_paths.items()},
        "comparison_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    provenance_path = output / "comparison_provenance.json"
    if provenance_path.exists() and read_json(provenance_path) != provenance:
        raise ValueError("Comparison provenance changed. Keep prior output separate.")
    runner.atomic_json(provenance, provenance_path)
    restore = runner.restore_training
    def restore_with_fixed_autoencoders(path, model, optimizer, scheduler, signature, device, resume):
        if path.parent.name != "fixed_original":
            return restore(path, model, optimizer, scheduler, signature, device, resume)
        epochs = restore(ae_paths[path.name], model, optimizer, scheduler, ae_signatures[path.name], device, True)
        if epochs != settings["ae_epochs"]:
            raise ValueError("Expected a completed fixed autoencoder")
        return epochs
    runner.restore_training = restore_with_fixed_autoencoders
    settings.update(conditional_flow_lambda=0.001, baselines=["reference"], output_dir=output,
                    resume=1, log_every=100, dry_run=False)
    runner.main([], defaults=settings)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from revision_metrics import axis_correlations, correlation

    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharey=True)
    titles = ["Per gene", "Per sample", "Per sample, gene means removed"]
    colors = ["#176b8c", "#bd6827"]
    rows = []
    for i, (cell, source) in enumerate(SOURCES.items()):
        task_id, = read_json(source / "run_plan.json")["arguments"]["task_ids"]
        original = None
        for j, (coefficient, run) in enumerate([(0.001, OUTPUT / cell), (0.01, source)]):
            trial = reference(run, task_id)
            if read_json(trial / "flow_2to1.history.json")[-1]["epoch"] != 1000 or not (trial / "completed.json").is_file():
                raise ValueError("Only completed 1,000-epoch fits can enter the plot")
            with np.load(trial / PREDICTIONS) as f:
                observed = {k: f[k] for k in ("observed", "sample_ids", "genes", "training_target_mean")}
                pred = f["predicted"].astype(float)
            if original is None:
                original = observed
            else:
                for k, a in observed.items():
                    np.testing.assert_array_equal(a, original[k])
            truth = observed["observed"].astype(float)
            center = observed["training_target_mean"]
            r_gene = axis_correlations(pred, truth, 0)
            r_sample = axis_correlations(pred, truth, 1)
            r_centered = axis_correlations(pred-center, truth-center, 1)
            rows.append(dict(cell=cell, fold=FOLDS[cell], coefficient=coefficient, n_samples=len(truth),
                             pooled_r=correlation(pred, truth), centered_pooled_r=correlation(pred-center, truth-center),
                             mean_gene_r=float(np.nanmean(r_gene)), rmse=float(np.sqrt(np.mean((pred-truth)**2)))))
            for ax, values in zip(axes[i], (r_gene, r_sample, r_centered)):
                values = values[np.isfinite(values)]
                jitter = np.random.default_rng(13).uniform(-0.11, 0.11, len(values))
                ax.scatter(j+jitter, values, s=8, alpha=0.23, color=colors[j], linewidths=0)
                ax.boxplot(values, positions=[j], widths=.36, showfliers=False, manage_ticks=False,
                           medianprops=dict(color="#111827", linewidth=1.8),
                           boxprops=dict(color=colors[j], linewidth=1.5), whiskerprops=dict(color=colors[j]),
                           capprops=dict(color=colors[j]))
        for j, ax in enumerate(axes[i]):
            ax.axhline(0, color="#7f8993", linestyle="--", linewidth=.8, zorder=0)
            ax.set(xlim=(-.45, 1.45), ylim=(-1.02, 1.02), xticks=[0, 1], xticklabels=["0.001", "0.01"])
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(titles[j], fontsize=11)
            if j == 0:
                ax.set_ylabel(f"{cell} fold {FOLDS[cell]}\nPearson r")
    fig.suptitle("Structural loss coefficient and held-out prediction accuracy", weight="bold", fontsize=15)
    fig.supxlabel("Structural loss coefficient", y=.082, fontsize=10)
    fig.text(.085,.025,"Random gene partition 0, direction 2 to 1. Each dot is a gene or held-out sample.\nCentered scores subtract the same training target gene means from predictions and observations.", fontsize=9)
    fig.tight_layout(rect=(0, .11, 1, .95))
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"coefficient_boxplots.{extension}", dpi=180)
    plt.close(fig)
    scores = pd.DataFrame(rows)
    scores.to_csv(OUTPUT / "coefficient_metrics.csv", index=False)
    print(scores.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=[*SOURCES, "plot"])
    action = parser.parse_args().action
    if action == "plot":
        plot()
    else:
        train(action)
