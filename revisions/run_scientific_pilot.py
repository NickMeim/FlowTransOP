"""Run the explicitly bounded L1000 development pilot and requested baselines."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from audit_revision_inputs import prepare_output, sha256_file
from revision_data import load_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent/"configs/pilot_l1000.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    config = json.loads(args.config.read_text())
    manifest = load_manifest(args.manifest)
    out = prepare_output(args.out)
    commands = [
        [sys.executable, "-u", str(root/"revisions/run_within_cell_baselines.py"),
         "--manifest", str(args.manifest.resolve()), "--task-ids", *config["task_ids"],
         "--out", str(out/"baselines")],
        [sys.executable, "-u", str(root/"learning/TRANSACTrandomBaselineScript.py"),
         "--input_manifest", str(args.manifest.resolve()), "--cmap_file", manifest["expression"]["path"],
         "--task_ids", *config["task_ids"], "--baselines", "transact_only",
         "--n_permutations", str(config["matched_permutations"]), "--matched_reference",
         "--directions", *config["directions"], "--epochs", str(config["flow_epochs"]),
         "--ae_epochs", str(config["autoencoder_epochs"]), "--flow_epochs", str(config["flow_epochs"]),
         "--flow_steps", str(config["flow_steps"]), "--batch_size", str(config["batch_size"]),
         "--eval_batch_size", "256", "--seed", str(config["seed"]),
         "--conditional_flow_lambda", str(config["structural_coefficient"]),
         "--flow_lambda", str(config["flow_coefficient"]), "--encoding_lr", str(config["learning_rate"]),
         "--schedule_step_enc", str(config["learning_rate_decay_every_epochs"]),
         "--gamma_enc", str(config["learning_rate_decay_factor"]),
         "--latent_dim", str(config["latent_dim"]),
         "--encoder_1_hiddens", *map(str, config["encoder_hidden_sizes"]),
         "--encoder_2_hiddens", *map(str, config["encoder_hidden_sizes"]),
         "--decoder_1_hiddens", *map(str, config["decoder_hidden_sizes"]),
         "--decoder_2_hiddens", *map(str, config["decoder_hidden_sizes"]),
         "--checkpoint_every", "10", "--log_every", "10", "--save_expression_predictions",
         "--device", "cuda", "--output_dir", str(out/"training")],
    ]
    (out/"pilot_spec.json").write_text(json.dumps({"config": config, "commands": commands,
        "manifest_sha256": sha256_file(args.manifest), "config_sha256": sha256_file(args.config)}, indent=2)+"\n")
    snapshot = out/"source_snapshot"
    snapshot.mkdir()
    for folder, names in (("learning", ["TRANSACTrandomBaselineScript.py", "models.py", "trainingUtils.py", "transact_utility_gpu.py", "utility.py", "evaluationUtils.py"]),
                          ("revisions", ["run_scientific_pilot.py", "run_within_cell_baselines.py", "revision_data.py", "revision_metrics.py", "revision_baselines.py", "audit_revision_inputs.py"])):
        destination = snapshot/folder
        destination.mkdir()
        for name in names:
            (destination/name).write_bytes((root/folder/name).read_bytes())
    started = time.monotonic()
    for i, command in enumerate(commands, 1):
        print(f"Starting pilot stage {i}/{len(commands)}", flush=True)
        subprocess.run(command, cwd=root, check=True)
    (out/"training_and_baselines_complete.json").write_text(json.dumps({"elapsed_seconds": time.monotonic()-started}, indent=2)+"\n")
    print(f"Pilot training and baselines finished: {out}", flush=True)


if __name__ == "__main__":
    main()
