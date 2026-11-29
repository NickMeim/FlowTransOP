"""Check Wave B completion and export the matched held-out results."""
import argparse
import json
import os
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "preprocessing/preprocessed_data/revision_inputs_v1"
OUTPUT = ROOT / "results/revision_wave_b"
sys.path.insert(0, str(ROOT / "revisions"))
from audit_revision_inputs import sha256_file


def jobs(wave):
    return json.loads((INPUTS / f"wave_{wave}_jobs.json").read_text())


def completed(root, row, manifest_hash, expression_hash):
    task = row["task_id"]
    folder = root / "training" / task
    marker = folder / "completed.json"
    if not marker.is_file():
        return None
    mark = json.loads(marker.read_text())
    config = json.loads((folder / "launch_config.json").read_text())
    if (mark["task_id"] != task or mark["mode"] != "training" or config["task"] != row
            or config["manifest_sha256"] != manifest_hash or config["expression_sha256"] != expression_hash):
        raise ValueError(f"Unexpected task identity or input provenance for {task}")
    baseline = folder / "baselines" / Path(mark["baseline_outputs"]).name
    required = (folder / "flow/baseline_metrics.csv", baseline / "metrics.csv", baseline / "completed.json")
    if not all(path.is_file() for path in required):
        raise ValueError(f"Missing result in a completed task: {task}")
    return folder, baseline


def compact_archive(path, records):
    if path.exists():
        raise FileExistsError(path)
    partial = path.with_name(path.name + ".partial")
    used = ["completed.json", "launch_config.json", "runtime_environment.json", "component_timing.jsonl",
            "flow/baseline_metrics.csv", "flow/run_plan.json", "flow/runtime.json"]
    with partial.open("xb") as handle, tarfile.open(fileobj=handle, mode="w:gz", compresslevel=1) as archive:
        for name in ["manifest.json", "wave_a_jobs.json", "wave_b_jobs.json"]:
            archive.add(INPUTS / name, arcname=f"revision_inputs_v1/{name}")
        for folder, baseline in records:
            task = folder.name
            files = [folder / name for name in used]
            files.extend(baseline / name for name in ["completed.json", "metrics.csv", "run_plan.json"])
            files.extend([baseline / task / "task.json", baseline / task / "training_alignment.npz"])
            for direction in ["1to2", "2to1"]:
                files.extend(baseline / task / f"{direction}_{name}.npz"
                             for name in ["weights", "training_reference_weighted_predictions"])
                for method in ["reference", "shuffled_x"]:
                    trial = folder / "flow/tasks" / task / method / "repeat_00"
                    files.append(trial / f"{direction}_test_original_inputs_and_targets_expression.npz")
            for file in files:
                archive.add(file, arcname=f"training/{task}/{file.relative_to(folder).as_posix()}")
    os.rename(partial, path)
    print(f"Exported {len(records)} tasks to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave-a-root", type=Path, help="Verify the 480 completed Wave A tasks from this results directory")
    parser.add_argument("--missing-indices", action="store_true", help="Print a comma-separated Slurm array for unfinished Wave B tasks")
    parser.add_argument("--archive", type=Path, help="Export a .tar.gz of the completed held-out results when all 640 jobs are done")
    args = parser.parse_args()
    manifest = INPUTS / "manifest.json"
    manifest_hash = sha256_file(manifest)
    expression_hash = json.loads(manifest.read_text())["expression"]["sha256"]
    if args.wave_a_root:
        a = jobs("a")
        count = sum(completed(args.wave_a_root, row, manifest_hash, expression_hash) is not None for row in a)
        if count != len(a):
            parser.error(f"Wave A root has {count}/{len(a)} completed tasks. Check the results path.")
        print(f"Wave A: {count}/{len(a)} completed tasks verified")
    b = jobs("b")
    records = [completed(OUTPUT, row, manifest_hash, expression_hash) for row in b]
    missing = [i for i, result in enumerate(records) if result is None]
    if args.missing_indices:
        print(",".join(map(str, missing)))
    else:
        print(f"Wave B: {len(b) - len(missing)}/{len(b)} completed tasks")
    if args.archive:
        if missing:
            parser.error("Wait for all Wave B jobs to complete before exporting.")
        compact_archive(args.archive, records)


if __name__ == "__main__":
    main()
