"""Run a frozen within-cell revision task and its matched controls on one GPU."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"benchmarks"))
from revision_data import load_manifest, manifest_tasks, verify_expression
from input_files import sha256_file
from revision_runtime import attach, append_record, training_minibatch_sizes


def command(row, manifest, expression, output, epochs):
    permutations = row["permutations"]
    stages = ["reference", "shuffled_x"]
    if permutations:
        stages = ["transact_only", "shuffled_x"]  # transact_only creates its matched reference.
    args = ["--input_manifest",str(manifest),"--cmap_file",str(expression),
        "--task_ids",row["task_id"],"--directions","1to2","2to1",
        "--baselines", *stages, "--n_permutations", str(max(1, permutations)), "--control_repeats", "1",
        "--epochs",str(epochs),"--ae_epochs",str(epochs),"--flow_epochs",str(epochs),
        "--batch_size","512","--seed","20261102","--conditional_flow_lambda","0.01",
        "--flow_lambda","1","--flow_steps","10","--eval_batch_size","512",
        "--checkpoint_every","25","--log_every","50","--save_expression_predictions",
        "--device","cuda","--resume","1","--output_dir",str(output)]
    if permutations:
        args.append("--fixed_flow_seed_across_permutations")
    return args


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",type=int,required=True)
    p.add_argument("--wave", choices=("a", "b"), default="a")
    p.add_argument("--mode",choices=("dry-run","smoke","train"),default="dry-run")
    p.add_argument("--inputs",type=Path,default=Path("../preprocessing/preprocessed_data/revision_inputs_v1"))
    p.add_argument("--expression",type=Path,default=Path("../preprocessing/preprocessed_data/CellPairs/cmap_all_genes_q1_tas03.csv"))
    p.add_argument("--output-root",type=Path)
    args=p.parse_args(argv)
    if args.output_root is None:
        output_name = "revision_wave_a_initial" if args.wave == "a" else "revision_wave_b"
        args.output_root = Path("../results") / output_name
    jobs=json.loads((args.inputs/f"wave_{args.wave}_jobs.json").read_text())
    if args.index<0 or args.index>=len(jobs):
        p.error(f"Index outside Wave {args.wave.upper()} task list")
    row=jobs[args.index]
    manifest_path=args.inputs/"manifest.json"
    manifest=load_manifest(manifest_path)
    verify_expression(manifest,args.expression)
    tasks={t["id"]:t for t in manifest_tasks(manifest,manifest["expression"]["ordered_genes"])}
    task=tasks[row["task_id"]]
    if row["n_train"]!=len(task["train_ids"]) or row["n_validation"]!=len(task["test_ids"]):
        raise ValueError("Task list differs from manifest")
    if row["permutations"] not in (0, 1, 10):
        raise ValueError("Unexpected guidance-order count in the frozen schedule")
    if args.wave == "b" and row["permutations"] != 0:
        raise ValueError("Wave B uses reference and shuffled-X fits without guidance permutations")
    mode="smoke" if args.mode=="smoke" else "training"
    folder=args.output_root/mode/row["task_id"]
    epochs=2 if args.mode=="smoke" else 1000
    arguments=command(row,manifest_path,args.expression,folder/"flow",epochs)
    import TRANSACTrandomBaselineScript as runner
    parsed = runner.parse_args(arguments)
    selected = runner.build_tasks(parsed, runner.np.asarray(manifest["expression"]["ordered_genes"]))
    if len(selected) != 1 or selected[0]["id"] != row["task_id"]:
        raise ValueError("Training runner selected a different task")
    comparators = ["reference", "shuffled_x", "TRANSACT weighted", "target training mean"]
    if row["permutations"]:
        comparators.append("guidance-only permutations")
    configured_batch = 256 if row["n_train"] < 950 else 512
    print(json.dumps(dict(task=row, mode=args.mode, epochs=epochs, configured_batch=configured_batch,
        training_minibatch_sizes=training_minibatch_sizes(row["n_train"], configured_batch),
        output=str(folder), comparators=comparators, planned_directional_flows=4 + 2 * row["permutations"]),
        indent=2), flush=True)
    if args.mode=="dry-run":
        print("PASS: data and training arguments validated; no files written or models fitted.")
        return
    dependencies=[ROOT/"learning"/n for n in ("run_revision_wave_a.py","revision_runtime.py","TRANSACTrandomBaselineScript.py",
        "models.py","trainingUtils.py","evaluationUtils.py","utility.py","transact_utility_gpu.py")]
    dependencies += [ROOT/"benchmarks"/n for n in ("revision_data.py","revision_baselines.py","revision_metrics.py","run_within_cell_baselines.py")]
    dependencies += [ROOT / "src/flowtransop/metrics.py", ROOT / "src/flowtransop/baselines.py", ROOT / "learning/runtime_alignment.py", ROOT / "benchmarks/input_files.py"]
    config=dict(task=row,arguments=arguments,manifest_sha256=sha256_file(manifest_path),expression_sha256=manifest["expression"]["sha256"],
        source_hashes={str(f.relative_to(ROOT)):sha256_file(f) for f in dependencies})
    folder.mkdir(parents=True,exist_ok=True)
    config_file=folder/"launch_config.json"
    if config_file.exists() and json.loads(config_file.read_text())!=config:
        raise ValueError("Launch configuration/source changed; choose a new --output-root")
    runner.atomic_json(config, config_file)
    if (folder/"completed.json").exists():
        print("Already complete: "+str(folder))
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required; run inside the Slurm allocation")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK","15")))
    import platform
    from importlib.metadata import version
    runner.atomic_json(dict(python=sys.version,platform=platform.platform(),cpu=platform.processor(),
        gpu=torch.cuda.get_device_name(0),visible_gpu_count=torch.cuda.device_count(),cuda=torch.version.cuda,
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),cpus_per_worker=os.environ.get("SLURM_CPUS_PER_TASK"),
        packages={name:version(name) for name in ("torch","numpy","pandas","scipy","scikit-learn","statsmodels","matplotlib")}),
        folder/"runtime_environment.json")
    attach(runner,folder)
    runner.main(arguments)
    # Baselines use a frozen training reference, in both directions. A failed CPU
    # attempt is retained; a new attempt is created, never mixed with old artifacts.
    import run_within_cell_baselines as baseline
    attempts=folder/"baselines"
    attempts.mkdir(exist_ok=True)
    completed=sorted(f for f in attempts.glob("attempt_*") if (f/"completed.json").exists())
    if completed:
        baseline_out=completed[-1]
    else:
        i=0
        while (attempts/f"attempt_{i:03d}").exists():
            i+=1
        baseline_out=attempts/f"attempt_{i:03d}"
        original_fit=baseline.FrozenReferenceAlignment.fit
        def timed_fit(self,*a,**kw):
            started=time.perf_counter()
            outcome="interrupted_or_failed"
            try:
                result=original_fit(self,*a,**kw)
                outcome="completed"
                return result
            finally:
                append_record(folder/"component_timing.jsonl",dict(task_id=row["task_id"],phase="weighted_alignment_fit",
                    seconds=time.perf_counter()-started,status=outcome,device="cpu",attempt=str(baseline_out)))
        baseline.FrozenReferenceAlignment.fit=timed_fit
        baseline.main(["--manifest",str(manifest_path),"--expression",str(args.expression),"--task-ids",row["task_id"],"--out",str(baseline_out)])
    runner.atomic_json(dict(task_id=row["task_id"],mode=mode,flow_outputs=str(folder/"flow"),baseline_outputs=str(baseline_out)),folder/"completed.json")
    print("COMPLETE: "+str(folder),flush=True)


if __name__=="__main__":
    main()
