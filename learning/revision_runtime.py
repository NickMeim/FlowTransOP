"""Record synchronized component timing without changing model or RNG operations."""
import functools
import inspect
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path



def training_minibatch_sizes(n_samples, configured_batch):
    """Describe getSamples: its last batch can draw at most one extra pass over the data."""
    full, remainder = divmod(n_samples, configured_batch)
    sizes = [configured_batch] * full
    if remainder:
        sizes.append(remainder + min(n_samples, configured_batch - remainder))
    return sizes


def append_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(record, allow_nan=False)+"\n")


def attach(runner, output):
    output = Path(output)
    context = {}
    original_trial = runner.run_trial
    trial_signature = inspect.signature(original_trial)
    @functools.wraps(original_trial)
    def trial(*args, **kwargs):
        b = trial_signature.bind(*args, **kwargs).arguments
        context.clear()
        context.update(task_id=b["task"]["id"], stage=b["stage"], repeat=b["repeat"])
        return original_trial(*args, **kwargs)
    runner.run_trial = trial
    for name in ("train_autoencoder", "train_flow", "predict"):
        original = getattr(runner,name)
        signature = inspect.signature(original)
        def make_wrapper(original, signature, name):
            @functools.wraps(original)
            def wrapped(*args, **kwargs):
                b = signature.bind(*args, **kwargs).arguments
                device, torch = b["device"], runner.torch
                checkpoint = b.get("path")
                completed = 0
                if checkpoint is not None and Path(checkpoint).exists():
                    completed = int(torch.load(checkpoint,map_location="cpu",weights_only=False)["completed_epochs"])
                requested = None
                if name != "predict":
                    requested = (b["args"].ae_epochs if name=="train_autoencoder" else b["args"].flow_epochs) or b["args"].epochs
                if device.type=="cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                status = "interrupted_or_failed"
                try:
                    result = original(*args, **kwargs)
                    status = "reused" if requested is not None and completed>=requested else "completed"
                    return result
                finally:
                    if device.type=="cuda":
                        torch.cuda.synchronize(device)
                    elapsed = time.perf_counter()-start
                    n_samples = len(b["source"]) if name == "predict" else len(b.get("data", b.get("x1")))
                    configured_batch = b.get("batch_size")
                    batches = training_minibatch_sizes(n_samples, configured_batch) if configured_batch else []
                    record = dict(context,phase=name,seconds=elapsed,status=status,
                        recorded_utc=datetime.now(timezone.utc).isoformat(),
                        checkpoint=str(checkpoint) if checkpoint else None,
                        starting_checkpoint_epochs=completed if requested is not None else None,
                        requested_epochs=requested,configured_batch=configured_batch,
                        actual_batch=max(batches, default=None),training_minibatch_sizes=batches,
                        direction=b.get("direction"),domain=b.get("domain"),
                        n_samples=n_samples,
                        precision="float64",device=str(device),cpu=platform.processor(),
                        cpus_allocated=os.environ.get("SLURM_CPUS_PER_TASK"),
                        includes_guidance=(name=="train_flow"),
                        timing_scope="call wall time including initialization/checkpoint IO; cached calls labelled reused")
                    append_record(output/"component_timing.jsonl",record)
            return wrapped
        setattr(runner,name,make_wrapper(original,signature,name))
