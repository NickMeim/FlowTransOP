#!/usr/bin/env python3
"""L1000 controls for positional TRANSACT guidance, using existing CV splits.

Execution order is ii (TRANSACT-only permutations), i (shuffled expression),
iii (random expression). Test ii fixes both autoencoders within each task and
compares ten permutations against ten seed-matched, unpermuted flow fits.
No existing training functions, input arrays, or results are modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "benchmarks"))
from revision_metrics import evaluate_predictions, score_predictions as revision_score_predictions
from revision_data import load_manifest, manifest_tasks, verify_expression
from revision_baselines import validate_holdout
CELL_LINES = ["PC3", "HT29", "MCF7", "A549", "NPC", "HEPG2", "A375", "YAPC",
              "U2OS", "MCF10A", "HA1E", "HCC515", "ASC", "VCAP", "HUVEC", "HELA"]
STAGE_ORDER = ("transact_only", "shuffled_x", "random_x", "reference")
STOP_REQUESTED = False
torch = None


class StopRequested(Exception):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def derived_seed(base, *parts):
    return int(digest([int(base), *parts])[:8], 16) % (2**31 - 1)


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(frame, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def parse_indices(text, maximum):
    if text is None:
        return list(range(maximum))
    values = set()
    for piece in text.split(","):
        limits = piece.strip().split("-")
        if len(limits) == 1:
            values.add(int(limits[0]))
        else:
            values.update(range(int(limits[0]), int(limits[1]) + 1))
    if not values or min(values) < 0 or max(values) >= maximum:
        raise ValueError(f"Indices must be between 0 and {maximum - 1}: {text}")
    return sorted(values)


def prealignment_inputs(x1, x2, permutation=None, domain=2):
    """Change columns only on the branch that constructs TRANSACT guidance."""
    if permutation is None:
        return x1, x2
    if domain == 1:
        return x1[:, permutation], x2
    if domain == 2:
        return x1, x2[:, permutation]
    raise ValueError("The permuted domain must be 1 or 2.")


def random_expression(x, seed, distribution):
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(x.shape)
    if distribution == "feature_matched_normal":
        noise = noise * x.std(axis=0, ddof=0) + x.mean(axis=0)
    return noise.astype(np.float32)


def correlation(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 1e-12 else None


def axis_correlations(a, b, axis):
    ac = a - a.mean(axis=axis, keepdims=True)
    bc = b - b.mean(axis=axis, keepdims=True)
    denominator = np.sqrt((ac**2).sum(axis=axis) * (bc**2).sum(axis=axis))
    return np.divide((ac * bc).sum(axis=axis), denominator,
                     out=np.full_like(denominator, np.nan, dtype=np.float64),
                     where=denominator > 1e-12)


def finite_mean(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else None


def score_predictions(pred, truth, train_target):
    return revision_score_predictions(pred, truth, train_target)


def build_tasks(args, columns):
    if args.input_manifest:
        if args.gene_manifest:
            raise ValueError("Use one input definition: frozen input_manifest or legacy gene_manifest")
        tasks = manifest_tasks(load_manifest(args.input_manifest), columns.tolist())
        folds = parse_indices(args.fold_ids, args.no_folds)
        iterations = parse_indices(args.iteration_ids, max(t["iteration"] for t in tasks)+1)
        tasks = [t for t in tasks if t["cell"] in args.cell_lines and t["fold"] in folds and t["iteration"] in iterations]
        if args.task_ids:
            available = {t["id"] for t in tasks}
            if len(set(args.task_ids)) != len(args.task_ids) or not set(args.task_ids).issubset(available):
                raise ValueError("Requested task IDs are duplicated or absent from the filtered manifest")
            tasks = [t for t in tasks if t["id"] in args.task_ids]
        if not tasks:
            raise ValueError("No tasks match the requested manifest selection")
        return tasks
    tasks = []
    if args.task_ids:
        raise ValueError("--task_ids requires --input_manifest")
    manifest = None
    if args.gene_manifest:
        manifest = json.loads(args.gene_manifest.read_text(encoding="utf-8"))["subsets"]
    iteration_count = len(manifest) if manifest is not None else args.random_iterations
    iterations = parse_indices(args.iteration_ids, iteration_count)
    for cell in args.cell_lines:
        if manifest is None:
            sets = []
            for iteration in iterations:
                path = args.data_root / f"genes_1{cell}_iter{iteration}.npy"
                g1 = np.load(path, allow_pickle=True).astype(str)
                g2 = np.setdiff1d(columns, g1)
                sets.append((iteration, "random_split", g1, g2))
        else:
            sets = []
            for iteration in iterations:
                record = manifest[iteration]
                g1 = np.load(args.gene_manifest.parent / record["genes_1"], allow_pickle=True).astype(str)
                g2 = np.load(args.gene_manifest.parent / record["genes_2"], allow_pickle=True).astype(str)
                sets.append((iteration, record["label"], g1, g2))
        for iteration, label, g1, g2 in sets:
            if any(len(g) == 0 or len(set(g)) != len(g) for g in (g1, g2)):
                raise ValueError(f"Empty or duplicate gene list: {cell}, {iteration}")
            missing = (set(g1) | set(g2)) - set(columns)
            if missing:
                raise ValueError(f"{len(missing)} genes absent from --cmap_file; examples: {sorted(missing)[:5]}")
            for fold in parse_indices(args.fold_ids, args.no_folds):
                train = pd.read_csv(args.data_root / cell / f"train_{fold}.csv")
                test = pd.read_csv(args.data_root / cell / f"val_{fold}.csv")
                train_ids = train["sig_id"].astype(str).tolist()
                test_ids = test["sig_id"].astype(str).tolist()
                if len(set(train_ids)) != len(train_ids) or len(set(test_ids)) != len(test_ids):
                    raise ValueError(f"Duplicate sample IDs for {cell}, fold {fold}")
                if set(train_ids) & set(test_ids):
                    raise ValueError(f"Training/test sample overlap for {cell}, fold {fold}")
                if len(train_ids) < 2 or len(test_ids) < 2:
                    raise ValueError("At least two training and test samples are required.")
                task = {"cell": cell, "iteration": iteration, "subset_label": label,
                        "fold": fold, "genes_1": g1.tolist(), "genes_2": g2.tolist(),
                        "train_ids": train_ids, "test_ids": test_ids}
                task["id"] = f"{cell}_iter{iteration}_fold{fold}"
                tasks.append(task)
    return tasks


def activation(name):
    return {"ELU": torch.nn.ELU, "ReLU": torch.nn.ReLU,
            "LeakyReLU": torch.nn.LeakyReLU, "Sigmoid": torch.nn.Sigmoid}[name]()


def make_autoencoder(args, domain, n_features, device):
    from models import Decoder, SimpleEncoder
    decoder = Decoder(args.latent_dim, getattr(args, f"decoder_{domain}_hiddens"), n_features,
                      dropRate=args.dropout_decoder, dropIn=args.dropout_input_decoder,
                      bn=args.bn_decoder, activation=activation(args.decoder_activation))
    encoder = SimpleEncoder(n_features, getattr(args, f"encoder_{domain}_hiddens"), args.latent_dim,
                            dropRate=args.dropout_encoder, dropIn=args.dropout_input_encoder,
                            bn=args.bn_encoder, activation=activation(args.encoder_activation))
    return torch.nn.ModuleDict({"encoder": encoder, "decoder": decoder}).to(device)


def optimizer_for(module, args):
    optimizer = torch.optim.Adam(module.parameters(), lr=args.encoding_lr, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.schedule_step_enc,
                                               gamma=args.gamma_enc)
    return optimizer, scheduler


def save_training(path, model, optimizer, scheduler, epoch, signature):
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(), "completed_epochs": epoch, "signature": signature,
             "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
             "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def restore_training(path, model, optimizer, scheduler, signature, device, resume):
    if not path.exists():
        return 0
    if not resume:
        raise FileExistsError(f"Use a new output directory for a fresh run: {path}")
    state = torch.load(path, map_location=device, weights_only=False)
    if state["signature"] != signature:
        raise ValueError(f"Checkpoint settings/data differ; use a new output directory: {path}")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"].cpu())
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
    return int(state["completed_epochs"])


def epoch_checkpoint(args, path, model, optimizer, scheduler, epoch, epochs, signature):
    if epoch % args.checkpoint_every == 0 or epoch == epochs or STOP_REQUESTED:
        save_training(path, model, optimizer, scheduler, epoch, signature)
    if STOP_REQUESTED:
        raise StopRequested()


def load_epoch_history(path, completed_epochs):
    history_path = path.with_suffix(".history.json")
    if not history_path.exists():
        return []
    history = json.loads(history_path.read_text(encoding="utf-8"))
    # A crash can leave history newer than the last saved model checkpoint.
    return [row for row in history if row["epoch"] <= completed_epochs]


def record_epoch(path, history, row):
    if history and row["epoch"] <= history[-1]["epoch"]:
        raise ValueError("Epoch history must advance monotonically")
    history.append(row)
    atomic_json(history, path.with_suffix(".history.json"))


def train_autoencoder(args, data, domain, seed, path, signature, device, batch_size):
    from trainingUtils import getSamples
    seed_training(seed)
    model = make_autoencoder(args, domain, data.shape[1], device)
    optimizer, scheduler = optimizer_for(model, args)
    start = restore_training(path, model, optimizer, scheduler, signature, device, args.resume)
    epochs = args.ae_epochs or args.epochs
    history = load_epoch_history(path, start)
    for epoch in range(start, epochs):
        model.train()
        losses = []
        for rows in getSamples(len(data), batch_size):
            x = data[rows].double()
            optimizer.zero_grad()
            pred = model["decoder"](model["encoder"](x))
            loss = ((pred - x)**2).sum(dim=1).mean()
            loss = loss + model["encoder"].L2Regularization(args.enc_l2_reg)
            loss = loss + model["decoder"].L2Regularization(args.dec_l2_reg)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite autoencoder loss in {path}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        record_epoch(path, history, {"epoch": epoch+1, "loss": float(np.mean(losses)),
                                     "learning_rate": optimizer.param_groups[0]["lr"]})
        if (epoch + 1) % args.log_every == 0 or epoch == start:
            logging.info("AE %s domain %s epoch %s/%s loss %.6g", path.parent.name,
                         domain, epoch + 1, epochs, np.mean(losses))
        epoch_checkpoint(args, path, model, optimizer, scheduler, epoch + 1, epochs, signature)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def compute_guidance(args, x1, x2, permutation=None):
    from runtime_alignment import align_tensor as transact_align_gpu
    a1, a2 = prealignment_inputs(x1, x2, permutation, args.transact_permute_domain)
    with torch.no_grad():
        aligned2, aligned1, _, _ = transact_align_gpu(
            a2, a1, n_src_pcs=75, n_tgt_pcs=75, n_pv=30,
            kernel="rbf", gamma=5e-4, device=str(x1.device))
        aligned1 = aligned1 - aligned1.mean(dim=0)
        aligned2 = aligned2 - aligned2.mean(dim=0)
        c = aligned1 @ aligned2.T
        maximum = c.max()
        if not torch.isfinite(c).all() or not torch.isfinite(maximum) or maximum <= 0:
            raise FloatingPointError("TRANSACT produced nonfinite or nonpositive guidance; stopping.")
        return torch.relu(c / maximum)


def integrate(flow, z, steps):
    times = torch.linspace(0, 1, steps + 1, dtype=z.dtype, device=z.device)
    for i in range(steps):
        z = flow.step(z, times[i], times[i + 1])
    return z


def train_flow(args, x1, x2, z1, z2, direction, seed, path, signature, device,
               batch_size, permutation):
    from models import Flow
    from trainingUtils import getSamples
    seed_training(seed)
    flow = Flow(args.latent_dim, args.latent_dim // 2).to(device)
    optimizer, scheduler = optimizer_for(flow, args)
    start = restore_training(path, flow, optimizer, scheduler, signature, device, args.resume)
    epochs = args.flow_epochs or args.epochs
    history = load_epoch_history(path, start)
    for epoch in range(start, epochs):
        flow.train()
        batches1, batches2 = getSamples(len(x1), batch_size), getSamples(len(x2), batch_size)
        if len(batches1) != len(batches2):
            raise ValueError("This same-cell benchmark expects equal source/target sample counts.")
        totals, fm_losses, struct_losses = [], [], []
        for rows1, rows2 in zip(batches1, batches2):
            c = compute_guidance(args, x1[rows1], x2[rows2], permutation)
            a, b = z1[rows1], z2[rows2]
            source, target = (a, b) if direction == "1to2" else (b, a)
            t = torch.rand(len(source), 1, dtype=torch.double, device=device)
            intermediate = (1 - t) * source + t * target
            fm_loss = torch.nn.functional.mse_loss(flow(intermediate, t), target - source)
            transported = integrate(flow, source, args.flow_steps)
            distances = torch.cdist(transported, b) if direction == "1to2" else torch.cdist(a, transported)
            structural_loss = (distances * c).sum()
            loss = args.flow_lambda * fm_loss + args.conditional_flow_lambda * structural_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss in {path}")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            totals.append(float(loss.detach()))
            fm_losses.append(float(fm_loss.detach()))
            struct_losses.append(float(structural_loss.detach()))
        scheduler.step()
        record_epoch(path, history, {"epoch": epoch+1, "loss": float(np.mean(totals)),
                                     "flow_matching_loss": float(np.mean(fm_losses)),
                                     "structural_loss": float(np.mean(struct_losses)),
                                     "weighted_structural_loss": args.conditional_flow_lambda*float(np.mean(struct_losses)),
                                     "learning_rate": optimizer.param_groups[0]["lr"]})
        if (epoch + 1) % args.log_every == 0 or epoch == start:
            logging.info("Flow %s %s epoch %s/%s total %.6g FM %.6g structural %.6g",
                         path.parent.name, direction, epoch + 1, epochs, np.mean(totals),
                         np.mean(fm_losses), np.mean(struct_losses))
        epoch_checkpoint(args, path, flow, optimizer, scheduler, epoch + 1, epochs, signature)
    return flow.eval()


def predict(args, ae, flow, source, device):
    out = []
    with torch.no_grad():
        for start in range(0, len(source), args.eval_batch_size):
            x = torch.as_tensor(source[start:start + args.eval_batch_size], dtype=torch.double, device=device)
            z = integrate(flow, ae[0]["encoder"](x), args.flow_steps)
            out.append(ae[1]["decoder"](z).cpu().numpy())
    result = np.concatenate(out)
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite expression predictions.")
    return result


def task_arrays(cmap, task):
    if not cmap.index.is_unique or not cmap.columns.is_unique:
        raise ValueError("Expression matrix must have unique sample IDs and genes")
    validate_holdout(task["train_ids"], task["train_ids"], task["test_ids"], task["test_ids"])
    arrays = tuple(cmap.loc[task[split], task[genes]].to_numpy(dtype=np.float32)
                   for split, genes in (("train_ids", "genes_1"), ("train_ids", "genes_2"),
                                        ("test_ids", "genes_1"), ("test_ids", "genes_2")))
    if not all(np.isfinite(x).all() for x in arrays):
        raise ValueError(f"Nonfinite expression values in {task['id']}")
    return arrays


def run_trial(args, cmap, task, stage, repeat, settings_hash, device):
    task_dir = args.output_dir / "tasks" / task["id"]
    run_dir = task_dir / stage / f"repeat_{repeat:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    x1, x2, test1, test2 = task_arrays(cmap, task)
    task_hash = digest([settings_hash, task])
    run_hash = digest([task_hash, stage, repeat])
    task_manifest = task_dir / "input_manifest.json"
    if task_manifest.exists():
        if json.loads(task_manifest.read_text())["signature"] != task_hash:
            raise ValueError(f"Task inputs/settings changed; use a new output directory: {task_manifest}")
    else:
        atomic_json({"signature": task_hash, **task}, task_manifest)
    marker = run_dir / "completed.json"
    if marker.exists():
        if json.loads(marker.read_text())["signature"] != run_hash or not args.resume:
            raise ValueError(f"Completed result has incompatible settings: {marker}")
        logging.info("Already complete: %s", run_dir)
        return

    flow_repeat = repeat
    if args.fixed_flow_seed_across_permutations and stage in ("reference", "transact_only"):
        flow_repeat = 0
    trial_seed = derived_seed(args.seed, task["id"], "flow", flow_repeat)
    perturb_seed = derived_seed(args.seed, task["id"], "perturbation", repeat)
    rng = np.random.default_rng(perturb_seed)
    perm1, perm2 = np.arange(x1.shape[1]), np.arange(x2.shape[1])
    if stage == "transact_only":
        if args.transact_permute_domain == 1:
            perm1 = rng.permutation(len(perm1))
        else:
            perm2 = rng.permutation(len(perm2))
    elif stage == "shuffled_x":
        perm1, perm2 = rng.permutation(len(perm1)), rng.permutation(len(perm2))
    np.savez_compressed(run_dir / "permutations.npz", domain1=perm1, domain2=perm2)

    training = [x1, x2]
    if stage == "shuffled_x":
        training = [x1[:, perm1], x2[:, perm2]]
    elif stage == "random_x":
        training = [random_expression(x, derived_seed(perturb_seed, i), args.random_x_distribution)
                    for i, x in enumerate(training)]
    tensors = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in training]
    # Test ii and its references reuse exactly the same fixed autoencoders.
    ae_group = "fixed_original" if stage in ("reference", "transact_only") else f"{stage}_{repeat}"
    ae = []
    ae_seeds = []
    batch_size = 256 if len(x1) < 950 else args.batch_size
    for domain, data in enumerate(tensors, 1):
        seed = derived_seed(args.seed, task["id"], ae_group, "ae", domain)
        ae_seeds.append(seed)
        signature = digest([task_hash, ae_group, domain, seed])
        ae.append(train_autoencoder(args, data, domain, seed,
                                    task_dir / "autoencoders" / ae_group / f"domain{domain}.pt",
                                    signature, device, batch_size))
    with torch.no_grad():
        z1 = ae[0]["encoder"](tensors[0].double()).detach()
        z2 = ae[1]["encoder"](tensors[1].double()).detach()

    permutation = None
    if stage == "transact_only":
        permutation = perm1 if args.transact_permute_domain == 1 else perm2
        rows = np.random.default_rng(derived_seed(args.seed, task["id"], "diagnostic")).choice(
            len(x1), min(len(x1), batch_size), replace=False)
        reference = compute_guidance(args, tensors[0][rows], tensors[1][rows]).cpu().numpy()
        perturbed = compute_guidance(args, tensors[0][rows], tensors[1][rows], permutation).cpu().numpy()
        atomic_json({"guidance_pearson": correlation(reference, perturbed),
                     "guidance_rms_difference": float(np.sqrt(np.mean((reference - perturbed)**2))),
                     "reference_positive_fraction": float(np.mean(reference > 0)),
                     "permuted_positive_fraction": float(np.mean(perturbed > 0)),
                     "diagnostic_n_samples": len(rows)}, run_dir / "guidance_diagnostic.json")

    metrics = []
    protocols = ["original_inputs_and_targets"]
    if stage == "shuffled_x":
        protocols.append("consistent_feature_relabeling")
    for direction in args.directions:
        flow_seed = derived_seed(trial_seed, direction)
        flow = train_flow(args, *tensors, z1, z2, direction, flow_seed,
                          run_dir / f"flow_{direction}.pt", digest([run_hash, direction]),
                          device, batch_size, permutation)
        source_i, target_i = (0, 1) if direction == "1to2" else (1, 0)
        for split, originals, sample_ids in (("train", [x1, x2], task["train_ids"]),
                                             ("test", [test1, test2], task["test_ids"])):
            for protocol in protocols:
                source = originals[source_i]
                if protocol == "consistent_feature_relabeling":
                    source = source[:, [perm1, perm2][source_i]]
                pred = predict(args, [ae[source_i], ae[target_i]], flow, source, device)
                if protocol == "consistent_feature_relabeling":
                    pred = pred[:, np.argsort([perm1, perm2][target_i])]
                values, sample_details, gene_details = evaluate_predictions(pred, originals[target_i], [x1, x2][target_i])
                record = {"cell": task["cell"], "iteration": task["iteration"],
                          "task_id": task["id"],
                          "subset_label": task["subset_label"], "fold": task["fold"],
                          "baseline": stage, "repeat": repeat, "flow_seed": flow_seed,
                          "autoencoder_group": ae_group, "autoencoder_seed_domain1": ae_seeds[0],
                          "autoencoder_seed_domain2": ae_seeds[1],
                          "transact_permuted_domain": args.transact_permute_domain if stage == "transact_only" else None,
                          "permutation_seed": perturb_seed, "direction": direction, "split": split,
                          "evaluation_protocol": protocol, "n_samples": len(sample_ids),
                          "n_features": originals[target_i].shape[1], **values}
                metrics.append(record)
                stem = f"{direction}_{split}_{protocol}"
                atomic_csv(pd.DataFrame({"sample_id": sample_ids, **sample_details}),
                           run_dir / f"{stem}_per_sample.csv")
                atomic_csv(pd.DataFrame({"gene": task[f"genes_{target_i + 1}"], **gene_details}),
                           run_dir / f"{stem}_per_gene.csv")
                if args.save_expression_predictions:
                    np.savez_compressed(run_dir / f"{stem}_expression.npz", predicted=pred,
                                        observed=originals[target_i], sample_ids=np.asarray(sample_ids),
                                        genes=np.asarray(task[f"genes_{target_i + 1}"]),
                                        training_target_mean=[x1, x2][target_i].astype(np.float64).mean(axis=0))
        del flow
    atomic_csv(pd.DataFrame(metrics), run_dir / "metrics.csv")
    atomic_json({"signature": run_hash, "metrics": metrics}, marker)
    logging.info("Completed %s", run_dir)


def write_summary(out_dir, fixed_flow_seed_across_permutations=False):
    records = []
    for path in sorted((out_dir / "tasks").glob("*/*/repeat_*/completed.json")):
        records.extend(json.loads(path.read_text(encoding="utf-8"))["metrics"])
    if not records:
        return
    frame = pd.DataFrame(records)
    atomic_csv(frame, out_dir / "baseline_metrics.csv")
    keys = ["cell", "iteration", "fold", "repeat", "direction", "split", "evaluation_protocol"]
    pairing = "one_to_one"
    if fixed_flow_seed_across_permutations:
        keys.remove("repeat")
        keys += ["task_id", "flow_seed"]
        pairing = "many_to_one"
    ref = frame.loc[frame.baseline == "reference", keys + ["pearson_flat", "pearson_training_mean_removed", "rmse"]]
    perm = frame.loc[frame.baseline == "transact_only"]
    if not ref.empty and not perm.empty:
        paired = perm.merge(ref, on=keys, suffixes=("_permuted", "_reference"), validate=pairing)
        if fixed_flow_seed_across_permutations and len(paired) != len(perm):
            raise ValueError("A guidance-only run is missing its seed-matched reference")
        for metric in ("pearson_flat", "pearson_training_mean_removed", "rmse"):
            paired[f"{metric}_difference_permuted_minus_reference"] = (
                paired[f"{metric}_permuted"] - paired[f"{metric}_reference"])
        atomic_csv(paired, out_dir / "transact_permutation_paired_differences.csv")


def parse_args(argv=None, defaults=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, default=HERE / "../preprocessing/preprocessed_data/SameCellimputationModel")
    parser.add_argument("--cmap_file", type=Path, default=HERE / "../preprocessing/preprocessed_data/CellPairs/drug_landmarks.csv")
    parser.add_argument("--output_dir", type=Path, default=HERE / "../results/TRANSACT_random_baselines")
    parser.add_argument("--gene_manifest", type=Path, help="Optional manifest from CreateHighCorrelationSets_fixed.py.")
    parser.add_argument("--input_manifest", type=Path, help="Frozen within-cell input manifest shared with reviewer baselines.")
    parser.add_argument("--task_ids", nargs="+", help="Explicit tasks from a frozen input manifest, including fold-specific brackets.")
    parser.add_argument("--cell_lines", nargs="+", default=CELL_LINES)
    parser.add_argument("--random_iterations", type=int, default=5)
    parser.add_argument("--no_folds", type=int, default=5)
    parser.add_argument("--fold_ids", help="Optional zero-based subset, e.g. 0 or 0-4.")
    parser.add_argument("--iteration_ids", help="Optional zero-based gene-split subset.")
    parser.add_argument("--baselines", nargs="+", choices=STAGE_ORDER,
                        default=["transact_only", "shuffled_x", "random_x"])
    parser.add_argument("--n_permutations", type=int, default=10)
    parser.add_argument("--fixed_flow_seed_across_permutations", action="store_true",
                        help="Use one seed-matched reference flow for all guidance orders on each task.")
    parser.add_argument("--control_repeats", type=int, default=1)
    parser.add_argument("--transact_permute_domain", type=int, choices=[1, 2], default=2)
    parser.add_argument("--matched_reference", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--random_x_distribution", choices=["feature_matched_normal", "standard_normal"],
                        default="feature_matched_normal")
    parser.add_argument("--directions", nargs="+", choices=["1to2", "2to1"], default=["1to2", "2to1"])
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--ae_epochs", type=int)
    parser.add_argument("--flow_epochs", type=int)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--latent_dim", type=int, default=128)
    for domain in (1, 2):
        parser.add_argument(f"--encoder_{domain}_hiddens", nargs="+", type=int, default=[384, 256])
        parser.add_argument(f"--decoder_{domain}_hiddens", nargs="+", type=int, default=[256, 384])
    parser.add_argument("--dropout_decoder", type=float, default=0.2)
    parser.add_argument("--dropout_encoder", type=float, default=0.1)
    parser.add_argument("--dropout_input_encoder", type=float, default=0.5)
    parser.add_argument("--dropout_input_decoder", type=float, default=0.0)
    parser.add_argument("--bn_encoder", type=float, default=0.6)
    parser.add_argument("--bn_decoder", type=float, default=0.6)
    for part in ("encoder", "decoder"):
        parser.add_argument(f"--{part}_activation", choices=["ELU", "ReLU", "LeakyReLU", "Sigmoid"], default="ELU")
    parser.add_argument("--encoding_lr", type=float, default=0.001)
    parser.add_argument("--enc_l2_reg", type=float, default=0.01)
    parser.add_argument("--dec_l2_reg", type=float, default=0.01)
    parser.add_argument("--schedule_step_enc", type=int, default=200)
    parser.add_argument("--gamma_enc", type=float, default=0.8)
    parser.add_argument("--flow_lambda", type=float, default=1.0)
    parser.add_argument("--conditional_flow_lambda", type=float, default=0.001)
    parser.add_argument("--flow_steps", type=int, default=10)
    parser.add_argument("--eval_batch_size", type=int, default=512)
    parser.add_argument("--checkpoint_every", type=int, default=25)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--resume", type=int, choices=[0, 1], default=1)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--save_expression_predictions", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry_run", action="store_true", help="Validate splits/features and write a plan without importing torch.")
    if defaults:
        parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    for name in ("n_permutations", "control_repeats", "epochs", "batch_size", "no_folds", "random_iterations",
                 "checkpoint_every", "log_every", "flow_steps", "eval_batch_size"):
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be positive")
    if args.batch_size < 2 or args.latent_dim < 2 or any(
            v is not None and v < 1 for v in (args.ae_epochs, args.flow_epochs)):
        parser.error("Batch size and latent dimension must be >= 2; epochs must be positive.")
    if len(set(args.directions)) != len(args.directions) or len(set(args.cell_lines)) != len(args.cell_lines):
        parser.error("Directions and cell lines must be unique.")
    args.baselines = [stage for stage in STAGE_ORDER if stage in args.baselines]
    if args.fixed_flow_seed_across_permutations and (
            "transact_only" not in args.baselines or not args.matched_reference or "reference" in args.baselines):
        parser.error("Fixed-seed permutations require transact_only with its built-in matched reference.")
    args.output_dir = args.output_dir.resolve()
    return args


def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True
    logging.warning("Signal %s received; saving at the next epoch boundary.", signum)


def main(argv=None, defaults=None):
    global torch
    args = parse_args(argv, defaults)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.output_dir / "training.log")])
    # Read only the header until the requested split/feature plan is validated.
    header = pd.read_csv(args.cmap_file, nrows=0, index_col=0).columns.astype(str).to_numpy()
    if args.input_manifest:
        verify_expression(load_manifest(args.input_manifest), args.cmap_file)
    tasks = build_tasks(args, header)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    excluded = {"output_dir", "cell_lines", "iteration_ids", "fold_ids", "baselines", "dry_run", "resume",
                "device", "checkpoint_every", "log_every", "save_expression_predictions", "matched_reference"}
    expression_stat = args.cmap_file.stat()
    source_hashes = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in (
        "TRANSACTrandomBaselineScript.py", "models.py", "trainingUtils.py", "transact_utility_gpu.py", "utility.py")}
    source_hashes["src/flowtransop/metrics.py"] = hashlib.sha256((HERE.parent / "src/flowtransop/metrics.py").read_bytes()).hexdigest()
    source_hashes.update({"benchmarks/"+name: hashlib.sha256((HERE.parent / "benchmarks" / name).read_bytes()).hexdigest()
                          for name in ("revision_metrics.py", "revision_data.py", "revision_baselines.py")})
    settings_hash = digest({"settings": {k: v for k, v in config.items() if k not in excluded},
                            "expression_file_size": expression_stat.st_size,
                            "expression_file_mtime_ns": expression_stat.st_mtime_ns,
                            "source_hashes": source_hashes})
    atomic_json({"arguments": config, "settings_hash": settings_hash, "n_tasks": len(tasks),
                 "source_hashes": source_hashes,
                 "stage_order": args.baselines,
                 "stages": {"ii": "transact_only", "i": "shuffled_x", "iii": "random_x"},
                 "tasks": [{k: v for k, v in task.items() if k not in ("train_ids", "test_ids", "genes_1", "genes_2")}
                           for task in tasks]}, args.output_dir / "run_plan.json")
    if args.dry_run:
        logging.info("Validated %s tasks. No models trained. Plan: %s", len(tasks), args.output_dir / "run_plan.json")
        return
    import torch as torch_module
    torch = torch_module
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    atomic_json({"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                 "pandas": pd.__version__, "device": str(device), "cuda": torch.version.cuda,
                 "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
                args.output_dir / "environment.json")
    for name in ("SIGUSR1", "SIGTERM", "SIGINT"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), request_stop)
    cmap = pd.read_csv(args.cmap_file, index_col=0)
    cmap.index = cmap.index.astype(str)
    if not cmap.index.is_unique or not cmap.columns.is_unique:
        raise ValueError("Expression matrix must have unique sample IDs and gene columns.")
    logging.info("Device %s; %s tasks; stage order %s", device, len(tasks), args.baselines)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    try:
        for stage in args.baselines:
            logging.info("Starting stage %s", stage)
            for task in tasks:
                repeats = args.n_permutations if stage == "transact_only" else args.control_repeats
                if STOP_REQUESTED:
                    raise StopRequested()
                if stage == "transact_only" and args.fixed_flow_seed_across_permutations:
                    run_trial(args, cmap, task, "reference", 0, settings_hash, device)
                for repeat in range(repeats):
                    if STOP_REQUESTED:
                        raise StopRequested()
                    # This pair shares autoencoders, flow initialization, batch RNG, and time RNG.
                    run_trial(args, cmap, task, stage, repeat, settings_hash, device)
                    if (stage == "transact_only" and args.matched_reference
                            and not args.fixed_flow_seed_across_permutations):
                        run_trial(args, cmap, task, "reference", repeat, settings_hash, device)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            write_summary(args.output_dir, args.fixed_flow_seed_across_permutations)
    except StopRequested:
        logging.info("Checkpoint saved. Resubmit the same command to resume.")
        raise SystemExit(99)
    finally:
        write_summary(args.output_dir, args.fixed_flow_seed_across_permutations)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.monotonic() - started
        atomic_json({"training_evaluation_seconds": elapsed,
                     "timing_excludes": "imports, input validation and expression CSV loading",
                     "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                     "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
                     "device": str(device)}, args.output_dir / "runtime.json")
        logging.info("Elapsed seconds: %.1f", elapsed)


if __name__ == "__main__":
    main()
