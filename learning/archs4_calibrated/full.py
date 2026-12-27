"""Fit one full-budget fold, direction and kernel bandwidth."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
import pilot
from pilot import et
from calibrated_training import train_RNAseq_flowMatch_fold

HERE = Path(__file__).resolve().parent


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


class Rows:
    def __init__(self, expression, indices, permutation=None):
        self.expression = expression
        self.indices = indices
        self.permutation = permutation
        self.shape = (len(indices), expression.shape[1])

    def __getitem__(self, key):
        rows, columns = key if isinstance(key, tuple) else (key, slice(None))
        block = self.expression[self.indices[rows]]
        if self.permutation is not None:
            block = block[:, self.permutation]
        return torch.from_numpy(np.ascontiguousarray(block[:, columns])).float()


def load_species(root, species, fold, reference, membership):
    def array(name):
        return np.load(root / "preprocessed" / f"{species}_{name}.npy", mmap_mode="r")
    def reference_array(name):
        return np.load(io.BytesIO(reference.read(f"{species}_{name}.npy")))
    genes = array("genes").astype(str)
    np.testing.assert_array_equal(genes, reference_array("genes").astype(str))
    center = reference_array("means")[fold]
    train, val = array(f"fold{fold}_train_idx"), array(f"fold{fold}_val_idx")
    ids, expression = array("sample_ids"), array("X")
    if expression.shape != (len(ids),len(genes)) or center.shape != genes.shape:
        raise ValueError(f"{species}: inconsistent axes")
    split = np.concatenate((train,val))
    np.testing.assert_array_equal(np.sort(split),np.arange(len(ids)))
    gsm = membership.loc[membership.species.eq(species),"gsm"].to_numpy()
    test_ids, test_x = array("test_sample_ids").astype(str), array("test_X")
    test_rows = pd.Index(test_ids).get_indexer(gsm)
    if (test_rows < 0).any() or np.intersect1d(ids[train].astype(str),gsm).size:
        raise ValueError(f"{species}: missing or overlapping external specimen")
    if len(set(gsm)) != {"human":424,"mouse":1286}[species] or test_x.shape != (len(test_ids), len(genes)):
        raise ValueError(f"{species}: external axes changed")
    return dict(genes=genes, center=center, gsm=gsm, x=Rows(expression, train),
                test=torch.from_numpy(np.ascontiguousarray(test_x[test_rows])).float())


@torch.no_grad()
def encode_rows(model, rows):
    return torch.cat([model(rows[i:i+512].cuda()).cpu()
                      for i in range(0,rows.shape[0],512)]).cuda()


class Progress:
    def __init__(self, folder, design):
        self.path = folder / "progress.pt"
        self.design = design
        self.history = []

    def restore(self, flow, optimizer, scheduler):
        if not self.path.exists():
            return 0
        state = torch.load(self.path, map_location="cpu", weights_only=False)
        if self.design != state["design"]:
            raise ValueError("Stored progress belongs to a different fit")
        flow.load_state_dict(state["flow"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        self.history = state["history"]
        print(f"Resuming after epoch {len(self.history)}", flush=True)
        return len(self.history)

    def save(self, epoch, flow, optimizer, scheduler, message):
        self.history.append(message)
        assert epoch == len(self.history)
        tmp = self.path.with_suffix(".tmp")
        torch.save(dict(design=self.design, flow=flow.state_dict(),
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        history=self.history, cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(), numpy_rng=np.random.get_state(),
                        python_rng=random.getstate()),tmp)
        tmp.replace(self.path)
        from datetime import datetime
        print(datetime.now().isoformat(), message, flush=True)


def run(root, out, task):
    from design import task_spec,calibration
    import time
    start=time.monotonic()
    spec=task_spec(task)
    fold,variant,src=spec['fold'],spec['variant'],task%2
    target = 1-src
    direction = ("human_to_mouse","mouse_to_human")[src]
    out.mkdir(parents=True,exist_ok=True)
    result = out / "fit.zip"
    if result.exists():
        return
    membership = pd.read_csv(HERE / "membership.csv")
    with ZipFile(root / "target_training_means.zip") as reference:
        h,m = [load_species(root,s,fold,reference,membership) for s in pilot.SPECIES]
    data = (h,m)
    path = root / "models" / f"fold_{fold}_normal.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    epochs, batch = int(a["epochs"]), int(a["batch_size"])
    if min(epochs,batch) < 1:
        raise ValueError("Invalid checkpoint budget")
    enc_h,enc_m,dec_h,dec_m,_ = et.build_models(a,len(h["genes"]),len(m["genes"]),"cuda")
    for model,key in zip((enc_h,enc_m,dec_h,dec_m),
                         ("encoder_human","encoder_mouse","decoder_human","decoder_mouse")):
        model.load_state_dict(ck[key])
        model.eval().requires_grad_(False)
    del ck
    columns = et.build_orthologue_map(h["genes"],m["genes"])
    if len(columns[0]) != 15666:
        raise ValueError("Evaluation gene axis changed")
    if batch!=4096 or epochs!=30 or int(a['fold'])!=fold or float(a['conditional_flow_lambda'])!=.001:
        raise ValueError("Unexpected checkpoint settings")
    a=dict(a,conditional_flow_lambda=spec["coefficient"])
    cal=calibration(data,fold,batch)
    gamma=cal["gamma"]
    print("Calibration",cal,"elapsed seconds",time.monotonic()-start,flush=True)
    mouse=m["x"]
    latent = [encode_rows(enc,d["x"]) for enc,d in zip((enc_h,enc_m),data)]
    external = pilot.encode((enc_h,enc_m)[src],data[src]["test"])
    pilot.reset(42)
    flow = et.Flow(a["latent_dim"],a["latent_dim"]//2,dtype=torch.float).cuda()
    initial = hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in flow.parameters())).hexdigest()
    design = dict(calibration=cal,fold=fold, variant=variant, gamma=gamma, seed=42, direction=direction, epochs=epochs, batch_size=batch,
                  initial_weights_sha256=initial, settings={k:float(a[k]) for k in ("encoding_lr","schedule_step_enc","gamma_enc","flow_lambda","conditional_flow_lambda")},
                  checkpoint=path.name, checkpoint_size=path.stat().st_size,
                  checkpoint_mtime_ns=path.stat().st_mtime_ns,
                  bundle_sha256=hashlib.sha256(b"".join(p.read_bytes() for p in sorted(HERE.glob("*.py")))).hexdigest())
    for s,d in zip(pilot.SPECIES,data):
        design[s+"_training_rows"] = d["x"].shape[0]
        design[s+"_training_rows_sha256"] = digest(d["x"].indices)
    progress = Progress(out,design)
    print(json.dumps(design),"setup seconds",time.monotonic()-start,flush=True)
    _,flow = train_RNAseq_flowMatch_fold(dict(a,_progress=progress,_kernel_gamma=gamma),"cuda",h["x"],mouse,
                  *latent,flow,batch,batch,epochs,translation_direction=("1 to 2","2 to 1")[src])
    rows,metrics = pilot.scores(flow,data[src],data[target],external,(dec_h,dec_m)[target],columns[src],columns[target])
    frame = pd.DataFrame(rows,columns=["gsm","raw_r","centered_r"])
    if not np.isfinite(frame[["raw_r","centered_r"]]).all().all():
        raise ValueError("Nonfinite external score")
    diag = dict(design,metrics=metrics,epochs_completed=len(progress.history),
                gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__))
    tmp = result.with_suffix(".tmp")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        buf=io.BytesIO()
        torch.save({k:v.detach().cpu() for k,v in flow.state_dict().items()},buf)
        z.writestr("flow.pt",buf.getvalue())
        z.writestr("scores.csv",frame.to_csv(index=False))
        z.writestr("diagnostics.json",json.dumps(diag,allow_nan=False))
        z.writestr("epochs.json",json.dumps(progress.history,allow_nan=False))
    tmp.replace(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--task",type=int,choices=range(20),required=True)
    args = parser.parse_args()
    run(args.root,args.out,args.task)
