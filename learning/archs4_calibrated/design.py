from pathlib import Path
import math,statistics,hashlib,json
import numpy as np

HERE=Path(__file__).resolve().parent
FOLDS=tuple(range(10))
def task_spec(task):
    if not 0<=task<20: raise ValueError(task)
    fold=FOLDS[task//2]
    return dict(fold=fold,direction=('human_to_mouse','mouse_to_human')[task%2],
                variant='calibrated',
                coefficient=0.001)

def gamma_from_d2(d2):
    if np.shape(d2)!=(3,2) or not np.isfinite(d2).all() or np.min(d2)<=0:
        raise ValueError('Invalid training distance estimates')
    return math.log(2)/statistics.median(map(statistics.mean,d2))

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()

def calibration(data,fold,batch,device='cuda'):
    import torch
    from transact_utility_gpu import TorchStandardScaler,rbf_kernel_torch
    rng=np.random.RandomState(42)
    positions=[rng.permutation(d['x'].shape[0])[:3*batch].reshape(3,batch) for d in data]
    hashes=[[digest(d['x'].indices[pos[i]]) for d,pos in zip(data,positions)] for i in range(3)]
    known=json.loads((HERE/'calibration.json').read_text())
    if str(fold) in known:
        rec=known[str(fold)]
        if hashes!=rec['hashes'] or rec['gamma']!=gamma_from_d2(rec['d2']):
            raise ValueError('Prior calibration does not match')
        return rec
    d2=[]
    off=~torch.eye(batch,device=device,dtype=torch.bool)
    for i in range(3):
        pair=[]
        for d,pos in zip(data,positions):
            x=TorchStandardScaler().fit_transform(d['x'][pos[i]].to(device))
            k=rbf_kernel_torch(x,x,.0005)[off]
            stride=(k.numel()+999999)//1000000
            med=float(torch.quantile(k[::stride].float(),torch.tensor([.01,.5,.99],device=device))[1])
            pair.append(-math.log(med)/.0005)
            del k,x
        d2.append(pair)
    return dict(gamma=gamma_from_d2(d2),d2=d2,hashes=hashes)
