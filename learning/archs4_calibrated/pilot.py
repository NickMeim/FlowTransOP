import random, numpy as np, torch, evaluate_translation as et
from archs4_centering import correlations
SPECIES=("human","mouse")
def reset(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def encode(model, x):
    return torch.cat([model(b.cuda()) for b in x.split(128)])


@torch.no_grad()
def scores(flow, source, target, z, decoder, src_cols, tgt_cols):
    rows = []
    means = []
    liver = target["test"].numpy().mean(0,dtype=np.float64)
    center = target["center"]
    for i, block in enumerate(z.split(64)):
        decoded = decoder(et.flow_step_n(flow, block))[0].cpu().numpy()
        means.append(decoded)
        pred = decoded[:,tgt_cols]
        obs = source["test"][64*i:64*i+len(block)].numpy()[:, src_cols]
        rows.extend(zip(source["gsm"][64*i:64*i+len(block)], correlations(pred, obs),
                        correlations(pred-target["center"][tgt_cols], obs-source["center"][src_cols])))
    mu = np.concatenate(means).astype(np.float64)
    def r(a,b):
        return float(correlations(a[None],b[None])[0])
    return rows,dict(target_centered_r=r(mu.mean(0)-center,liver-center),
        target_rmse=float(np.sqrt(np.mean((mu.mean(0)-liver)**2))),
        between_profile_rms=float(np.sqrt(mu.var(0).mean())),
        training_mean_rmse=float(np.sqrt(np.mean((center-liver)**2))))
