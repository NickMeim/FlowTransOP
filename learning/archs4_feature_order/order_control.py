"""Matched guidance, encoding and external liver scoring for full-fold fits."""
import random

import numpy as np
import torch

import evaluate_translation as et
from archs4_centering import correlations
from transact_utility_gpu import transact_align_gpu


SPECIES = ("human", "mouse")
ORDERS = (0, 1701, 1702)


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
    for i, block in enumerate(z.split(64)):
        pred = decoder(et.flow_step_n(flow, block))[0].cpu().numpy()[:, tgt_cols]
        obs = source["test"][64*i:64*i+len(block)].numpy()[:, src_cols]
        rows.extend(zip(source["gsm"][64*i:64*i+len(block)], correlations(pred, obs),
                        correlations(pred-target["center"][tgt_cols], obs-source["center"][src_cols])))
    return rows


@torch.no_grad()
def guidance(mouse, human):
    reset(113)
    m, h, _, _ = transact_align_gpu(mouse[:128], human[:128], n_src_pcs=75, n_tgt_pcs=75,
                                    n_pv=30, kernel="rbf", gamma=5e-4)
    c = (h-h.mean(0)) @ (m-m.mean(0)).T
    return torch.relu(c/c.max()).cpu().numpy()
