"""Fold membership and training-only gene means for ARCHS4."""
import hashlib

import numpy as np

import archs4_centering as ac


def split_labels(prep, species, n):
    labels = np.full(n, -1, dtype=np.int8)
    for fold in range(10):
        train, val = [ac.load_array(prep / f"{species}_fold{fold}_{role}_idx.npy")
                      for role in ("train", "val")]
        both = np.concatenate((train, val))
        ac.check(train.ndim == val.ndim == 1 and np.issubdtype(both.dtype, np.integer)
                 and np.array_equal(np.sort(both), np.arange(n)), "Invalid fold partition")
        ac.check(len(val) > 0 and np.all(labels[val] == -1), "Empty or repeated validation assignment")
        labels[val] = fold
    ac.check(np.all(labels >= 0), "Unassigned validation rows")
    return labels


def training_means(matrix, labels, batch=256):
    sums = np.zeros((10, matrix.shape[1]), dtype=np.float64)
    direct = np.zeros(matrix.shape[1], dtype=np.float64)
    sizes = np.bincount(labels, minlength=10)
    for start in range(0, len(labels), batch):
        block = matrix[start:start+batch]
        assigned = labels[start:start+batch]
        ac.check(np.isfinite(block).all(), "Nonfinite pool expression")
        for fold in np.unique(assigned):
            sums[fold] += block[assigned == fold].sum(axis=0, dtype=np.float64)
        direct += block[assigned != 0].sum(axis=0, dtype=np.float64)
    means = (sums.sum(axis=0) - sums) / (len(labels) - sizes[:, None])
    np.testing.assert_allclose(means[0], direct / (len(labels)-sizes[0]), rtol=1e-10, atol=1e-10)
    return means


def prepare(args):
    prep = args.root / "preprocessed"
    for fold in range(10):
        for suffix in ("normal", "normal_m2h"):
            if not (args.root / "models" / f"fold_{fold}_{suffix}.pt").is_file():
                raise FileNotFoundError(f"Missing fold {fold} checkpoint {suffix}")
        for prefix in ("", "liver_"):
            for direction in ac.DIRECTIONS:
                for kind in ("", "_summary"):
                    path = args.root / "evaluation" / f"{prefix}orthologue_{direction}{kind}_fold{fold}.csv"
                    if not path.is_file():
                        raise FileNotFoundError(path)
    for species in ac.SPECIES:
        print(f"Preparing ten {species} training means", flush=True)
        matrix = ac.load_array(prep / f"{species}_X.npy")
        labels = split_labels(prep, species, len(matrix))
        np.save(args.run / f"{species}_genes.npy", ac.load_array(prep / f"{species}_genes.npy").astype(str))
        np.save(args.run / f"{species}_means.npy", training_means(matrix, labels))


def axis_digest(ids):
    digest = hashlib.sha256()
    for gsm in ids:
        digest.update((str(gsm)+"\n").encode())
    return digest.hexdigest()
