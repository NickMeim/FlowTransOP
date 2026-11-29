"""Training-only expression baselines; frozen TRANSACT-style reference alignment.

This is a new reference-bank predictor, NOT an exact reproduction of legacy
minibatch guidance. It keeps positional RBF cross-kernels, with explicit
out-of-sample centering and sample-consistent principal-vector interpolation.
"""
import numpy as np
from scipy.linalg import eigh

from revision_metrics import matrix


def validate_ids(ids, n, label):
    ids = [str(x) for x in ids]
    if len(ids) != n or len(set(ids)) != n or any(not x.strip() for x in ids):
        raise ValueError(f"{label}: missing, repeated, or mismatched sample IDs")
    return ids


def validate_holdout(train_source_ids, train_target_ids, source_ids, target_ids):
    """Within-cell split-gene evaluation: the two halves must belong to the same sample."""
    ts, tt, qs, qt = [validate_ids(x, len(x), label) for x, label in
                      ((train_source_ids, "training source"), (train_target_ids, "training target"),
                       (source_ids, "validation source"), (target_ids, "validation target"))]
    if qs != qt:
        raise ValueError("Within-cell validation source/target sample IDs must match in order")
    if (set(ts) | set(tt)) & (set(qs) | set(qt)):
        raise ValueError("Training/validation sample overlap on at least one domain")


def mean_predictor(train_target, n_queries):
    return np.repeat(matrix(train_target, "training targets").mean(axis=0)[None, :], n_queries, axis=0)


def weighted_average(weights, train_target):
    weights, targets = matrix(weights, "weights"), matrix(train_target, "training targets")
    if weights.shape[1] != len(targets) or (weights < 0).any():
        raise ValueError("Weights must be nonnegative with one column per training target")
    totals = weights.sum(axis=1)
    fallback = totals <= 0
    normalized = np.divide(weights, totals[:, None], out=np.zeros_like(weights), where=totals[:, None] > 0)
    normalized[fallback] = 1 / len(targets)
    return normalized @ targets, fallback, normalized


def rbf(a, b, gamma):
    squared = np.maximum((a*a).sum(1)[:, None] + (b*b).sum(1)[None, :] - 2*a@b.T, 0)
    return np.exp(-gamma * squared)


def center(k):
    return k - k.mean(0)[None, :] - k.mean(1)[:, None] + k.mean()


def project_center(k, reference_column_mean, reference_grand_mean):
    return k - k.mean(1)[:, None] - reference_column_mean[None, :] + reference_grand_mean


def kpca(k, components):
    # Rank truncation avoids amplifying null directions into arbitrary guidance.
    count = min(components, len(k) - 1)
    values, vectors = eigh((k + k.T)/2, subset_by_index=[len(k)-count, len(k)-1])
    keep = values > max(1e-12, float(values.max()) * 1e-12)
    if not keep.any():
        raise ValueError("Training reference has no nonconstant kernel components")
    return (vectors[:, keep][:, ::-1] / np.sqrt(values[keep][::-1])[None, :]).T


def ks_statistic(a, b):
    points = np.sort(np.concatenate((a, b)))
    return np.max(np.abs(np.searchsorted(np.sort(a), points, side="right")/len(a)
                         - np.searchsorted(np.sort(b), points, side="right")/len(b)))


def geodesic(theta, tau):
    denominator = np.sin(theta)
    near_zero = np.abs(denominator) < 1e-8
    a = np.divide(np.sin((1-tau)*theta), denominator, out=np.array(1-tau, dtype=float), where=~near_zero)
    b = np.divide(np.sin(tau*theta), denominator, out=np.array(tau, dtype=float), where=~near_zero)
    return a, b


class FrozenReferenceAlignment:
    def __init__(self, gamma=5e-4, n_pcs=75, n_pv=30):
        if gamma <= 0 or not np.isfinite(gamma) or min(n_pcs, n_pv) < 1:
            raise ValueError("Invalid alignment configuration")
        self.gamma, self.n_pcs, self.n_pv = gamma, n_pcs, n_pv

    def fit(self, source, target):
        source, target = matrix(source, "source training"), matrix(target, "target training")
        if min(len(source), len(target)) < 2:
            raise ValueError("At least two training rows per domain are required")
        self.source_mean, self.target_mean = source.mean(0), target.mean(0)
        self.source_scale = np.maximum(source.std(0), 1e-7)
        self.target_scale = np.maximum(target.std(0), 1e-7)
        self.source = (source-self.source_mean)/self.source_scale
        self.target = (target-self.target_mean)/self.target_scale
        common = min(source.shape[1], target.shape[1])
        ks = rbf(self.source, self.source, self.gamma)
        kt = rbf(self.target, self.target, self.gamma)
        kst = rbf(self.source[:, :common], self.target[:, :common], self.gamma)
        for key, k in (("ss", ks), ("tt", kt), ("st", kst), ("ts", kst.T)):
            setattr(self, key+"_column_mean", k.mean(0))
            setattr(self, key+"_grand_mean", np.array(k.mean()))
        ks, kt, kst = center(ks), center(kt), center(kst)
        alpha_s, alpha_t = kpca(ks, self.n_pcs), kpca(kt, self.n_pcs)
        u, sigma, vt = np.linalg.svd(alpha_s @ kst @ alpha_t.T, full_matrices=False)
        n = min(self.n_pv, len(sigma))
        self.rho_s, self.rho_t = u[:, :n].T @ alpha_s, vt[:n] @ alpha_t
        theta = np.arccos(np.clip(sigma[:n], 0, 1))
        ss, st = ks @ self.rho_s.T, kst @ self.rho_t.T
        ts, tt = kst.T @ self.rho_s.T, kt @ self.rho_t.T
        self.tau = np.zeros(n)
        for q in range(n):
            best = np.inf
            for tau in np.linspace(0, 1, 21):
                a, b = geodesic(theta[q:q+1], np.array([tau]))
                value = ks_statistic(a*ss[:, q]+b*st[:, q], a*ts[:, q]+b*tt[:, q])
                if value < best:
                    best, self.tau[q] = value, tau
        self.a, self.b = geodesic(theta, self.tau)
        zs, zt = ss*self.a + st*self.b, ts*self.a + tt*self.b
        order = np.argsort((zs.var(0)+zt.var(0))/2)[::-1]
        self.rho_s, self.rho_t = self.rho_s[order], self.rho_t[order]
        self.a, self.b, self.tau = self.a[order], self.b[order], self.tau[order]
        self.source_score_mean, self.target_score_mean = zs[:, order].mean(0), zt[:, order].mean(0)
        self.fitted_source_scores = zs[:, order]-self.source_score_mean
        self.fitted_target_scores = zt[:, order]-self.target_score_mean
        return self

    def transform(self, queries, domain):
        if domain not in ("source", "target"):
            raise ValueError("Unknown domain")
        q = matrix(queries, "queries")
        mean, scale = getattr(self, domain+"_mean"), getattr(self, domain+"_scale")
        if q.shape[1] != len(mean):
            raise ValueError("Query feature count mismatch")
        q = (q-mean)/scale
        common = min(self.source.shape[1], self.target.shape[1])
        if domain == "source":
            s, t = rbf(q, self.source, self.gamma), rbf(q[:, :common], self.target[:, :common], self.gamma)
            skey, tkey = "ss", "st"
        else:
            s, t = rbf(q[:, :common], self.source[:, :common], self.gamma), rbf(q, self.target, self.gamma)
            skey, tkey = "ts", "tt"
        s = project_center(s, getattr(self, skey+"_column_mean"), getattr(self, skey+"_grand_mean"))
        t = project_center(t, getattr(self, tkey+"_column_mean"), getattr(self, tkey+"_grand_mean"))
        return (s@self.rho_s.T)*self.a + (t@self.rho_t.T)*self.b - getattr(self, domain+"_score_mean")

    def save(self, path):
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            obj = cls(float(data["gamma"]), int(data["n_pcs"]), int(data["n_pv"]))
            obj.__dict__.update({key: data[key].copy() for key in data.files})
        return obj


def predict_weighted(alignment, query, target_train, direction):
    domain, reference = ("source", alignment.fitted_target_scores) if direction == "source_to_target" else ("target", alignment.fitted_source_scores)
    if direction not in ("source_to_target", "target_to_source"):
        raise ValueError("Unknown direction")
    similarity = np.maximum(alignment.transform(query, domain) @ reference.T, 0)
    # Legacy max-normalization is a positive common factor; it cancels in
    # row-normalized weighted averages. Zero rows fall back to the training mean.
    return weighted_average(similarity, target_train)
