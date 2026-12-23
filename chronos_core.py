"""Core implementation of ChronosRef-ShopFloor (lightweight CPU version).

Implements the components of Section IV of the paper:
  context similarity S (Eq. 4), Top-K reference retrieval (Eq. 5), diversity/quality
  weights (Eq. 6), weighted mean and shrinkage covariance (Eqs. 7-8), normalized
  residual (Eq. 9), sliding residual energy and onset (Eq. 10), dual-encoder retrieval
  with InfoNCE (Eq. 11) and semantic scope hinge (Eq. 12), and selective diagnosis.
Covariance is diagonal (the paper's fallback when K < M).
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score


# ----------------------------------------------------------------------------- features
def band_log_energy(x: np.ndarray, fs: float, bands, n_bins: int) -> np.ndarray:
    """Time-normalized log band energies.

    x: (N, C) raw signal. Splits the execution into ``n_bins`` equal fractions of its
    duration (linear phase alignment) and returns (n_bins, C * len(bands)).
    """
    n, c = x.shape
    edges = np.linspace(0, n, n_bins + 1).astype(int)
    out = np.empty((n_bins, c * len(bands)), dtype=np.float32)
    for b in range(n_bins):
        seg = x[edges[b]:edges[b + 1]]
        seg = seg - seg.mean(0)
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))[:, None], axis=0)) ** 2 / len(seg)
        f = np.fft.rfftfreq(len(seg), 1.0 / fs)
        out[b] = np.concatenate([np.log(spec[(f >= lo) & (f < hi)].sum(0) + 1e-10) for lo, hi in bands])
    return out


# ----------------------------------------------------------------------------- references
class ReferenceModel:
    """Condition-matched healthy reference distribution."""

    def __init__(self, feats: np.ndarray, sim_fn, K=10, tau_w=0.1, n0=2.0, eps=1e-3,
                 weighted=True, diversity=True, rng=None):
        self.F = feats                      # (N, T, M) healthy pool
        self.sim_fn = sim_fn                # ctx_query -> (N,) similarities to pool
        self.K, self.tau_w, self.n0, self.eps = K, tau_w, n0, eps
        self.weighted, self.diversity = weighted, diversity
        self.rng = rng or np.random.default_rng(0)
        self.pool_var = feats.reshape(-1, feats.shape[-1]).var(0) + eps      # (M,)
        self.global_mu = feats.mean(0)                                        # (T, M)
        self.global_var = feats.var(0) + eps                                  # (T, M)

    def topk(self, ctx):
        s = self.sim_fn(ctx)
        jitter = self.rng.random(len(s)) * 1e-6        # random tie-breaking among equal contexts
        k = min(self.K, len(s))
        idx = np.argpartition(-(s + jitter), k - 1)[:k]
        return idx, s[idx]

    def weights(self, idx, s):
        w = np.exp(s / self.tau_w) if self.weighted else np.ones_like(s)
        if self.diversity and len(idx) > 2:
            X = self.F[idx].reshape(len(idx), -1)
            d = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
            thr = 0.5 * np.median(d[np.triu_indices(len(idx), 1)])
            n_dup = (d < thr).sum(1) - 1
            w = w / (1.0 + n_dup)
        return w / w.sum()

    def distribution(self, ctx):
        idx, s = self.topk(ctx)
        w = self.weights(idx, s)
        X = self.F[idx]
        mu = np.tensordot(w, X, 1)
        v = np.tensordot(w, (X - mu) ** 2, 1)
        k_eff = 1.0 / (w ** 2).sum()
        var = (k_eff * v + self.n0 * self.pool_var) / (k_eff + self.n0) + self.eps
        return mu, var, float(s.mean()), idx


def moving_energy(R: np.ndarray, L: int) -> np.ndarray:
    """A(t): mean of ||R||^2/M over a trailing window of L bins (valid positions only)."""
    e = (R ** 2).mean(1)
    L = min(L, len(e))
    return np.convolve(e, np.ones(L) / L, mode="valid")


def onset_from_energy(A: np.ndarray, eta: float, L: int):
    """First window whose energy exceeds eta; returns its center bin or None."""
    hit = np.flatnonzero(A > eta)
    return None if len(hit) == 0 else int(hit[0] + L // 2)


# ----------------------------------------------------------------------------- metrics
def detection_metrics(scores, labels, thr):
    scores, labels = np.asarray(scores), np.asarray(labels)
    return {
        "AUROC": roc_auc_score(labels, scores),
        "AUPRC": average_precision_score(labels, scores),
        "FPR": float((scores[labels == 0] > thr).mean()),
        "Recall": float((scores[labels == 1] > thr).mean()),
    }


def bootstrap_ci(fn, *arrays, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    m = len(arrays[0])
    vals = []
    for _ in range(n):
        i = rng.integers(0, m, m)
        try:
            vals.append(fn(*[np.asarray(a)[i] for a in arrays]))
        except ValueError:
            continue
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def risk_coverage(conf, correct):
    """Risk-coverage curve: accept cases in order of decreasing confidence."""
    order = np.argsort(-np.asarray(conf), kind="stable")
    err = 1.0 - np.asarray(correct, float)[order]
    n = np.arange(1, len(err) + 1)
    risk = np.cumsum(err) / n
    cov = n / len(err)
    return cov, risk


def aurc(conf, correct):
    cov, risk = risk_coverage(conf, correct)
    return float(risk.mean())


def risk_at_coverage(conf, correct, c=0.8):
    cov, risk = risk_coverage(conf, correct)
    return float(risk[np.searchsorted(cov, c)])


def ece(prob, correct, bins=10):
    prob, correct = np.asarray(prob), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & (prob < hi) if hi < 1 else (prob >= lo) & (prob <= hi)
        if m.any():
            total += m.mean() * abs(prob[m].mean() - correct[m].mean())
    return float(total)


# ----------------------------------------------------------------------------- retrieval
class DualEncoder:
    """Linear telemetry encoder f_theta and linear text encoder g_phi.

    Trained with InfoNCE over the full corpus (Eq. 11) plus an optional margin-based scope
    loss on semantic hard negatives (Eq. 12). Plain numpy with Adam.
    """

    def __init__(self, d=32, tau=0.1, margin=0.2, lam_s=1.0, lr=1e-2, wd=1e-4, epochs=300, seed=0):
        self.d, self.tau, self.margin, self.lam_s = d, tau, margin, lam_s
        self.lr, self.wd, self.epochs, self.seed = lr, wd, epochs, seed

    def fit(self, Q, T, pos, hard_mask=None):
        """Q: (n, Dq) queries, T: (J, Dt) document features, pos: (n,) positive doc index,
        hard_mask: (n, J) bool semantic hard negatives (None disables the scope loss)."""
        rng = np.random.default_rng(self.seed)
        n, J = len(Q), len(T)
        self.W = rng.normal(0, 0.05, (self.d, Q.shape[1]))
        self.V = rng.normal(0, 0.05, (self.d, T.shape[1]))
        params = [self.W, self.V]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        Y = np.zeros((n, J)); Y[np.arange(n), pos] = 1
        for ep in range(1, self.epochs + 1):
            zq, zt = Q @ self.W.T, T @ self.V.T                 # (n,d), (J,d)
            S = zq @ zt.T / self.tau
            S -= S.max(1, keepdims=True)
            P = np.exp(S); P /= P.sum(1, keepdims=True)
            G = (P - Y) / n                                      # dL/dS
            if hard_mask is not None and self.lam_s > 0:
                sp = (S * Y).sum(1, keepdims=True)
                viol = hard_mask & (self.margin / self.tau + S - sp > 0)
                Gh = viol.astype(float)
                Gh[np.arange(n), pos] -= viol.sum(1)
                G = G + self.lam_s * Gh / n
            G = G / self.tau
            gW = (G @ zt).T @ Q + self.wd * self.W
            gV = (G.T @ zq).T @ T + self.wd * self.V
            for i, (p, g) in enumerate(zip(params, [gW, gV])):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                p -= self.lr * (m[i] / (1 - 0.9 ** ep)) / (np.sqrt(v[i] / (1 - 0.999 ** ep)) + 1e-8)
        return self

    def scores(self, Q, T):
        return (Q @ self.W.T) @ (T @ self.V.T).T / self.tau


def rank_metrics(S, pos, allowed=None, inapplicable=None, k=5):
    """S: (n, J) scores. allowed: (n, J) bool applicability filter. Returns per-query arrays."""
    S = S.copy()
    if allowed is not None:
        S[~allowed] = -np.inf
    order = np.argsort(-S, 1)
    rank = np.argmax(order == pos[:, None], 1) + 1
    out = {
        "R@1": (rank <= 1).astype(float),
        "R@5": (rank <= 5).astype(float),
        "MRR": 1.0 / rank,
        "nDCG@5": np.where(rank <= 5, 1.0 / np.log2(rank + 1), 0.0),
        "top1": order[:, 0],
    }
    if inapplicable is not None:
        out["SV"] = inapplicable[order[:, :k]].mean(1)
    srt = np.take_along_axis(S, order[:, :2], 1)
    out["margin"] = srt[:, 0] - srt[:, 1]
    out["top_score"] = srt[:, 0]
    return out


def fit_calibrator(margin, correct):
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(np.asarray(margin), np.asarray(correct, float))
    return iso
