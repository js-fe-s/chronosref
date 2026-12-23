"""Condition-matched PCA, exactly as pre-specified in PREREGISTRATION_matched_pca.md.

Usage:  python run_matched_pca.py   -> results/matched_pca_{predictions.csv.gz,summary.csv}
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from run_bosch import RES, SEEDS, TARGET_FPR, TF_ORDER, Scorers, load_dataset, splits, summarize
import run_nasa

K_MPCA, VAR = 20, 0.95


def mpca_score(z, Zref):
    """Reconstruction error of z (D,) under PCA fitted on Zref (K, D)."""
    mu = Zref.mean(0)
    _, s, Vt = np.linalg.svd(Zref - mu, full_matrices=False)
    ev = s ** 2
    n = min(int(np.searchsorted(np.cumsum(ev) / ev.sum(), VAR) + 1), len(Zref) - 1)
    V = Vt[:n]
    r = (z - mu) - ((z - mu) @ V.T) @ V
    return float((r ** 2).mean())


def score_split(F, meta, pool, cal, test, rng, fields):
    sc = Scorers(F.reshape(len(F), 1, -1), meta, pool, rng, K=min(K_MPCA, len(pool)), fields=fields)
    mu, sd = F[pool].mean(0), F[pool].std(0) + 1e-6
    Zp = (F[pool] - mu) / sd

    def s(i):
        idx, _ = sc.ref.topk(sc.ctx(i))
        return mpca_score((F[i] - mu) / sd, Zp[idx])

    return [s(i) for i in cal], [s(i) for i in test]


def recs(meta, proto, seed, test, s_cal, s_test):
    thr = np.quantile(s_cal, 1 - TARGET_FPR)
    return [{"protocol": proto, "seed": seed, "method": "matched_pca", "i": i, "score": v, "alarm": v > thr,
             "y": meta.y.values[i], "process": meta.process.values[i]} for i, v in zip(test, s_test)]


def main():
    t0 = time.time()
    out = []
    X, meta = load_dataset()
    F = X.reshape(len(X), -1)
    tf = meta.tf.map(TF_ORDER.index).values
    bosch_fields = ("machine", "process", "months")
    for seed in SEEDS:
        rng = np.random.default_rng(3000 + seed)
        for proto in ("cv5", "lomo", "chrono"):
            for pool, cal, test in splits(meta, proto, seed):
                out += recs(meta, proto, seed, test, *score_split(F, meta, pool, cal, test, rng, bosch_fields))
        for pool, cal, test in splits(meta, "cv5", seed):
            for k in np.unique(tf[test]):
                p, c, t = pool[tf[pool] <= k], cal[tf[cal] <= k], test[tf[test] == k]
                out += recs(meta, "past_only", seed, t, *score_split(F, meta, p, c, t, rng, bosch_fields))
        print(f"bosch seed {seed} {time.time()-t0:.0f}s", flush=True)
    bosch = pd.DataFrame(out)
    bosch.to_csv(RES / "matched_pca_predictions.csv.gz", index=False)
    summarize(bosch).to_csv(RES / "matched_pca_summary.csv", index=False)

    Xn, mn = run_nasa.load()
    Fn = Xn.reshape(len(Xn), -1)
    out = []
    for seed in SEEDS:
        rng = np.random.default_rng(3100 + seed)
        rng_split = np.random.default_rng(seed)
        for case in sorted(mn.case.unique()):
            # identical split construction to run_nasa.main (same split generator)
            test = np.flatnonzero(mn.case.values == case)
            h = rng_split.permutation(np.flatnonzero((mn.case.values != case) & (mn.y.values == 0)))
            n_cal = int(0.2 * len(h))
            cal, pool = h[:n_cal], h[n_cal:]
            out += recs(mn, "loco", seed, test, *score_split(Fn, mn, pool, cal, test, rng, ("machine", "process")))
    nasa = pd.DataFrame(out)
    nasa.to_csv(RES / "nasa_matched_pca_predictions.csv.gz", index=False)
    summarize(nasa, min_healthy=5).to_csv(RES / "nasa_matched_pca_summary.csv", index=False)
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
