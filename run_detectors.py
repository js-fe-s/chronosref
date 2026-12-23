"""Standard normal-only detectors on the Bosch CNC data, under the same splits and calibration
as run_bosch.py.

Detectors (all trained on the healthy pool only, thresholds at the 95% quantile of healthy
calibration scores):
  pca        - PCA reconstruction error (95% variance)
  iforest    - isolation forest
  knn        - mean Euclidean distance to the 5 nearest healthy executions
  ae         - MLP autoencoder, reconstruction error
  ctx_ae     - context-conditioned autoencoder: input = features + one-hot(machine, process)
               + standardized time; reconstructs the features only
Features: the same 64-bin x 15 log band energies, flattened and standardized on the pool.

Usage:  python run_detectors.py         -> results/bosch_detectors_{predictions.csv.gz,summary.csv}
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor

from run_bosch import RES, SEEDS, TARGET_FPR, TF_ORDER, load_dataset, splits, summarize

DETECTORS = ["pca", "iforest", "knn", "ae", "ctx_ae"]


def context_matrix(meta, idx, machines, processes, mu_m, sd_m):
    m = (meta.machine.values[idx][:, None] == machines[None]).astype(float)
    p = (meta.process.values[idx][:, None] == processes[None]).astype(float)
    t = ((meta.months.values[idx] - mu_m) / sd_m)[:, None]
    return np.hstack([m, p, t])


def fit_score(F, meta, pool, query_sets, seed):
    """Fit all detectors on pool; return {name: [scores for each array in query_sets]}."""
    mu, sd = F[pool].mean(0), F[pool].std(0) + 1e-6
    Z = lambda idx: (F[idx] - mu) / sd
    Zp = Z(pool)
    out = {}

    pca = PCA(n_components=0.95, random_state=seed).fit(Zp)
    out["pca"] = [((Z(q) - pca.inverse_transform(pca.transform(Z(q)))) ** 2).mean(1) for q in query_sets]

    iso = IsolationForest(n_estimators=300, random_state=seed).fit(Zp)
    out["iforest"] = [-iso.score_samples(Z(q)) for q in query_sets]

    nn = NearestNeighbors(n_neighbors=min(5, len(pool))).fit(Zp)
    out["knn"] = [nn.kneighbors(Z(q))[0].mean(1) for q in query_sets]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        ae = MLPRegressor(hidden_layer_sizes=(128, 32, 128), alpha=1e-3, learning_rate_init=1e-3,
                          max_iter=150, early_stopping=True, random_state=seed).fit(Zp, Zp)
        out["ae"] = [((Z(q) - ae.predict(Z(q))) ** 2).mean(1) for q in query_sets]

        machines, processes = np.unique(meta.machine.values[pool]), np.unique(meta.process.values[pool])
        mu_m, sd_m = meta.months.values[pool].mean(), meta.months.values[pool].std() + 1e-6
        C = lambda idx: context_matrix(meta, idx, machines, processes, mu_m, sd_m)
        cae = MLPRegressor(hidden_layer_sizes=(128, 32, 128), alpha=1e-3, learning_rate_init=1e-3,
                           max_iter=150, early_stopping=True, random_state=seed).fit(np.hstack([Zp, C(pool)]), Zp)
        out["ctx_ae"] = [((Z(q) - cae.predict(np.hstack([Z(q), C(q)]))) ** 2).mean(1) for q in query_sets]
    return out


def records(meta, proto, seed, cal, test, sc):
    recs = []
    for name, (s_cal, s_test) in sc.items():
        thr = np.quantile(s_cal, 1 - TARGET_FPR)
        for i, s in zip(test, s_test):
            recs.append({"protocol": proto, "seed": seed, "method": name, "i": i, "score": float(s),
                         "alarm": s > thr, "y": meta.y.values[i], "process": meta.process.values[i]})
    return recs


def run_task(F, meta, proto, seed, pool, cal, test):
    return records(meta, proto, seed, cal, test, fit_score(F, meta, pool, [cal, test], seed))


def main():
    from joblib import Parallel, delayed
    t0 = time.time()
    X, meta = load_dataset()
    F = X.reshape(len(X), -1)
    tf = meta.tf.map(TF_ORDER.index).values
    tasks = []
    for seed in SEEDS:
        for proto in ("cv5", "lomo", "chrono"):
            for pool, cal, test in splits(meta, proto, seed):
                tasks.append((proto, seed, pool, cal, test))
        for pool, cal, test in splits(meta, "cv5", seed):
            for k in np.unique(tf[test]):
                tasks.append(("past_only", seed, pool[tf[pool] <= k], cal[tf[cal] <= k], test[tf[test] == k]))
    print(f"{len(tasks)} fits", flush=True)
    out = Parallel(n_jobs=12, verbose=5)(delayed(run_task)(F, meta, *t) for t in tasks)
    pred = pd.DataFrame([r for rs in out for r in rs])
    pred.to_csv(RES / "bosch_detectors_predictions.csv.gz", index=False)
    summarize(pred).to_csv(RES / "bosch_detectors_summary.csv", index=False)
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
