"""Second dataset for RQ1/RQ2: NASA milling (Goebel & Agogino), 16 cases = 8 settings x 2 inserts.

Context c = (material, depth of cut, feed); cutting speed is constant (200 m/min). A run is labeled
worn (y=1) if the measured flank wear VB > 0.3 mm; runs without a VB measurement are excluded.
Protocol: leave-one-case-out (the test insert is never seen); 20% of the healthy pool is held out for
calibration (5% target FPR). Same method code, baselines, and standard detectors as for Bosch.

Usage:  python run_nasa.py   -> results/nasa_{predictions.csv.gz,summary.csv}
"""
from __future__ import annotations

import pathlib
import time

import numpy as np
import pandas as pd
from scipy.io import loadmat

from run_bosch import ABL_METHODS, RQ1_METHODS, RQ2_METHODS, SEEDS, TARGET_FPR, Scorers, summarize
from run_detectors import fit_score

ROOT = pathlib.Path(__file__).resolve().parent
RES = ROOT / "results"
CHANNELS = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
N_BINS = 16
VB_LIMIT = 0.3


def load():
    d = loadmat(ROOT / "data" / "nasa_milling" / "mill.mat", squeeze_me=True)["mill"]
    feats, rows = [], []
    for r in d:
        if np.isnan(r["VB"]):
            continue
        x = np.stack([np.asarray(r[c], float) for c in CHANNELS], 1)
        if not np.isfinite(x).all() or np.abs(x).max() > 100:  # corrupted recording (case 2, run 1)
            continue
        edges = np.linspace(0, len(x), N_BINS + 1).astype(int)
        f = []
        for b in range(N_BINS):
            seg = x[edges[b]:edges[b + 1]]
            f.append(np.concatenate([seg.mean(0), np.log(seg.std(0) + 1e-3)]))
        feats.append(np.array(f, dtype=np.float32))
        cond = f"{'iron' if r['material'] == 1 else 'steel'}_d{r['DOC']}_f{r['feed']}"
        rows.append({"case": int(r["case"]), "run": int(r["run"]), "VB": float(r["VB"]),
                     "y": int(r["VB"] > VB_LIMIT), "machine": "iron" if r["material"] == 1 else "steel",
                     "process": cond, "months": 0})
    return np.stack(feats), pd.DataFrame(rows)


def main():
    t0 = time.time()
    X, meta = load()
    F = X.reshape(len(X), -1)
    methods = sorted(set(RQ1_METHODS + RQ2_METHODS + ABL_METHODS))
    recs = []
    for seed in SEEDS:
        rng = np.random.default_rng(100 + seed)
        rng_split = np.random.default_rng(seed)
        for case in sorted(meta.case.unique()):
            test = np.flatnonzero(meta.case.values == case)
            h = rng_split.permutation(np.flatnonzero((meta.case.values != case) & (meta.y.values == 0)))
            n_cal = int(0.2 * len(h))
            cal, pool = h[:n_cal], h[n_cal:]
            sc = Scorers(X, meta, pool, rng, fields=("machine", "process"))
            cal_s = {m: [] for m in methods}
            for i in cal:
                for m, (s, _) in sc.run(i, methods=methods).items():
                    cal_s[m].append(s)
            scores = {m: [sc.run(i, methods=[m])[m][0] for i in test] for m in methods}
            det = fit_score(F, meta, pool, [cal, test], seed)
            for m, (c, s) in det.items():
                cal_s[m], scores[m] = list(c), list(s)
            for m in scores:
                thr = np.quantile(cal_s[m], 1 - TARGET_FPR)
                for i, s in zip(test, scores[m]):
                    recs.append({"protocol": "loco", "seed": seed, "method": m, "i": i, "score": float(s),
                                 "alarm": s > thr, "y": meta.y.values[i], "process": meta.process.values[i]})
        print(f"seed {seed} done {time.time()-t0:.0f}s", flush=True)
    pred = pd.DataFrame(recs)
    pred.to_csv(RES / "nasa_predictions.csv.gz", index=False)
    summarize(pred, min_healthy=5).to_csv(RES / "nasa_summary.csv", index=False)
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
