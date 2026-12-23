"""Shortcut analysis for the Bosch results (RQ1).

Anomalies in the Bosch data cluster by machine and timeframe (e.g. 39 of 124 executions in
Feb 2019 are anomalous). This script checks that detector scores are not merely exploiting that:
  1. a signal-free predictor that scores each test execution by the training-fold anomaly rate
     of its (machine, timeframe) or (process) group;
  2. AUROC computed *within* each timeframe and within each machine (weighted by #anomalies).
Requires results/bosch_predictions.csv.gz from run_bosch.py. Writes results/bosch_shortcut.csv.
"""
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from run_bosch import load_dataset, splits

RES = pathlib.Path(__file__).resolve().parent / "results"
METHODS = ["global_mean", "per_condition_mean", "unweighted_k_mean", "channel_z", "chronosrag"]


def signal_free(meta, protocol, key):
    aucs, aps = [], []
    for seed in range(5):
        sc = np.full(len(meta), np.nan)
        for _, _, test in splits(meta, protocol, seed):
            tr = np.setdiff1d(np.arange(len(meta)), test)
            rate = meta.iloc[tr].groupby(key).y.mean()
            prior = meta.y.iloc[tr].mean()
            groups = meta.iloc[test][key].apply(tuple, axis=1) if len(key) > 1 else meta.iloc[test][key[0]]
            sc[test] = [rate.get(g, prior) for g in groups]
        m = ~np.isnan(sc)
        aucs.append(roc_auc_score(meta.y.values[m], sc[m]))
        aps.append(average_precision_score(meta.y.values[m], sc[m]))
    return np.mean(aucs), np.mean(aps)


def within(pred, meta, method, col):
    d = pred[(pred.protocol == "cv5") & (pred.method == method)].merge(
        meta[[col]].reset_index().rename(columns={"index": "i"}), on="i")
    vals, w = [], []
    for _, g in d.groupby(["seed", col]):
        if 0 < g.y.sum() < len(g):
            vals.append(roc_auc_score(g.y, g.score))
            w.append(g.y.sum())
    return np.average(vals, weights=w)


def main():
    _, meta = load_dataset()
    pred = pd.read_csv(RES / "bosch_predictions.csv.gz")
    rows = []
    for proto in ("cv5", "lomo", "chrono"):
        for key in (["machine", "tf"], ["process"]):
            auc, ap = signal_free(meta, proto, key)
            rows.append({"analysis": f"signal_free[{'+'.join(key)}]", "protocol": proto, "AUROC": auc, "AUPRC": ap})
    for m in METHODS:
        rows.append({"analysis": f"within_timeframe[{m}]", "protocol": "cv5", "AUROC": within(pred, meta, m, "tf")})
        rows.append({"analysis": f"within_machine[{m}]", "protocol": "cv5", "AUROC": within(pred, meta, m, "machine")})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "bosch_shortcut.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
