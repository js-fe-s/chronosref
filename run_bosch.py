"""RQ1, RQ2, ablations, and sensitivity analyses on the Bosch CNC machining dataset.

Data: https://github.com/boschresearch/CNC_Machining (CC-BY-4.0). Three machines (M01-M03),
15 processes (OP00-OP14), six timeframes (Feb 2019 - Aug 2021), triaxial vibration at 2 kHz,
execution-level labels good/bad. Context c = (machine, process, timeframe).

Usage:  python run_bosch.py            (writes results/bosch_*.csv and figures)
"""
from __future__ import annotations

import json
import pathlib
import time

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from chronos_core import (ReferenceModel, band_log_energy, bootstrap_ci, detection_metrics,
                          moving_energy, onset_from_energy)

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data" / "bosch_cnc" / "data"
RES = ROOT / "results"
FS = 2000.0
BANDS = [(2, 20), (20, 80), (80, 250), (250, 600), (600, 1000)]
N_BINS, L_WIN, K_DEF = 64, 8, 10
SEEDS = [0, 1, 2, 3, 4]
TARGET_FPR = 0.05
MONTH = {"Feb": 2, "Aug": 8}
TF_ORDER = ["Feb_2019", "Aug_2019", "Feb_2020", "Aug_2020", "Feb_2021", "Aug_2021"]


# ----------------------------------------------------------------------------- data
def load_dataset():
    cache = RES / "bosch_features.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["X"], pd.DataFrame(json.loads(str(z["meta"])))
    rows, feats = [], []
    for p in sorted(DATA.glob("*/*/*/*.h5")):
        machine, process, label = p.parts[-4], p.parts[-3], p.parts[-2]
        _, mon, yr, _, ex = p.stem.split("_")
        with h5py.File(p) as h:
            x = h["vibration_data"][()].astype(np.float64)
        feats.append(band_log_energy(x, FS, BANDS, N_BINS))
        rows.append({"file": p.stem, "path": str(p.relative_to(DATA)), "machine": machine,
                     "process": process, "y": int(label == "bad"), "tf": f"{mon}_{yr}",
                     "months": int(yr) * 12 + MONTH[mon], "n": len(x)})
    X = np.stack(feats)
    meta = pd.DataFrame(rows)
    RES.mkdir(exist_ok=True)
    np.savez_compressed(cache, X=X, meta=json.dumps(rows))
    return X, meta


def make_sim(meta_pool, fields=("machine", "process", "months"), alpha=0.2, beta=0.8, h=6.0):
    """Eq. 4: S = alpha*S_cont + beta*S_cat (no semantic term for this dataset)."""
    mach, proc, mon = meta_pool.machine.values, meta_pool.process.values, meta_pool.months.values
    cat = [f for f in fields if f in ("machine", "process")]

    def sim(ctx):
        s_cat = np.zeros(len(mach))
        for f in cat:
            s_cat += (mach == ctx["machine"]) if f == "machine" else (proc == ctx["process"])
        s_cat = s_cat / max(len(cat), 1)
        s_cont = np.exp(-((mon - ctx["months"]) ** 2) / (2 * h * h)) if "months" in fields else np.zeros(len(mon))
        a = alpha if "months" in fields else 0.0
        b = beta if cat else 0.0
        return (a * s_cont + b * s_cat) / max(a + b, 1e-9)

    return sim


# ----------------------------------------------------------------------------- scorers
def score(x, mu, var, onset=True):
    R = (x - mu) / np.sqrt(var)
    A = moving_energy(R, L_WIN) if onset else np.array([(R ** 2).mean()])
    return float(A.max()), A


class Scorers:
    """All reference / residual variants evaluated against one healthy pool."""

    def __init__(self, X, meta, pool_idx, rng, K=K_DEF, fields=("machine", "process", "months")):
        self.X, self.meta, self.pool = X, meta, pool_idx
        self.Fp, self.mp = X[pool_idx], meta.iloc[pool_idx].reset_index(drop=True)
        self.rng = rng
        sim = make_sim(self.mp, fields)
        self.sim = sim
        self.ref = ReferenceModel(self.Fp, sim, K=K, rng=rng)
        self.ref_nodiv = ReferenceModel(self.Fp, sim, K=K, diversity=False, weighted=False, rng=rng)
        self.ref_K1 = ReferenceModel(self.Fp, sim, K=1, rng=rng)
        self.proc_mu = {p: self.Fp[(self.mp.process == p).values].mean(0)
                        for p in self.mp.process.unique()}
        self.flat = self.Fp.reshape(len(self.Fp), -1)

    def ctx(self, i):
        r = self.meta.iloc[i]
        return {"machine": r.machine, "process": r.process, "months": r.months}

    def run(self, i, x=None, methods=None):
        x = self.X[i] if x is None else x
        c = self.ctx(i)
        pv, R = self.ref.pool_var, self.ref
        mu_c, var_c, cref, idx = R.distribution(c)
        out = {}
        m = methods or ALL_METHODS
        if "global_mean" in m: out["global_mean"] = score(x, R.global_mu, pv)
        if "per_condition_mean" in m: out["per_condition_mean"] = score(x, self.proc_mu.get(c["process"], R.global_mu), pv)
        if "most_recent" in m:
            same = np.flatnonzero((self.mp.machine == c["machine"]).values & (self.mp.process == c["process"]).values)
            if len(same) == 0:
                same = np.flatnonzero((self.mp.process == c["process"]).values)
            if len(same) == 0:
                same = np.arange(len(self.mp))
            best = same[self.mp.months.values[same] == self.mp.months.values[same].max()]
            out["most_recent"] = score(x, self.Fp[self.rng.choice(best)], pv)
        if "nearest_contextual" in m:
            j, _ = self.ref_K1.topk(c)
            out["nearest_contextual"] = score(x, self.Fp[j[0]], pv)
        if "signal_nn" in m:
            j = np.argmin(((self.flat - x.reshape(-1)) ** 2).sum(1))
            out["signal_nn"] = score(x, self.Fp[j], pv)
        if "unweighted_k_mean" in m:
            j, _ = R.topk(c)
            out["unweighted_k_mean"] = score(x, self.Fp[j].mean(0), pv)
        if "chronosrag" in m: out["chronosrag"] = score(x, mu_c, var_c)
        # RQ2 residual representations
        if "raw" in m: out["raw"] = score(x, R.global_mu, np.ones_like(pv))
        if "global_residual" in m: out["global_residual"] = score(x, R.global_mu, R.global_var)
        if "matched_difference" in m: out["matched_difference"] = score(x, mu_c, np.ones_like(pv))
        if "channel_z" in m: out["channel_z"] = score(x, mu_c, np.broadcast_to(var_c.mean(0), var_c.shape))
        # ablations
        if "abl_no_context" in m:
            j = self.rng.choice(len(self.Fp), R.K, replace=False)
            Xr = self.Fp[j]
            v = (R.K * Xr.var(0) + R.n0 * pv) / (R.K + R.n0) + R.eps
            out["abl_no_context"] = score(x, Xr.mean(0), v)
        if "abl_K1" in m:
            mu1, var1, _, _ = self.ref_K1.distribution(c)
            out["abl_K1"] = score(x, mu1, var1)
        if "abl_no_diversity" in m:
            mu2, var2, _, _ = self.ref_nodiv.distribution(c)
            out["abl_no_diversity"] = score(x, mu2, var2)
        if "abl_no_cov_norm" in m: out["abl_no_cov_norm"] = score(x, mu_c, pv)
        if "abl_no_onset" in m: out["abl_no_onset"] = score(x, mu_c, var_c, onset=False)
        return out


RQ1_METHODS = ["global_mean", "per_condition_mean", "most_recent", "nearest_contextual", "signal_nn",
               "unweighted_k_mean", "chronosrag"]
RQ2_METHODS = ["raw", "global_residual", "matched_difference", "channel_z", "chronosrag"]
ABL_METHODS = ["chronosrag", "abl_no_context", "abl_K1", "abl_no_diversity", "abl_no_cov_norm", "abl_no_onset"]
ALL_METHODS = sorted(set(RQ1_METHODS + RQ2_METHODS + ABL_METHODS))


# ----------------------------------------------------------------------------- protocols
def splits(meta, protocol, seed):
    """Yields (pool_idx, cal_idx, test_idx). Pool/cal are healthy only; 20% of healthy training -> cal."""
    rng = np.random.default_rng(seed)
    y = meta.y.values

    def pool_cal(train):
        h = rng.permutation(train[y[train] == 0])
        n_cal = int(0.2 * len(h))
        return h[n_cal:], h[:n_cal]

    if protocol == "cv5":
        folds = np.empty(len(meta), int)
        for lab in (0, 1):
            ids = rng.permutation(np.flatnonzero(y == lab))
            folds[ids] = np.arange(len(ids)) % 5
        for f in range(5):
            p, c = pool_cal(np.flatnonzero(folds != f))
            yield p, c, np.flatnonzero(folds == f)
    elif protocol == "lomo":
        for mach in sorted(meta.machine.unique()):
            p, c = pool_cal(np.flatnonzero(meta.machine.values != mach))
            yield p, c, np.flatnonzero(meta.machine.values == mach)
    elif protocol == "chrono":
        tf = meta.tf.map(TF_ORDER.index).values
        for k in range(1, len(TF_ORDER)):
            p, c = pool_cal(np.flatnonzero(tf < k))
            yield p, c, np.flatnonzero(tf == k)


def evaluate(X, meta, protocol, seed, methods, K=K_DEF, fields=("machine", "process", "months"),
             contam=0.0):
    recs = []
    rng = np.random.default_rng(1000 + seed)
    for pool, cal, test in splits(meta, protocol, seed):
        if contam > 0:  # healthy-pool contamination with faulty executions from the training side
            bad_train = np.setdiff1d(np.flatnonzero(meta.y.values == 1), test)
            n_add = min(int(round(contam * len(pool))), len(bad_train))
            pool = np.concatenate([pool, rng.choice(bad_train, n_add, replace=False)])
        sc = Scorers(X, meta, pool, rng, K=K, fields=fields)
        cal_s = {m: [] for m in methods}
        for i in cal:
            for m, (s, _) in sc.run(i, methods=methods).items():
                cal_s[m].append(s)
        thr = {m: np.quantile(v, 1 - TARGET_FPR) for m, v in cal_s.items()}
        for i in test:
            for m, (s, _) in sc.run(i, methods=methods).items():
                recs.append({"protocol": protocol, "seed": seed, "method": m, "i": i, "score": s,
                             "alarm": s > thr[m], "y": meta.y.values[i], "process": meta.process.values[i]})
    return pd.DataFrame(recs)


def summarize(df, min_healthy=10):
    out = []
    for (proto, seed, m), g in df.groupby(["protocol", "seed", "method"]):
        d = detection_metrics(g.score, g.y, np.inf)
        d["FPR"] = g.alarm[g.y == 0].mean()
        d["Recall"] = g.alarm[g.y == 1].mean()
        per = g[g.y == 0].groupby("process").alarm.agg(["mean", "size"])
        d["WorstProcFPR"] = per[per["size"] >= min_healthy]["mean"].max()
        out.append({"protocol": proto, "seed": seed, "method": m, **d})
    s = pd.DataFrame(out)
    agg = s.groupby(["protocol", "method"]).agg(["mean", "std"]).drop(columns="seed")
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


# ----------------------------------------------------------------------------- synthetic onset
def inject(x, rng, severity):
    """Growing narrow-band tone on one axis from a random onset; returns signal and onset bin."""
    n = len(x)
    t0 = rng.uniform(0.3, 0.7)
    s0 = int(t0 * n)
    ramp = np.clip((np.arange(n) - s0) / (0.1 * n), 0, 1)
    ax = rng.integers(0, x.shape[1])
    f = rng.uniform(100, 900)
    y = x.copy()
    y[:, ax] += severity * x[:, ax].std() * ramp * np.sin(2 * np.pi * f * np.arange(n) / FS)
    return y, t0 * N_BINS


def evaluate_past_only(X, meta, seed, methods, K=K_DEF):
    """Stratified 5-fold CV in which every test execution may only use healthy references and
    calibration executions from the same or earlier production periods (never later ones).
    Example numbers in the file names are per-label counters, so order within a period is unknown."""
    recs = []
    rng = np.random.default_rng(2000 + seed)
    tf = meta.tf.map(TF_ORDER.index).values
    for pool, cal, test in splits(meta, "cv5", seed):
        for k in np.unique(tf[test]):
            p_k, c_k, t_k = pool[tf[pool] <= k], cal[tf[cal] <= k], test[tf[test] == k]
            sc = Scorers(X, meta, p_k, rng, K=min(K, len(p_k)))
            cal_s = {m: [] for m in methods}
            for i in c_k:
                for m, (s, _) in sc.run(i, methods=methods).items():
                    cal_s[m].append(s)
            thr = {m: np.quantile(v, 1 - TARGET_FPR) for m, v in cal_s.items()}
            for i in t_k:
                for m, (s, _) in sc.run(i, methods=methods).items():
                    recs.append({"protocol": "past_only", "seed": seed, "method": m, "i": i, "score": s,
                                 "alarm": s > thr[m], "y": meta.y.values[i], "process": meta.process.values[i]})
    return pd.DataFrame(recs)


def run_past_only(X, meta):
    methods = sorted(set(RQ1_METHODS + RQ2_METHODS + ABL_METHODS))
    pred = pd.concat([evaluate_past_only(X, meta, s, methods) for s in SEEDS])
    pred.to_csv(RES / "bosch_predictions_past_only.csv.gz", index=False)
    summarize(pred).to_csv(RES / "bosch_summary_past_only.csv", index=False)
    return pred


def onset_experiment(X, meta, seed=0, per_fold=60, severities=(0.3, 1.0, 3.0, 5.0)):
    rng = np.random.default_rng(seed)
    recs = []
    for pool, cal, test in splits(meta, "cv5", seed):
        sc = Scorers(X, meta, pool, rng)
        cal_s = {m: [] for m in RQ2_METHODS}
        for i in cal:
            for m, (s, _) in sc.run(i, methods=RQ2_METHODS).items():
                cal_s[m].append(s)
        eta = {m: np.quantile(v, 1 - TARGET_FPR) for m, v in cal_s.items()}
        healthy = rng.permutation(test[meta.y.values[test] == 0])[:per_fold]
        for i in healthy:
            with h5py.File(DATA / meta.path.values[i]) as h:
                raw = h["vibration_data"][()].astype(np.float64)
            for sev in severities:
                xi, t0 = inject(raw, rng, sev)
                feats = band_log_energy(xi, FS, BANDS, N_BINS)
                for m, (s, A) in sc.run(i, x=feats, methods=RQ2_METHODS).items():
                    t_hat = onset_from_energy(A, eta[m], L_WIN)
                    recs.append({"method": m, "severity": sev, "t0": t0, "t_hat": t_hat,
                                 "detected": t_hat is not None})
    df = pd.DataFrame(recs)
    rows = []
    for (m, sev), g in df.groupby(["method", "severity"]):
        d = g[g.detected]
        err = (d.t_hat - d.t0)
        rows.append({"method": m, "severity": sev, "n": len(g),
                     "DetectionRate": g.detected.mean(),
                     "OnsetMAE_pct": float((err.abs() / N_BINS * 100).mean()) if len(d) else np.nan,
                     "MedianDelay_pct": float((err / N_BINS * 100).median()) if len(d) else np.nan,
                     "FalseOnsetRate": float((err < -L_WIN).sum() / len(g))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main():
    t = time.time()
    RES.mkdir(exist_ok=True)
    X, meta = load_dataset()
    print(f"loaded {X.shape} in {time.time()-t:.0f}s; bad={meta.y.sum()}")

    main_methods = sorted(set(RQ1_METHODS + RQ2_METHODS + ABL_METHODS))
    dfs = [evaluate(X, meta, p, s, main_methods) for p in ("cv5", "lomo", "chrono") for s in SEEDS]
    pred = pd.concat(dfs)
    pred.to_csv(RES / "bosch_predictions.csv.gz", index=False)
    summ = summarize(pred)
    summ.to_csv(RES / "bosch_summary.csv", index=False)
    print(f"main done {time.time()-t:.0f}s")

    # per-process healthy FPR (cv5, all seeds) for the regime analysis
    pp = (pred[(pred.protocol == "cv5") & (pred.y == 0)]
          .groupby(["method", "process"]).alarm.mean().unstack(0))
    pp.to_csv(RES / "bosch_per_process_fpr.csv")

    # paired bootstrap: ChronosRef vs. each baseline, AUPRC difference (cv5, seed 0)
    g = pred[(pred.protocol == "cv5") & (pred.seed == 0)]
    piv = g.pivot_table(index="i", columns="method", values="score")
    yv = g.drop_duplicates("i").set_index("i").y.loc[piv.index].values
    boot = []
    for m in RQ1_METHODS + RQ2_METHODS:
        if m == "chronosrag":
            continue
        lo, hi = bootstrap_ci(lambda a, b, yy: average_precision_score(yy, a) - average_precision_score(yy, b),
                              piv["chronosrag"].values, piv[m].values, yv, n=1000)
        boot.append({"baseline": m, "dAUPRC_lo": lo, "dAUPRC_hi": hi})
    pd.DataFrame(boot).drop_duplicates("baseline").to_csv(RES / "bosch_paired_bootstrap.csv", index=False)

    # sensitivity: K, missing context fields, contamination (cv5, 3 seeds)
    sens = []
    for K in (1, 3, 5, 10, 20, 40):
        for s in SEEDS[:3]:
            d = evaluate(X, meta, "cv5", s, ["chronosrag"], K=K); d["K"] = K; sens.append(d)
    sk = pd.concat(sens)
    sk_sum = sk.groupby(["K", "seed"])[["y", "score", "alarm"]].apply(lambda g: pd.Series({
        "AUPRC": average_precision_score(g.y, g.score), "FPR": g.alarm[g.y == 0].mean()})).groupby("K").agg(["mean", "std"])
    sk_sum.columns = [f"{a}_{b}" for a, b in sk_sum.columns]
    sk_sum.to_csv(RES / "bosch_sensitivity_K.csv")

    ctxr = []
    for name, fields in {"all": ("machine", "process", "months"), "no_machine": ("process", "months"),
                         "no_process": ("machine", "months"), "no_time": ("machine", "process"),
                         "time_only": ("months",)}.items():
        for s in SEEDS[:3]:
            d = evaluate(X, meta, "cv5", s, ["chronosrag"], fields=fields)
            ctxr.append({"fields": name, "seed": s, "AUPRC": average_precision_score(d.y, d.score),
                         "FPR": d.alarm[d.y == 0].mean()})
    pd.DataFrame(ctxr).groupby("fields")[["AUPRC", "FPR"]].agg(["mean", "std"]).to_csv(RES / "bosch_context_fields.csv")

    con = []
    for rate in (0.0, 0.01, 0.02, 0.05):
        for s in SEEDS[:3]:
            d = evaluate(X, meta, "cv5", s, ["chronosrag", "global_mean"], contam=rate)
            for m, gg in d.groupby("method"):
                con.append({"rate": rate, "seed": s, "method": m,
                            "AUPRC": average_precision_score(gg.y, gg.score), "FPR": gg.alarm[gg.y == 0].mean()})
    pd.DataFrame(con).groupby(["method", "rate"])[["AUPRC", "FPR"]].agg(["mean", "std"]).to_csv(RES / "bosch_contamination.csv")
    print(f"sensitivity done {time.time()-t:.0f}s")

    onset = onset_experiment(X, meta)
    onset.to_csv(RES / "bosch_onset_synthetic.csv", index=False)
    run_past_only(X, meta)
    print(f"all done {time.time()-t:.0f}s")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["onset"]:
        X_, meta_ = load_dataset()
        onset_experiment(X_, meta_).to_csv(RES / "bosch_onset_synthetic.csv", index=False)
    elif sys.argv[1:] == ["past_only"]:
        run_past_only(*load_dataset())
    else:
        main()
