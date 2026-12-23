"""RQ3 (residual-to-evidence retrieval, PILOT) and RQ4 (selective diagnosis) on CWRU.

Data: Case Western Reserve University Bearing Data Center (12k drive-end, 12k fan-end, normal
baseline). Context c = motor load (0-3 hp). The evidence corpus is SELF-CONSTRUCTED for this
pilot (templated fault descriptions written for this study, not an audited maintenance corpus);
results must be reported as preliminary.

Protocol: leave-one-load-out. Fault files at the held-out load are never used for training or
calibration. Healthy history = first half of each normal-baseline file; references for a test
window come from this history (in-reference) or from history with the test load removed
(out-of-reference, RQ4).

Usage:  python run_cwru.py
"""
from __future__ import annotations

import json
import pathlib
import time

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, decimate, hilbert, sosfiltfilt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

from chronos_core import (DualEncoder, ReferenceModel, aurc, ece, fit_calibrator, rank_metrics,
                          risk_at_coverage, risk_coverage)

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data" / "cwru"
RES = ROOT / "results"
FS, WIN = 12000, 4096
SEEDS = [0, 1, 2, 3, 4]
LOADS = [0, 1, 2, 3]
DELTA_REF = 0.5
K_REF = 10


# ----------------------------------------------------------------------------- evidence corpus
LOC_TXT = {"DE": "drive-end bearing (SKF 6205-2RS JEM deep-groove ball bearing)",
           "FE": "fan-end bearing (SKF 6203-2RS JEM deep-groove ball bearing)"}
FAULT_TXT = {
    "IR": "inner-race spall. Impacts repeat at the inner-race ball-pass frequency and are "
          "amplitude-modulated at shaft speed because the defect rotates through the load zone; "
          "the envelope spectrum shows inner-race ball-pass harmonics with shaft-speed sidebands.",
    "OR": "outer-race spall. Impacts repeat at the outer-race ball-pass frequency with little "
          "modulation because the defect is stationary in the load zone; the envelope spectrum shows "
          "outer-race ball-pass harmonics.",
    "B": "rolling-element (ball) defect. Impacts occur at twice the ball-spin frequency and are "
         "modulated at cage frequency; the signature is usually weaker and less periodic than race faults.",
}
SIZE_TXT = {7: ("0.007 inch", "small", "Increase monitoring frequency and verify lubrication."),
            14: ("0.014 inch", "moderate", "Plan bearing replacement at the next scheduled stop."),
            21: ("0.021 inch", "severe", "Replace the bearing promptly and inspect shaft and housing fits.")}
DISTRACTOR_ASSETS = {"pump": "centrifugal pump P-101 drive-end bearing",
                     "gearbox": "gearbox GB-2 input-shaft drive-end bearing"}


def build_corpus():
    docs = []
    for loc in ("DE", "FE"):
        for fault in ("IR", "B", "OR"):
            for size in (7, 14, 21):
                d, sev, act = SIZE_TXT[size]
                docs.append({"id": f"rig-{loc}-{fault}-{size}", "asset": "motor_rig", "loc": loc, "fault": fault,
                             "size": size,
                             "text": f"Induction motor test rig, {LOC_TXT[loc]}: {FAULT_TXT[fault]} "
                                     f"Defect diameter {d} ({sev} damage). Action: {act}"})
    for asset, name in DISTRACTOR_ASSETS.items():
        for fault in ("IR", "B", "OR"):
            docs.append({"id": f"{asset}-{fault}", "asset": asset, "loc": "DE", "fault": fault, "size": 0,
                         "text": f"{name.capitalize()}: {FAULT_TXT[fault]} Action: follow the "
                                 f"{asset} maintenance procedure and check alignment."})
    return docs


# ----------------------------------------------------------------------------- features
BANDS = np.geomspace(20, 6000, 25)
ENV_EDGES = np.linspace(0, 500, 21)
SOS = butter(4, [1000, 5000], btype="band", fs=FS, output="sos")


def window_features(w):
    """w: (WIN, 2) DE/FE window -> (88,) log spectral + envelope-spectrum band energies."""
    f = np.fft.rfftfreq(WIN, 1 / FS)
    out = []
    for ch in range(2):
        x = w[:, ch] - w[:, ch].mean()
        p = np.abs(np.fft.rfft(x * np.hanning(WIN))) ** 2 / WIN
        out += [np.log(p[(f >= lo) & (f < hi)].sum() + 1e-12) for lo, hi in zip(BANDS[:-1], BANDS[1:])]
        env = np.abs(hilbert(sosfiltfilt(SOS, x)))
        pe = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(WIN))) ** 2 / WIN
        out += [np.log(pe[(f >= lo) & (f < hi)].sum() + 1e-12) for lo, hi in zip(ENV_EDGES[:-1], ENV_EDGES[1:])]
    return np.array(out, dtype=np.float32)


def load_windows():
    cache = RES / "cwru_features.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["X"], pd.DataFrame(json.loads(str(z["meta"])))
    man = json.loads((DATA / "manifest.json").read_text())
    feats, rows = [], []
    for r in man:
        d = loadmat(DATA / f"{r['file']}.mat")
        de = [k for k in d if k.endswith("_DE_time")][0]
        fe = [k for k in d if k.endswith("_FE_time")][0]
        sig = np.hstack([d[de], d[fe]]).astype(np.float64)
        if r["fs"] != FS:  # normal baseline is recorded at 48 kHz
            sig = np.stack([decimate(sig[:, c], r["fs"] // FS, ftype="fir", zero_phase=True) for c in range(2)], 1)
        n_win = len(sig) // WIN
        for k in range(n_win):
            feats.append(window_features(sig[k * WIN:(k + 1) * WIN]))
            rows.append({**{kk: r[kk] for kk in ("file", "location", "fault", "size", "load")},
                         "win": k, "n_win": n_win,
                         "rms_DE": float(sig[k * WIN:(k + 1) * WIN, 0].std()),
                         "rms_FE": float(sig[k * WIN:(k + 1) * WIN, 1].std())})
    X = np.stack(feats)
    meta = pd.DataFrame(rows)
    RES.mkdir(exist_ok=True)
    np.savez_compressed(cache, X=X, meta=json.dumps(rows))
    return X, meta


# ----------------------------------------------------------------------------- residuals
def residuals(X, meta, idx, hist_mask, rng):
    """Condition-normalized residual for windows idx using healthy history hist_mask."""
    H = X[hist_mask][:, None, :]
    loads = meta.load.values[hist_mask]

    def sim(ctx):
        return np.exp(-((loads - ctx["load"]) ** 2) / (2 * 0.5 ** 2))

    ref = ReferenceModel(H, sim, K=K_REF, rng=rng)
    R, cref = np.empty((len(idx), X.shape[1])), np.empty(len(idx))
    cache = {}
    for n, i in enumerate(idx):
        ld = meta.load.values[i]
        if ld not in cache:
            mu, var, c, _ = ref.distribution({"load": ld})
            cache[ld] = (mu[0], var[0], c)
        mu, var, c = cache[ld]
        R[n] = (X[i] - mu) / np.sqrt(var)
        cref[n] = c
    return R, cref


def doc_index(meta_rows, docs):
    key = {(d["loc"], d["fault"], d["size"]): j for j, d in enumerate(docs) if d["asset"] == "motor_rig"}
    return np.array([key[(r.location, r.fault, r.size)] for r in meta_rows.itertuples()])


def hard_negative_mask(pos, docs):
    M = np.zeros((len(pos), len(docs)), bool)
    for n, p in enumerate(pos):
        dp = docs[p]
        for j, d in enumerate(docs):
            if j == p:
                continue
            wrong_component = d["asset"] == "motor_rig" and d["fault"] == dp["fault"] and d["size"] == dp["size"]
            wrong_mode = d["asset"] == "motor_rig" and d["loc"] == dp["loc"] and d["size"] == dp["size"]
            wrong_asset = d["asset"] != "motor_rig" and d["fault"] == dp["fault"]
            M[n, j] = wrong_component or wrong_mode or wrong_asset
    return M


# ----------------------------------------------------------------------------- experiment
def run():
    t0 = time.time()
    X, meta = load_windows()
    docs = build_corpus()
    (RES / "cwru_evidence_corpus.json").write_text(json.dumps(docs, indent=1))
    tfidf = TfidfVectorizer(token_pattern=r"[A-Za-z0-9\.\-]+", sublinear_tf=True)
    T = tfidf.fit_transform([d["text"] for d in docs]).toarray()
    inapplicable = np.array([d["asset"] != "motor_rig" for d in docs])
    J = len(docs)
    print(f"windows {X.shape}, docs {J}, features {time.time()-t0:.0f}s")

    normal = meta.fault.values == "N"
    hist = normal & (meta.win.values < meta.n_win.values // 2)
    faulty = ~normal

    def train_model(Q, pos, hard, seed):
        return DualEncoder(seed=seed).fit(Q, T, pos, hard)

    rq3, rq4, curves = [], [], {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for L in LOADS:
            tr_loads = [l for l in LOADS if l != L]
            tr = np.flatnonzero(faulty & np.isin(meta.load.values, tr_loads))
            te = np.flatnonzero(faulty & (meta.load.values == L))
            pos_tr, pos_te = doc_index(meta.iloc[tr], docs), doc_index(meta.iloc[te], docs)
            hard_tr = hard_negative_mask(pos_tr, docs)

            R_tr, _ = residuals(X, meta, tr, hist, rng)
            R_te, cref_in = residuals(X, meta, te, hist, rng)
            R_te_oor, cref_oor = residuals(X, meta, te, hist & (meta.load.values != L), rng)
            mu_raw, sd_raw = X[tr].mean(0), X[tr].std(0) + 1e-6
            Q_tr_raw, Q_te_raw = (X[tr] - mu_raw) / sd_raw, (X[te] - mu_raw) / sd_raw
            allow = np.broadcast_to(~inapplicable, (len(te), J))

            # text / alarm-query baseline: sensor with the larger RMS ratio to healthy history
            h_rms = meta[hist][["rms_DE", "rms_FE"]].mean()
            loc_word = np.where(meta.rms_DE.values[te] / h_rms.rms_DE >= meta.rms_FE.values[te] / h_rms.rms_FE,
                                "drive-end", "fan-end")
            alarm = tfidf.transform([f"High vibration alarm on {w} bearing accelerometer of induction motor"
                                     for w in loc_word]).toarray()
            variants = {"text_alarm": (None, alarm @ T.T, False)}
            m_raw = train_model(Q_tr_raw, pos_tr, None, seed)
            m_res = train_model(R_tr, pos_tr, None, seed)
            m_full = train_model(R_tr, pos_tr, hard_tr, seed)
            m_raw_full = train_model(Q_tr_raw, pos_tr, hard_tr, seed)
            variants.update({
                "raw_telemetry": (m_raw, m_raw.scores(Q_te_raw, T), False),
                "residual": (m_res, m_res.scores(R_te, T), False),
                "residual_filter": (m_res, m_res.scores(R_te, T), True),
                "chronosrag": (m_full, m_full.scores(R_te, T), True),
                "abl_raw_query_full": (m_raw_full, m_raw_full.scores(Q_te_raw, T), True),
                "abl_no_hard_negatives": (m_res, m_res.scores(R_te, T), True),
                "abl_no_filter": (m_full, m_full.scores(R_te, T), False),
            })
            for name, (_, S, filt) in variants.items():
                rm = rank_metrics(S, pos_te, allow if filt else None, inapplicable)
                top = np.array([docs[j] for j in rm["top1"]])
                diag = np.array([d["loc"] == r.location and d["fault"] == r.fault and d["asset"] == "motor_rig"
                                 for d, r in zip(top, meta.iloc[te].itertuples())])
                rq3.append({"seed": seed, "load": L, "method": name, "n": len(te),
                            **{k: float(np.mean(rm[k])) for k in ("R@1", "R@5", "MRR", "nDCG@5", "SV")},
                            "DiagAcc": float(diag.mean())})

            # ---------------- RQ4: inner leave-one-load-out calibration for C_ret
            cal_m, cal_c = [], []
            for Lc in tr_loads:
                inner = [l for l in tr_loads if l != Lc]
                itr = np.flatnonzero(faulty & np.isin(meta.load.values, inner))
                ica = np.flatnonzero(faulty & (meta.load.values == Lc))
                pi_tr, pi_ca = doc_index(meta.iloc[itr], docs), doc_index(meta.iloc[ica], docs)
                Ri_tr, _ = residuals(X, meta, itr, hist, rng)
                Ri_ca, _ = residuals(X, meta, ica, hist, rng)
                mi = train_model(Ri_tr, pi_tr, hard_negative_mask(pi_tr, docs), seed)
                rmi = rank_metrics(mi.scores(Ri_ca, T), pi_ca, np.broadcast_to(~inapplicable, (len(ica), J)))
                cal_m.append(rmi["margin"]); cal_c.append(rmi["R@1"])
            iso = fit_calibrator(np.concatenate(cal_m), np.concatenate(cal_c))
            cal_conf = iso.predict(np.concatenate(cal_m)); cal_corr = np.concatenate(cal_c)
            # operating point: smallest delta_ret whose calibration risk <= 5%
            order = np.argsort(-cal_conf); cr = np.cumsum(1 - cal_corr[order]) / np.arange(1, len(order) + 1)
            ok = np.flatnonzero(cr <= 0.05)
            delta_ret = float(cal_conf[order][ok[-1]]) if len(ok) else 1.01

            rm_in = rank_metrics(m_full.scores(R_te, T), pos_te, allow)
            rm_oor = rank_metrics(m_full.scores(R_te_oor, T), pos_te, allow)
            margin = np.concatenate([rm_in["margin"], rm_oor["margin"]])
            top_s = np.concatenate([rm_in["top_score"], rm_oor["top_score"]])
            correct = np.concatenate([rm_in["R@1"], rm_oor["R@1"]])
            cref = np.concatenate([cref_in, cref_oor])
            is_oor = np.r_[np.zeros(len(te)), np.ones(len(te))]
            cret = iso.predict(margin)
            policies = {"always_answer": np.zeros_like(cret), "similarity_threshold": top_s,
                        "retrieval_only": cret, "joint": np.where(cref >= DELTA_REF, cret, cret - 2.0)}
            for name, conf in policies.items():
                rec = {"seed": seed, "load": L, "policy": name, "AURC": aurc(conf, correct),
                       "Risk@80": risk_at_coverage(conf, correct, 0.8),
                       "ECE": ece(cret, correct) if name in ("retrieval_only", "joint") else np.nan,
                       "OOD_AUROC": roc_auc_score(is_oor, -conf) if name != "always_answer" else 0.5}
                rq4.append(rec)
                curves.setdefault(name, []).append((conf, correct))
            accept_ref = cref >= DELTA_REF
            accept = accept_ref & (cret >= delta_ret)
            rq4.append({"seed": seed, "load": L, "policy": "joint@operating_point",
                        "coverage": accept.mean(), "risk_accepted": 1 - correct[accept].mean() if accept.any() else np.nan,
                        "out_of_reference": (~accept_ref).mean(),
                        "evidence_insufficient": (accept_ref & (cret < delta_ret)).mean(),
                        "risk_always": 1 - correct.mean(), "acc_in_ref": correct[is_oor == 0].mean(),
                        "acc_out_of_ref": correct[is_oor == 1].mean(), "delta_ret": delta_ret})
        print(f"seed {seed} done {time.time()-t0:.0f}s")

    rq3 = pd.DataFrame(rq3); rq4 = pd.DataFrame(rq4)
    rq3.to_csv(RES / "cwru_rq3_raw.csv", index=False); rq4.to_csv(RES / "cwru_rq4_raw.csv", index=False)
    # per-seed pooled (weighted by n over loads), then mean/std over seeds
    num = ["R@1", "R@5", "MRR", "nDCG@5", "SV", "DiagAcc"]
    per_seed = rq3.groupby(["method", "seed"])[num + ["n"]].apply(
        lambda g: pd.Series(np.average(g[num], weights=g.n, axis=0), num))
    s3 = per_seed.groupby("method").agg(["mean", "std"]); s3.columns = [f"{a}_{b}" for a, b in s3.columns]
    s3.to_csv(RES / "cwru_rq3_summary.csv")
    per_load = rq3[rq3.method.isin(["raw_telemetry", "residual", "chronosrag"])].groupby(["method", "load"])["R@1"].mean().unstack()
    per_load.to_csv(RES / "cwru_rq3_per_load.csv")
    pol = rq4[rq4.policy != "joint@operating_point"].groupby("policy")[["AURC", "Risk@80", "ECE", "OOD_AUROC"]].agg(["mean", "std"])
    pol.columns = [f"{a}_{b}" for a, b in pol.columns]; pol.to_csv(RES / "cwru_rq4_summary.csv")
    op = rq4[rq4.policy == "joint@operating_point"].drop(columns=["policy", "AURC", "Risk@80", "ECE", "OOD_AUROC"]).mean(numeric_only=True)
    op.to_csv(RES / "cwru_rq4_operating_point.csv")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for name, lab in [("always_answer", "Always answer"), ("similarity_threshold", "Similarity threshold"),
                      ("retrieval_only", "Retrieval-only"), ("joint", "ChronosRef (joint)")]:
        conf = np.concatenate([c for c, _ in curves[name]]); corr = np.concatenate([k for _, k in curves[name]])
        cov, risk = risk_coverage(conf + 1e-9 * np.random.default_rng(0).random(len(conf)), corr)
        ax.plot(cov, risk, label=lab)
    ax.set_xlabel("Coverage"); ax.set_ylabel("Risk (top-1 error)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(RES / "fig_risk_coverage.pdf"); fig.savefig(RES / "fig_risk_coverage.png", dpi=150)
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    run()
