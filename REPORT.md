# ChronosRef: evaluation notes

This document summarizes the experiments run with this code. Every number comes from the CSV files in
[`results/`](results/) and from [`results/REPORT_TABLES.md`](results/REPORT_TABLES.md), which
`make_report.py` generates. Hyperparameters were fixed before the runs and were **not** tuned on test data
(see "Configuration" below).

## 1. Setup

| | Bosch CNC (RQ1, RQ2, ablations) | NASA milling (RQ1, RQ2) | CWRU bearings (RQ3 pilot, RQ4) |
|---|---|---|---|
| Data | 1,702 real executions; 3 machines × 15 processes × 6 periods (2018–2021); 70 anomalous | 16 cases (8 settings × 2 inserts); 145 runs with a wear measurement; 69 worn (VB > 0.3 mm) | 18 fault types (DE/FE × IR/Ball/OR × 0.007/0.014/0.021 in) × 4 loads + normal; 2,190 windows of 4,096 samples |
| Context *c* | machine, process, period | material, cutting setting | motor load (0–3 hp) |
| Telemetry features | 64 phase bins × (3 axes × 5 log band energies) | 16 bins × (mean, log std of 6 channels) | 88 log spectral + envelope-spectrum band energies (DE and FE) |
| Protocols | random 5-fold CV; past-only; new period (chronological); new machine (leave-one-machine-out) | leave-one-case-out (unseen tool) | leave-one-load-out |
| Calibration | 20% of healthy training executions; threshold for a 5% target FPR | same | inner leave-one-load-out (isotonic calibration; 5% target risk) |
| Repetitions | 5 seeds | 5 seeds | 5 seeds |

The CWRU **evidence corpus is self-built**: 18 templated fault descriptions for the test rig plus 6
look-alike documents for other assets (pump, gearbox). It is a pilot, not an audited maintenance corpus.

## 2. Comparison with learned detectors (`make_comparison.py` → `results/comparison.csv`)
- **Past-only protocol** (no references or calibration data from later periods): ChronosRef AUROC 0.961 → 0.944,
  AUPRC 0.568 → 0.415.
- **Learned normal-only detectors** (`run_detectors.py`): global PCA reconstruction is stronger than ChronosRef
  on Bosch in the random (AUROC 0.980 / AUPRC 0.712), past-only (0.972 / 0.663), and new-machine
  (0.872 / 0.269) protocols. Condition-matched detectors lead under period shift.
- **NASA milling** (`run_nasa.py`): the plain matched difference is best (0.816 / 0.809); ChronosRef
  reaches 0.746 / 0.715; learned detectors are close to the global baseline (about 0.71).
- **Condition-matched PCA** (pre-specified in `PREREGISTRATION_matched_pca.md`, run once): best under period
  shift (0.840 / 0.181), close to global PCA elsewhere on Bosch, weak on NASA (0.700 / 0.687).

## 3. Observations on Bosch (RQ1, RQ2)

### RQ1: condition matching reduces regime-induced false alarms
- **Random 5-fold CV:** ChronosRef reaches **AUROC 0.961 ± 0.002 / AUPRC 0.568 ± 0.018**. The global healthy
  mean gets 0.613 / 0.051, the per-condition mean 0.871 / 0.315, the signal nearest neighbor 0.914 / 0.257,
  and the unweighted K-mean 0.902 / 0.411. The paired bootstrap 95% CI of the AUPRC gain is above zero against
  every RQ1 baseline; the closest is the unweighted K-mean, with CI [0.077, 0.246].
- **False alarms come from regimes.** With a global baseline, 56.7% of healthy **OP05** executions raise an
  alarm, against a 5% target. ChronosRef lowers this to 12.8% and lowers the worst-process FPR from 0.567 to
  0.137. At about the same overall FPR, recall rises from 0.034 to 0.749 (`fig_per_process_fpr.png`).
- **False alarms are redistributed, not removed.** ChronosRef adds small false-alarm rates on processes where
  the global baseline had none (OP03, OP06, OP11, and OP13 at 0.12).
- **New machines and periods are harder.** On unseen machines, ChronosRef's AUROC drops to 0.780, and the
  per-condition mean (0.802) and unweighted K-mean (0.787) do as well or better. Calibrated thresholds do not
  transfer fully: test FPR is 0.24 against a 5% target. In the chronological protocol, ChronosRef has the best
  AUROC among the reference baselines (0.820), but the per-condition mean has higher AUPRC (0.165 vs. 0.112).
- **Process is the context field that matters most.** Without the process field, AUPRC falls to 0.072, close
  to the time-only result (0.062). Machine adds about 0.10 and period about 0.09.
- **Not a context shortcut** (`shortcut_check.py`). Anomalies cluster by period (39 of 124 Feb 2019 runs are
  anomalous). A signal-free predictor using the training anomaly rate of each machine and period reaches
  AUROC 0.827. ChronosRef still reaches AUROC 0.947 within each period and 0.958 within each machine, against
  0.910 / 0.900 for the per-condition mean.
- **Multiple references help.** AUPRC rises with K: 0.175 (K=1), 0.409 (K=5), 0.564 (K=10), 0.618 (K=20),
  then levels off. The pre-specified K=10 is below the plateau.
- **Healthy-pool contamination hurts.** AUPRC falls from 0.564 to 0.499 at 1%, 0.447 at 2%, and 0.280 at 5%
  contamination, though it stays far above the global baseline (about 0.05).

### RQ2: normalization helps once references are matched
- Normalization without matching does not help: the global residual scores AUPRC 0.059.
- With matching, normalizing beats the unnormalized matched difference (0.568 vs. 0.453; CI of the gain
  [0.013, 0.189]).
- A channel-level z-score, which pools the variance over time, performs as well as ChronosRef's per-bin
  shrinkage variance for detection: AUPRC 0.619 vs. 0.568 (CI of the difference [−0.112, 0.001]).
- **Synthetic onset** (a growing narrow-band tone injected into healthy Bosch executions):
  - Weak injections (0.3σ and 1σ) are not detectable by any method: detection is about 5%, the FPR level.
  - At 5σ, ChronosRef localizes onset best, with **MAE 18.0%** of execution length and a median delay of
    10.1%. The channel z-score has an MAE of 29.2%, and the raw/global baselines detect at most 8% of cases.
  - Detection rates stay modest for every method (at most 37%) because the threshold is set conservatively
    on execution-level maxima.

### Ablations (Bosch, random 5-fold CV)
- **Necessary:** context matching (AUPRC 0.055 without it), multiple references (0.176 with K=1), and
  variance normalization (0.439 without it).
- **Not needed in this configuration:** removing diversity weighting (0.595) or replacing the windowed
  maximum with the execution mean (0.626) slightly *improves* AUPRC. Bosch anomalies tend to span the whole
  execution.

## 4. CWRU pilot (RQ3, RQ4)

### RQ3: residual-based evidence retrieval
- **Raw telemetry queries rank the correct document first more often.** R@1 is **0.914 ± 0.007** for raw
  telemetry, **0.828 ± 0.007** for the residual, and **0.812 ± 0.034** for full ChronosRef.
- **Residual queries return far fewer inapplicable documents.** Unfiltered raw queries put 14.4% inapplicable
  (pump/gearbox) documents in the top 5, against 0.2% for residual queries.
- Likely reasons for the lower R@1: CWRU load changes are mild (1,730–1,797 rpm); the healthy history is
  small (7–14 windows per load); and the normal baseline was recorded at 48 kHz and downsampled, while the
  fault files were recorded at 12 kHz.
- Text/alarm queries reach R@1 of only 0.084. Semantic hard negatives give no gain.

### RQ4: selective diagnosis
- Calibrated retrieval confidence lowers risk: the retrieval-only policy reaches AURC **0.115**, versus 0.172
  for always answering. The raw top-1 similarity is not a useful confidence (0.191).
- The joint policy has the lowest risk below about 45% coverage (`fig_risk_coverage.png`).
- Out-of-reference detection is trivial here (AUROC 1.0) because the context is a single load variable.
- Aiming for 5% calibration risk gives 22.5% coverage at 8.1% test risk (ECE 0.15).

## 5. Implementation notes and limitations
- Linear encoders are used for the CWRU retrieval pilot; no neural telemetry encoder.
- Alignment is linear time normalization into phase bins.
- Bosch has no transition timestamps, so false alarms are reported as **worst-process FPR**.
- Bosch has no onset labels, so onset results are **synthetic**.
- The CWRU evidence corpus is self-built and templated, with ground truth from the CWRU file labels.
- In CWRU, the normal and fault files differ in sampling rate (48 kHz downsampled vs. 12 kHz).

## 6. Configuration (fixed a priori)
K=10, τ_w=0.1, shrinkage n₀=2, ε=1e-3, window L=8 bins, S = 0.2·S_cont + 0.8·S_cat (h = 6 months),
target FPR 5%. Dual encoder (CWRU): d=32, τ=0.1, Adam lr 1e-2, 300 epochs, weight decay 1e-4, margin 0.2,
λ_s=1. δ_ref=0.5. Condition-matched PCA: K=20, 95% explained variance.
