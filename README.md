# ChronosRef: matched-reference anomaly detection for multi-regime CNC machining

Code to reproduce the experiments of the paper *ChronosRef* (anonymous submission).

ChronosRef is a training-free detector. For each new execution, it retrieves the healthy executions whose
context (machine, process, production period) matches best and aligns them by relative process phase. It
then expresses the deviation in units of their healthy variability, using a shrinkage variance. The score
gives an alarm decision, an onset estimate, and the axis and frequency band that deviate most. No model is
fitted, so new healthy executions take effect as soon as they are added to the reference pool.

> In the code, the method key `chronosrag` refers to ChronosRef.

## Requirements
Python 3.11 and a CPU; no GPU is needed. Install the packages with:
```bash
pip install -r requirements.txt
```

## Data
**No data is included in this repository.** All three datasets are public; download them from their owners
and place them under `data/` as shown below.

| Dataset | Used for | Source | License |
|---|---|---|---|
| Bosch CNC Machining [1] | RQ1, RQ2 (main) | https://github.com/boschresearch/CNC_Machining | CC-BY-4.0 |
| NASA Milling Wear [2] | RQ1, RQ2 (second dataset) | https://data.nasa.gov/dataset/milling-wear | NASA open data |
| CWRU Bearing Data [3] | RQ3/RQ4 pilot | https://engineering.case.edu/bearingdatacenter | Public |

```bash
# 1. Bosch CNC (~950 MB)
git clone --depth 1 https://github.com/boschresearch/CNC_Machining.git data/bosch_cnc

# 2. NASA milling: download the "Milling" archive from the NASA page above (also distributed in the
#    NASA Prognostics Data Repository) and save the zip in data/nasa_milling/

# 3. CWRU (~300 MB, downloaded automatically); this also extracts mill.mat from the NASA zip
python download_data.py
```

Expected layout:
```
data/
  bosch_cnc/data/M01..M03/OP00..OP14/{good,bad}/*.h5
  nasa_milling/mill.mat
  cwru/*.mat, manifest.json
```

## Reproduce (about 70 minutes on a laptop CPU in total)
```bash
python run_bosch.py          # Bosch: RQ1 references, RQ2 residuals, ablations, sensitivity (~11 min)
python run_bosch.py onset    # optional: re-run only the synthetic onset experiment
python run_cwru.py           # CWRU: RQ3 retrieval pilot, RQ4 selective diagnosis (~6 min)
python shortcut_check.py     # signal-free and within-context AUROC (needs run_bosch.py output)
python run_detectors.py      # PCA, autoencoder, context-conditioned AE, kNN, isolation forest (~25 min, 12 cores)
python run_nasa.py           # NASA milling, leave-one-case-out (~3 min)
python run_matched_pca.py    # pre-specified condition-matched PCA, see PREREGISTRATION_matched_pca.md (~25 min)
python make_comparison.py    # consolidated table across detectors, datasets, and protocols
python make_report.py        # results/REPORT_TABLES.md and figures
```
All runs use seeds 0-4. Hyperparameters were fixed before evaluation (see [REPORT.md](REPORT.md)).
`run_detectors.py` uses 12 parallel jobs; change `n_jobs` in the file for a different core count.

## Files
| File | Purpose |
|---|---|
| `chronos_core.py` | Method: context similarity, matched reference distribution, residual, onset, dual encoder, metrics |
| `run_bosch.py` | Bosch CNC: protocols, reference baselines, ChronosRef variants, ablations, sensitivity, synthetic onset |
| `run_detectors.py` | Learned normal-only detectors on Bosch under the same splits and calibration |
| `run_matched_pca.py` | Pre-specified condition-matched PCA on Bosch and NASA |
| `run_nasa.py` | NASA milling evaluation (context = material and cutting setting) |
| `run_cwru.py` | CWRU pilot: self-built evidence corpus, retrieval, selective diagnosis |
| `shortcut_check.py` | Checks that results are not explained by context alone |
| `make_comparison.py`, `make_report.py` | Tables and figures from the result CSVs |
| `download_data.py` | Downloads CWRU and extracts the NASA archive |
| `results/` | Reference summary results and figures of the paper (see below) |

## Reference results
`results/` contains the summary CSVs, `REPORT_TABLES.md`, and figures obtained with this code, so you can
compare a reproduction against them. Per-instance predictions and feature caches (`*_predictions*.csv.gz`,
`*_features.npz`) are not included; the scripts regenerate them. Feature caches are rebuilt automatically
if missing. `results/cwru_evidence_corpus.json` is the self-built, templated document corpus of the
CWRU pilot; it is not an audited maintenance corpus.

## License
The code is released under the MIT License (see [LICENSE](LICENSE)). The datasets are **not** covered by
this license; they remain under the terms of their owners. Please cite them if you use them.

## References
[1] M.-A. Tnani, M. Feil, K. Diepold. Smart Data Collection System for Brownfield CNC Milling Machines: A New
Benchmark Dataset for Data-Driven Machine Monitoring. Procedia CIRP 107 (2022) 131-136.
https://doi.org/10.1016/j.procir.2022.04.022

[2] A. Agogino, K. Goebel. Milling Data Set. NASA Prognostics Data Repository, NASA Ames Research Center.

[3] Case Western Reserve University Bearing Data Center. https://engineering.case.edu/bearingdatacenter

## Citation
Citation information will be added after the review process.
