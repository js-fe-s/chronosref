"""Consolidated comparison of all detectors across datasets and protocols (paper Tables I-II).

Inputs: results of run_bosch.py (incl. past_only), run_detectors.py, run_nasa.py, run_matched_pca.py.
Output: results/comparison.csv and printed tables. Alarm precision is computed per seed, then averaged.
"""
import pathlib

import pandas as pd

RES = pathlib.Path(__file__).resolve().parent / "results"
ORDER = ["global_mean", "per_condition_mean", "unweighted_k_mean", "matched_difference", "channel_z", "chronosrag",
         "pca", "ae", "ctx_ae", "knn", "iforest", "matched_pca"]


def precision(pred):
    g = pred.groupby(["protocol", "method", "seed"])
    p = g.apply(lambda d: (d.alarm & (d.y == 1)).sum() / max(d.alarm.sum(), 1), include_groups=False)
    return p.groupby(["protocol", "method"]).mean().rename("Precision_mean").reset_index()


def main():
    bosch_pred = pd.concat([pd.read_csv(RES / f) for f in ["bosch_predictions.csv.gz", "bosch_predictions_past_only.csv.gz",
                                                            "bosch_detectors_predictions.csv.gz", "matched_pca_predictions.csv.gz"]])
    bosch_sum = pd.concat([pd.read_csv(RES / f) for f in ["bosch_summary.csv", "bosch_summary_past_only.csv",
                                                           "bosch_detectors_summary.csv", "matched_pca_summary.csv"]])
    bosch_sum["dataset"] = "bosch"
    nasa_pred = pd.concat([pd.read_csv(RES / f) for f in ["nasa_predictions.csv.gz", "nasa_matched_pca_predictions.csv.gz"]])
    nasa_sum = pd.concat([pd.read_csv(RES / f) for f in ["nasa_summary.csv", "nasa_matched_pca_summary.csv"]])
    nasa_sum["dataset"] = "nasa"
    prec = pd.concat([precision(bosch_pred).assign(dataset="bosch"), precision(nasa_pred).assign(dataset="nasa")])
    allr = pd.concat([bosch_sum, nasa_sum]).merge(prec, on=["dataset", "protocol", "method"], how="left")
    allr = allr[allr.method.isin(ORDER)]
    allr.to_csv(RES / "comparison.csv", index=False)
    pd.set_option("display.width", 250)
    for col in ["AUROC_mean", "AUPRC_mean", "FPR_mean", "Recall_mean", "Precision_mean", "AUROC_std", "AUPRC_std"]:
        t = allr.assign(key=allr.dataset + ":" + allr.protocol).pivot_table(index="method", columns="key", values=col)
        t = t.loc[[m for m in ORDER if m in t.index], ["bosch:cv5", "bosch:past_only", "bosch:chrono", "bosch:lomo", "nasa:loco"]]
        print("==", col); print(t.round(3).to_string())


if __name__ == "__main__":
    main()
