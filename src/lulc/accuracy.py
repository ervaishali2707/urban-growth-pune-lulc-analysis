"""Step 10 - accuracy assessment on spatially independent validation samples."""
from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from .config import CLASS_IDS, CLASS_NAMES, CLASS_SHORT, FEATURE_ORDER, Paths
from .model_utils import load_bundle, predict
from .utils import Grid


def _cm_plot(ax, cm, title, normalise: bool):
    labels = [CLASS_SHORT[c] for c in CLASS_IDS]
    data = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalise else cm
    im = ax.imshow(data, cmap="Blues", vmin=0, vmax=1 if normalise else None)
    ax.set_xticks(range(5), labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(5), labels, fontsize=8)
    ax.set_xlabel("Predicted (map)", fontsize=9)
    ax.set_ylabel("Reference (product consensus)", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    thr = (data.max() / 2.0) if data.max() > 0 else 0.5
    for i in range(5):
        for j in range(5):
            txt = f"{data[i, j] * 100:.1f}%" if normalise else f"{int(cm[i, j]):,}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if data[i, j] > thr else "#222")
    return im


def confusion_figure(cms: dict, path, design_label: str):
    years = list(cms)
    fig, axes = plt.subplots(2, len(years), figsize=(6.2 * len(years), 11.2), constrained_layout=True)
    axes = np.atleast_2d(axes.T).T
    for k, y in enumerate(years):
        _cm_plot(axes[0, k], cms[y], f"{y}: sample counts", False)
        _cm_plot(axes[1, k], cms[y], f"{y}: % of reference class (producer's accuracy on diagonal)", True)
    fig.suptitle(f"Confusion matrices - independent validation blocks ({design_label})", fontsize=13,
                 fontweight="bold")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_accuracy(cfg: dict, paths: Paths, grid: Grid, log, progress_cb=None) -> dict:
    bundle = load_bundle(paths)
    val = pd.read_csv(paths.training / "validation_samples.csv")
    labels = CLASS_IDS
    names = [CLASS_NAMES[c] for c in labels]
    rows, report, cms = [], {}, {}
    for d_i, design in enumerate(["proportional", "balanced"]):
        sub = val[val["design"] == design]
        cms[design] = {}
        for year in cfg["years"] + ["all"]:
            s = sub if year == "all" else sub[sub["year"] == year]
            y_true = s["class_id"].values
            y_pred = predict(bundle, s[FEATURE_ORDER].values)
            cm = confusion_matrix(y_true, y_pred, labels=labels)
            p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
            oa = accuracy_score(y_true, y_pred)
            kappa = cohen_kappa_score(y_true, y_pred, labels=labels)
            mf1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
            wf1 = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
            for k, c in enumerate(labels):
                rows.append({"design": design, "year": year, "scope": "class", "class_id": c,
                             "class_name": CLASS_NAMES[c], "n_reference": int(sup[k]),
                             "precision_users_accuracy": round(float(p[k]), 4),
                             "recall_producers_accuracy": round(float(r[k]), 4), "f1_score": round(float(f[k]), 4)})
            rows.append({"design": design, "year": year, "scope": "overall", "class_id": "", "class_name": "OVERALL",
                         "n_reference": int(len(y_true)), "overall_accuracy": round(float(oa), 4),
                         "kappa": round(float(kappa), 4), "macro_f1": round(float(mf1), 4),
                         "weighted_f1": round(float(wf1), 4)})
            key = f"{design}/{year}"
            report[key] = {
                "n": int(len(y_true)), "overall_accuracy": oa, "kappa": kappa, "macro_f1": mf1, "weighted_f1": wf1,
                "confusion_matrix": cm.tolist(),
                "per_class": {CLASS_NAMES[c]: {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]),
                                               "support": int(sup[k])} for k, c in enumerate(labels)},
            }
            if year != "all":
                cms[design][year] = cm
            txt = classification_report(y_true, y_pred, labels=labels, target_names=names, digits=4, zero_division=0)
            (paths.accuracy / f"classification_report_{design}_{year}.txt").write_text(
                f"Design: {design} | Year: {year} | n = {len(y_true)}\nOverall accuracy = {oa:.4f}  Kappa = {kappa:.4f}\n\n{txt}",
                encoding="utf-8")
            log.info("[%s | %s] n=%d  OA=%.4f  kappa=%.4f  macroF1=%.4f", design, year, len(y_true), oa, kappa, mf1)
        if progress_cb:
            progress_cb((d_i + 1) / 2)

    cols = ["design", "year", "scope", "class_id", "class_name", "n_reference", "precision_users_accuracy",
            "recall_producers_accuracy", "f1_score", "overall_accuracy", "kappa", "macro_f1", "weighted_f1"]
    pd.DataFrame(rows).reindex(columns=cols).to_csv(paths.accuracy / "accuracy_metrics.csv", index=False)
    report["notes"] = {
        "reference": "Pixels where ESA WorldCover 2020 v100, WorldCover 2021 v200, Esri LULC 2017 and Esri LULC 2023 all agree (pure 10 m sub-pixels; see reference stage)",
        "validation": "pixels from spatial blocks never used for training",
        "caveat": "Reference products are dated 2017-2023 and the images are from the configured years; accuracies are "
                  "agreement with a consensus of existing products on stable land (newly changed land is not in the "
                  "reference), not a field-survey accuracy.",
    }
    (paths.accuracy / "accuracy_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    confusion_figure(cms["proportional"], paths.accuracy / "confusion_matrix.png",
                     "proportional random sample")
    confusion_figure(cms["balanced"], paths.accuracy / "confusion_matrix_balanced.png",
                     "class-balanced sample")
    for y in cfg["years"]:       # one clean image per year as well
        fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.6), constrained_layout=True)
        _cm_plot(ax[0], cms["proportional"][y], f"{y}: counts", False)
        _cm_plot(ax[1], cms["proportional"][y], f"{y}: % of reference class", True)
        fig.savefig(paths.accuracy / f"confusion_matrix_{y}.png", dpi=150)
        plt.close(fig)

    prop = report["proportional/all"]
    return {
        "proportional_overall_accuracy": prop["overall_accuracy"], "proportional_kappa": prop["kappa"],
        "proportional_macro_f1": prop["macro_f1"],
        "by_year": {str(y): {"overall_accuracy": report[f"proportional/{y}"]["overall_accuracy"],
                             "kappa": report[f"proportional/{y}"]["kappa"],
                             "macro_f1": report[f"proportional/{y}"]["macro_f1"]} for y in cfg["years"]},
        "balanced_by_year": {str(y): {"overall_accuracy": report[f"balanced/{y}"]["overall_accuracy"],
                                      "macro_f1": report[f"balanced/{y}"]["macro_f1"]} for y in cfg["years"]},
        "n_validation_proportional": prop["n"],
    }
