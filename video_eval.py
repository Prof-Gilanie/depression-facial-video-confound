"""Evaluation of the video-model runs exactly as fixed in DESIGN_video_study.md.

    python video_eval.py

Pools the out-of-fold test predictions (each participant is tested once), then reports the
headline metrics with bootstrap 95% CIs and label-permutation p-values.
Output: work/runs/video_results.json and a printed summary.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score

import config as C

RNG = np.random.default_rng(20261207)
N_BOOT, N_PERM = 2000, 10000


def pooled(tag):
    parts = [pd.read_csv(p) for f in range(C.N_FOLDS)
             if (p := C.RUNS_DIR / tag / f"fold{f}" / "test_subjects.csv").exists()]
    return (pd.concat(parts, ignore_index=True), len(parts)) if parts else (None, 0)


def with_ci(stat, *arrays, greater=True):
    """Point estimate, bootstrap CI over participants, permutation p (labels = first array)."""
    y = arrays[0]
    obs = stat(*arrays)
    boots = []
    while len(boots) < N_BOOT:
        i = RNG.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < len(np.unique(y)):
            continue
        boots.append(stat(*[a[i] for a in arrays]))
    null = np.array([stat(RNG.permutation(y), *arrays[1:]) for _ in range(N_PERM)])
    p = (1 + (null >= obs).sum()) / (1 + N_PERM)
    return {"value": float(obs), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "perm_p": float(p), "null_mean": float(null.mean())}


def auc(y, s):
    return roc_auc_score(y, s)


def spear(y, s):
    return spearmanr(y, s)[0]


def main():
    man = pd.read_csv(C.DATA_ROOT / "work" / "au_study" / "features.csv")[["subject_id", "info_resolution"]]
    out = {}

    # ---- V1: patients only, 3 classes (0 mild, 1 moderate, 2 severe)
    d, n = pooled("proposed__patients")
    if d is not None:
        y, P = d["label"].to_numpy(), d[["p0", "p1", "p2"]].to_numpy()
        exp, pred = P @ np.arange(3), d["pred"].to_numpy()
        out["V1_proposed_patients"] = {
            "folds": n, "n": len(y),
            "severity_spearman": with_ci(spear, y, exp),
            "balanced_accuracy": with_ci(lambda a, b: balanced_accuracy_score(a, b), y, pred),
            "quadratic_kappa": with_ci(lambda a, b: cohen_kappa_score(a, b, weights="quadratic"), y, pred),
            "auc_mild_vs_modsev": with_ci(auc, (y > 0).astype(int), P[:, 1] + P[:, 2]),
            "confusion_rows_true": pd.crosstab(y, pred).reindex(index=range(3), columns=range(3), fill_value=0).values.tolist()}

    # ---- V2 / V3: four classes
    ref = None  # proposed-model predictions, for McNemar against every other 4-class model
    for name, tag in [("V2_proposed_4class", "proposed"), ("V3_convnext_spatial_4class", "convnext_spatial"),
                      # secondary runs added 8 Dec 2026 (see the amendment in DESIGN_video_study.md)
                      ("A_convnext_td", "convnext_td"), ("A_convnext_td_se", "convnext_td_se"),
                      ("A_convnext_td_se_cbam", "convnext_td_se_cbam"), ("B_resnet18", "resnet18"),
                      ("B_densenet121", "densenet121"), ("B_swin", "swin"), ("B_vit", "vit")]:
        d, n = pooled(tag)
        if d is None or n < C.N_FOLDS:
            continue
        d = d.merge(man, on="subject_id", how="left")
        y, P, pred = d["label"].to_numpy(), d[["p0", "p1", "p2", "p3"]].to_numpy(), d["pred"].to_numpy()
        dep, s_dep = (y > 0).astype(int), 1 - P[:, 0]
        hd = (d["info_resolution"] == "720x1280").to_numpy()
        pt = y > 0
        Pp = P[pt, 1:] / P[pt, 1:].sum(1, keepdims=True)
        out[name] = {
            "folds": n, "n": len(y),
            "balanced_accuracy_4class": with_ci(lambda a, b: balanced_accuracy_score(a, b), y, pred),
            "macro_f1_4class": with_ci(lambda a, b: f1_score(a, b, average="macro"), y, pred),
            "auc_normal_vs_depressed_all": with_ci(auc, dep, s_dep),
            "auc_normal_vs_depressed_720p": with_ci(auc, dep[hd], s_dep[hd]),
            "n_720p": int(hd.sum()),
            "severity_spearman_patients": with_ci(spear, y[pt] - 1, Pp @ np.arange(3)),
            "confusion_rows_true": pd.crosstab(y, pred).reindex(index=range(4), columns=range(4), fill_value=0).values.tolist()}
        out[name]["accuracy_4class_plain"] = float((y == pred).mean())
        out[name]["macro_auc_4class_plain"] = float(roc_auc_score(y, P / P.sum(1, keepdims=True), multi_class="ovr", average="macro"))
        folds = [json.loads((C.RUNS_DIR / tag / f"fold{f}" / "metrics.json").read_text()) for f in range(C.N_FOLDS)]
        acc = [m["test"]["accuracy"] for m in folds]
        out[name]["fold_accuracy_mean_sd"] = [float(np.mean(acc)), float(np.std(acc, ddof=1))]
        ok = pd.Series((y == pred), index=d["subject_id"])
        if tag == "proposed":
            ref = ok
        elif ref is not None:
            a = ok.reindex(ref.index)
            b01, b10 = int((ref & ~a).sum()), int((~ref & a).sum())
            out[name]["mcnemar_vs_proposed"] = {"proposed_only_correct": b01, "this_only_correct": b10,
                                                "p_exact": float(binomtest(b01, b01 + b10, 0.5).pvalue) if b01 + b10 else 1.0}

    (C.RUNS_DIR / "video_results.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"\n{k}  (folds {v['folds']}, n {v['n']})")
        for m, r in v.items():
            if isinstance(r, dict) and "ci95" in r:
                print(f"  {m:32s} {r['value']:.3f}  CI [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]  perm p {r['perm_p']:.4f}")
        print("  confusion (rows = true):", v["confusion_rows_true"])


if __name__ == "__main__":
    main()
