"""Robustness study R3 and R4 (DESIGN_robustness_study.md): evaluation of the extra video runs.

    python robust_eval.py      -> work/robust/video_robust.json

R3: two-class models trained and tested inside the 720 x 1280 subset (AUC).
R4: the patients-only severity model on two further five-fold partitions (Spearman).
Same bootstrap and permutation code as video_eval.py.
"""
import json

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

import config as C
from video_eval import auc, pooled, spear, with_ci

OUT = C.DATA_ROOT / "work" / "robust"


def main():
    out = {}
    for name, tag in [("R3_proposed_p720", "proposed__p720"), ("R3_convnext_spatial_p720", "convnext_spatial__p720")]:
        d, n = pooled(tag)
        if d is None or n < C.N_FOLDS:
            print("not finished:", tag); continue
        y, s = d["label"].to_numpy(), d["p1"].to_numpy()
        out[name] = {"folds": n, "n": len(y), "class_counts": np.bincount(y).tolist(), "auc": with_ci(auc, y, s),
                     "balanced_accuracy": with_ci(lambda a, b: balanced_accuracy_score(a, b), y, d["pred"].to_numpy())}
    reps = {}
    for name, tag in [("seed42_original", "proposed__patients"), ("seed43", "proposed__patients__s43"),
                      ("seed44", "proposed__patients__s44")]:
        d, n = pooled(tag)
        if d is None or n < C.N_FOLDS:
            print("not finished:", tag); continue
        y, P = d["label"].to_numpy(), d[["p0", "p1", "p2"]].to_numpy()
        reps[name] = {"n": len(y), "severity_spearman": with_ci(spear, y, P @ np.arange(3)),
                      "quadratic_kappa": with_ci(lambda a, b: cohen_kappa_score(a, b, weights="quadratic"), y, d["pred"].to_numpy()),
                      "balanced_accuracy": float(balanced_accuracy_score(y, d["pred"].to_numpy())),
                      "severe_predicted_as_severe": int(((y == 2) & (d["pred"].to_numpy() == 2)).sum())}
    if reps:
        rho = [r["severity_spearman"]["value"] for r in reps.values()]
        sig = sum(r["severity_spearman"]["perm_p"] < 0.05 for r in reps.values())
        out["R4_partitions"] = {"runs": reps, "mean_spearman": float(np.mean(rho)), "n_significant": int(sig),
                                "n_runs": len(reps), "replicated": bool(len(reps) == 3 and sig >= 2 and np.mean(rho) >= 0.15)}
    (OUT / "video_robust.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, json.dumps(v, indent=1)[:1200])


if __name__ == "__main__":
    main()
