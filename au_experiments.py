"""Action-unit study, step 2: the experiments fixed in DESIGN_au_study.md.

    python au_experiments.py            # full run (about 20-40 min)
    python au_experiments.py --quick    # 2 repeats, 20 permutations, for a smoke test

Outputs in work/au_study/: results.json, results.md, single_features_q1.csv,
single_features_q2_720p.csv, oof_<task>_<set>_<model>.csv (out-of-fold predictions).
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

import config as C

warnings.filterwarnings("ignore")
OUT = C.DATA_ROOT / "work" / "au_study"
RNG = 20261207


def make_model(kind, seed):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegressionCV(
            Cs=np.logspace(-3, 1, 9), cv=StratifiedKFold(5, shuffle=True, random_state=seed),
            scoring="neg_log_loss", class_weight="balanced", max_iter=3000))
    return RandomForestClassifier(500, class_weight="balanced", random_state=seed, n_jobs=1)


def oof_proba(X, y, kind, seed):
    """Out-of-fold class probabilities from one stratified 5-fold split (participant level:
    one row is one participant)."""
    P = np.zeros((len(y), len(np.unique(y))))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        P[te] = make_model(kind, seed).fit(X[tr], y[tr]).predict_proba(X[te])
    return P


def metrics(y, P):
    k = P.shape[1]
    if k == 2:
        return {"auc": roc_auc_score(y, P[:, 1]), "bal_acc": balanced_accuracy_score(y, P[:, 1] > 0.5)}
    pred, expected = P.argmax(1), P @ np.arange(k)
    return {"spearman": spearmanr(expected, y)[0], "bal_acc": balanced_accuracy_score(y, pred),
            "qwk": cohen_kappa_score(y, pred, weights="quadratic"),
            "macro_f1": f1_score(y, pred, average="macro")}


def bootstrap_ci(y, P, key, n=2000, P2=None):
    """95% CI of a metric (or of the difference P - P2) by resampling participants."""
    rng, vals, idx_all = np.random.default_rng(RNG), [], np.arange(len(y))
    while len(vals) < n:
        i = rng.choice(idx_all, len(y))
        if len(np.unique(y[i])) < len(np.unique(y)):
            continue
        v = metrics(y[i], P[i])[key]
        if P2 is not None:
            v -= metrics(y[i], P2[i])[key]
        vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def perm_stat(X, y, key, seed):
    yp = np.random.default_rng(seed).permutation(y)
    return metrics(yp, oof_proba(X, yp, "lr", seed))[key]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    n_rep, n_perm = (2, 20) if a.quick else (20, 500)

    df = pd.read_csv(OUT / "features.csv")
    sets = json.loads((OUT / "feature_sets.json").read_text())
    sets["C+W"] = sets["C"] + sets["W"]
    pat, hd = df["label_idx"] > 0, df["info_resolution"] == "720x1280"
    tasks = {  # name: (row mask, labels, headline metric)
        "Q1_severity_patients": (pat, df["label_idx"] - 1, "spearman"),
        "Q1b_mild_vs_modsev": (pat, (df["label_idx"] > 1).astype(int), "auc"),
        "Q2_normal_vs_depressed_all": (df["label_idx"] >= 0, (df["label_idx"] > 0).astype(int), "auc"),
        "Q2_normal_vs_depressed_720p": (hd, (df["label_idx"] > 0).astype(int), "auc"),
        "Q3_four_class": (df["label_idx"] >= 0, df["label_idx"], "bal_acc"),
    }
    res, store = {}, {}
    for tname, (mask, ylab, key) in tasks.items():
        y = ylab[mask].to_numpy()
        res[tname] = {"n": int(mask.sum()), "class_counts": np.bincount(y).tolist(), "headline": key, "sets": {}}
        for sname in ["S", "B", "C", "W", "C+W"]:
            X = df.loc[mask, sets[sname]].to_numpy(float)
            for kind in ["lr", "rf"]:
                Ps = Parallel(n_jobs=-1)(delayed(oof_proba)(X, y, kind, s) for s in range(n_rep))
                per_rep = pd.DataFrame([metrics(y, P) for P in Ps])
                Pm = np.mean(Ps, axis=0)                       # repeat-averaged out-of-fold probabilities
                store[(tname, sname, kind)] = (y, Pm)
                r = {"mean_over_repeats": per_rep.mean().round(4).to_dict(),
                     "sd_over_repeats": per_rep.std().round(4).to_dict(),
                     "ci95_headline": bootstrap_ci(y, Pm, key)}
                res[tname]["sets"][f"{sname}|{kind}"] = r
                out = pd.DataFrame(Pm, columns=[f"p{k}" for k in range(Pm.shape[1])])
                out.insert(0, "label", y); out.insert(0, "subject_id", df.loc[mask, "subject_id"].to_numpy())
                out.to_csv(OUT / f"oof_{tname}_{sname.replace('+', '')}_{kind}.csv", index=False)
                print(f"{tname:30s} {sname:4s} {kind}: {key} {r['mean_over_repeats'][key]:.3f} "
                      f"CI {np.round(r['ci95_headline'], 3)}")
        # paired comparisons on identical participants (primary model)
        cmp = {}
        for a_, b_ in [("C", "S"), ("C", "B"), ("B", "S"), ("C+W", "C")]:
            (y1, Pa), (_, Pb) = store[(tname, a_, "lr")], store[(tname, b_, "lr")]
            cmp[f"{a_} minus {b_}"] = {"diff": float(metrics(y1, Pa)[key] - metrics(y1, Pb)[key]),
                                        "ci95": bootstrap_ci(y1, Pa, key, P2=Pb)}
        res[tname]["paired_differences_lr"] = cmp
        # permutation test, primary model, sets C and B
        if tname in ("Q1_severity_patients", "Q2_normal_vs_depressed_all", "Q2_normal_vs_depressed_720p"):
            for sname in ["C", "B"]:
                X = df.loc[mask, sets[sname]].to_numpy(float)
                null = np.array(Parallel(n_jobs=-1)(delayed(perm_stat)(X, y, key, 1000 + i) for i in range(n_perm)))
                obs = res[tname]["sets"][f"{sname}|lr"]["mean_over_repeats"][key]
                p = (1 + (null >= obs).sum()) / (1 + n_perm)
                res[tname][f"permutation_p_{sname}_lr"] = float(p)
                res[tname][f"permutation_null_{sname}_mean_p95"] = [float(null.mean()), float(np.percentile(null, 95))]
                print(f"{tname:30s} set {sname} permutation p = {p:.4f} (null mean {null.mean():.3f})")

    # ---------------- single-feature analysis
    feats = sets["C"] + sets["W"]
    q1 = df[pat]
    rows = []
    for f in feats:
        rho, p = spearmanr(q1[f], q1["label_idx"])
        rows.append({"feature": f, "spearman_rho": rho, "p": p,
                     **{f"median_{c}": df.loc[df.label == c, f].median() for c in C.CLASS_DIRS}})
    s1 = pd.DataFrame(rows); s1["q_fdr"] = multipletests(s1["p"], method="fdr_bh")[1]
    s1.sort_values("p").to_csv(OUT / "single_features_q1.csv", index=False)
    sub = df[hd]; n0, n1 = sub[sub.label_idx == 0], sub[sub.label_idx > 0]
    rows = []
    for f in feats:
        u, p = mannwhitneyu(n1[f], n0[f], alternative="two-sided")
        rows.append({"feature": f, "rank_biserial_dep_minus_normal": 2 * u / (len(n1) * len(n0)) - 1, "p": p,
                     "median_normal": n0[f].median(), "median_depressed": n1[f].median()})
    s2 = pd.DataFrame(rows); s2["q_fdr"] = multipletests(s2["p"], method="fdr_bh")[1]
    s2.sort_values("p").to_csv(OUT / "single_features_q2_720p.csv", index=False)
    res["single_features"] = {"q1_n_fdr_significant": int((s1.q_fdr < 0.05).sum()), "q1_n_tested": len(s1),
                              "q1_top5": s1.sort_values("p").head(5)[["feature", "spearman_rho", "p", "q_fdr"]].round(4).to_dict("records"),
                              "q2_720p_n_fdr_significant": int((s2.q_fdr < 0.05).sum()),
                              "q2_720p_top8": s2.sort_values("p").head(8)[["feature", "rank_biserial_dep_minus_normal", "p", "q_fdr"]].round(4).to_dict("records")}
    res["run"] = {"repeats": n_rep, "permutations": n_perm, "quick": a.quick}
    (OUT / ("results_quick.json" if a.quick else "results.json")).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["single_features"], indent=1))


if __name__ == "__main__":
    main()
