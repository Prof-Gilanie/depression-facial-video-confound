"""Robustness study R1, R2, R5, R6 (DESIGN_robustness_study.md). CPU only.

    python robust_experiments.py           -> work/robust/results.json
    python robust_experiments.py --quick   (2 repeats, 20 permutations)

Uses the same models, cross-validation, bootstrap and permutation code as the action-unit study.
"""
import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import chi2_contingency, mannwhitneyu, norm, spearmanr

import config as C
from au_experiments import bootstrap_ci, metrics, oof_proba, perm_stat

OUT = C.DATA_ROOT / "work" / "robust"
JOBS = 16
GENDER = {"normal": (27, 14), "mild": (18, 9), "moderate": (20, 26), "severe": (5, 6)}   # (male, female), patient sheet


def power_auc(n0, n1, rng, sims=4000):
    """Smallest binormal AUC that a one-sided rank test at 0.05 detects with 80% power."""
    for a in np.arange(0.55, 0.90, 0.005):
        d = np.sqrt(2) * norm.ppf(a)
        x0, x1 = rng.normal(0, 1, (sims, n0)), rng.normal(d, 1, (sims, n1))
        p = mannwhitneyu(x1, x0, axis=1, alternative="greater").pvalue
        if (p < 0.05).mean() >= 0.80:
            return float(a)
    return None


def power_spearman(counts, rng, sims=4000):
    """Smallest population Spearman correlation between a score and an ordinal label with the
    given class sizes that a one-sided test at 0.05 detects with 80% power."""
    y = np.repeat(np.arange(len(counts)), counts)
    z = (y - y.mean()) / y.std()
    for r in np.arange(0.05, 0.60, 0.01):
        s = r * z[None, :] + np.sqrt(1 - r * r) * rng.normal(0, 1, (sims, len(y)))
        rho = np.array([spearmanr(row, y)[0] for row in s[:1500]])
        t = rho * np.sqrt((len(y) - 2) / (1 - rho ** 2))
        from scipy.stats import t as tdist
        if (tdist.sf(t, len(y) - 2) < 0.05).mean() >= 0.80:
            return float(rho.mean())
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    n_rep, n_perm = (2, 20) if a.quick else (20, 200)

    au = pd.read_csv(C.DATA_ROOT / "work" / "au_study" / "features.csv")
    df = au[["subject_id", "label_idx", "info_resolution", "S_fps", "S_pixels", "S_portrait", "S_face_frac"]].merge(
        pd.read_csv(OUT / "features_robust.csv"), on="subject_id")
    assert len(df) == 127
    sets = {"S": [c for c in df if c.startswith("S_")], "I": [c for c in df if c.startswith("I_")],
            "L": [c for c in df if c.startswith("L_")], "F": [c for c in df if c.startswith("F_")]}
    everyone, pat, hd = df["label_idx"] >= 0, df["label_idx"] > 0, df["info_resolution"] == "720x1280"
    dep, is720 = (df["label_idx"] > 0).astype(int), hd.astype(int)
    tasks = {  # name: (mask, labels, headline, sets, permutation test?)
        "R1_probe_720_all": (everyone, is720, "auc", ["I", "L", "F"], False),
        "R1_probe_720_patients": (pat, is720, "auc", ["I", "L", "F"], False),
        "R2_normal_vs_depressed_all": (everyone, dep, "auc", ["S", "I", "L", "F"], False),
        "R2_normal_vs_depressed_720p": (hd, dep, "auc", ["S", "I", "L", "F"], True),
        "R2_severity_patients": (pat, df["label_idx"] - 1, "spearman", ["S", "I", "L", "F"], True),
        "R2_four_class": (everyone, df["label_idx"], "bal_acc", ["S", "I", "L", "F"], False),
    }
    res = {}
    for tname, (mask, ylab, key, snames, do_perm) in tasks.items():
        y = ylab[mask].to_numpy()
        res[tname] = {"n": int(mask.sum()), "class_counts": np.bincount(y).tolist(), "headline": key, "sets": {}}
        store = {}
        for sname in snames:
            X = df.loc[mask, sets[sname]].to_numpy(float)
            Ps = Parallel(n_jobs=JOBS)(delayed(oof_proba)(X, y, "lr", s) for s in range(n_rep))
            per = pd.DataFrame([metrics(y, P) for P in Ps])
            Pm = np.mean(Ps, axis=0); store[sname] = Pm
            r = {"mean": float(per[key].mean()), "sd_over_repeats": float(per[key].std()), "ci95": bootstrap_ci(y, Pm, key)}
            if do_perm and sname != "S":
                null = np.array(Parallel(n_jobs=JOBS)(delayed(perm_stat)(X, y, key, 5000 + i) for i in range(n_perm)))
                r["perm_p"] = float((1 + (null >= r["mean"]).sum()) / (1 + n_perm)); r["null_mean"] = float(null.mean())
            res[tname]["sets"][sname] = r
            pd.DataFrame(Pm).assign(label=y, subject_id=df.loc[mask, "subject_id"].to_numpy()).to_csv(
                OUT / f"oof_{tname}_{sname}.csv", index=False)
            print(f"{tname:30s} {sname}: {key} {r['mean']:.3f} CI {np.round(r['ci95'], 3)} p {r.get('perm_p', '-')}", flush=True)
        if "S" in store:
            res[tname]["minus_S"] = {s: {"diff": float(metrics(y, store[s])[key] - metrics(y, store["S"])[key]),
                                         "ci95": bootstrap_ci(y, store[s], key, P2=store["S"])} for s in snames if s != "S"}

    rng = np.random.default_rng(20261211)
    res["R5_power"] = {"auc_720p_38_vs_43": power_auc(38, 43, rng), "auc_all_41_vs_86": power_auc(41, 86, rng),
                       "spearman_patients_28_47_11": power_spearman([28, 47, 11], rng)}
    print(res["R5_power"])

    g = GENDER
    dep_m, dep_f = sum(g[c][0] for c in ("mild", "moderate", "severe")), sum(g[c][1] for c in ("mild", "moderate", "severe"))
    t1 = np.array([g["normal"], (dep_m, dep_f)]); t2 = np.array([g[c] for c in ("mild", "moderate", "severe")])
    pf0, pf1 = g["normal"][1] / sum(g["normal"]), dep_f / (dep_m + dep_f)
    res["R6_gender"] = {"female_share": {c: g[c][1] / sum(g[c]) for c in g}, "female_share_patients": pf1,
                        "chi2_p_control_vs_patient": float(chi2_contingency(t1, correction=False)[1]),
                        "chi2_p_across_severity": float(chi2_contingency(t2, correction=False)[1]),
                        "auc_gender_alone_control_vs_patient": 0.5 + abs(pf1 - pf0) / 2}
    print(res["R6_gender"])
    res["run"] = {"repeats": n_rep, "permutations": n_perm, "quick": a.quick}
    (OUT / ("results_quick.json" if a.quick else "results.json")).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
