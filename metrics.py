"""Subject-level metrics (paper 3.6).

Sequence predictions are aggregated to one prediction per participant by majority vote over
the participant's sequences (ties broken by the mean probability). The subject's probability
vector (needed for AUC) is the mean of its sequence probabilities. All metrics are computed
per subject, so participants with longer recordings do not dominate.
The number of classes is read from the p0..pK-1 columns, so the same code serves the
four-class task and the patients-only three-class severity task.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)

import config as C


def _pcols(df):
    return sorted([c for c in df.columns if c[0] == "p" and c[1:].isdigit()], key=lambda c: int(c[1:]))


def aggregate_to_subjects(seq_df):
    """seq_df columns: subject_id, label, p0..p{K-1}. Returns one row per subject with
    label, pred (majority vote), p0..p{K-1} (mean prob), n_seq."""
    pcols = _pcols(seq_df)
    K = len(pcols)
    rows = []
    for sid, g in seq_df.groupby("subject_id"):
        probs = g[pcols].to_numpy()
        votes = np.bincount(probs.argmax(1), minlength=K)
        mean_p = probs.mean(0)
        winners = np.flatnonzero(votes == votes.max())
        pred = int(winners[np.argmax(mean_p[winners])])
        rows.append(dict(subject_id=sid, label=int(g["label"].iloc[0]), pred=pred,
                         n_seq=len(g), **{c: v for c, v in zip(pcols, mean_p)}))
    return pd.DataFrame(rows)


def subject_metrics(sub_df, class_names=None):
    pcols = _pcols(sub_df)
    K = len(pcols)
    class_names = class_names or (C.CLASS_DIRS if K == len(C.CLASS_DIRS) else C.CLASS_DIRS[-K:])
    y, yhat = sub_df["label"].to_numpy(), sub_df["pred"].to_numpy()
    P = sub_df[pcols].to_numpy()
    out = {"n_subjects": len(y), "accuracy": accuracy_score(y, yhat)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y, yhat, labels=range(K), average=avg, zero_division=0)
        out.update({f"{avg}_precision": p, f"{avg}_recall": r, f"{avg}_f1": f})
    # per-class (the paper does not report these; reviewers will ask for them)
    p, r, f, s = precision_recall_fscore_support(y, yhat, labels=range(K), zero_division=0)
    for k, name in enumerate(class_names):
        out.update({f"{name}_precision": p[k], f"{name}_recall": r[k], f"{name}_f1": f[k], f"{name}_n": int(s[k])})
    try:  # one-vs-rest macro AUC; undefined if a class is absent from the fold
        out["macro_auc"] = roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(range(K)))
    except ValueError:
        out["macro_auc"] = float("nan")
    out["confusion"] = confusion_matrix(y, yhat, labels=range(K)).tolist()
    return out
