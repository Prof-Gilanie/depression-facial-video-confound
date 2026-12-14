"""Step 2 (paper 3.2 / 3.5): participant-level splits. Every frame of a participant lives in
exactly one partition, so no identity can leak between training and evaluation.

Two protocols are written to work/splits.json:

  "cv"      five participant-level stratified folds (Tables 3 and 4 report mean +- SD over
            these). For each fold, an inner validation set of participants is carved out of the
            training participants and used for early stopping / LR schedule only, so the
            reported test fold is never seen during model selection.
  "holdout" the 80/20 per-class participant split described in 3.2
            (train / inner_val / test), for a single held-out estimate.

Run once and keep splits.json fixed for every model, so baselines, ablations and the
proposed model are compared on identical participants (required for the paired tests).
"""
import json

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

import config as C


def inner_split(ids, labels, seed):
    tr, va = train_test_split(ids, test_size=C.INNER_VAL_FRAC, stratify=labels, random_state=seed)
    return sorted(tr), sorted(va)


def main():
    df = pd.read_csv(C.MANIFEST)
    df = df[df["n_faces"] >= C.SEQ_LEN].reset_index(drop=True)   # need at least one sequence
    ids, y = df["subject_id"].to_numpy(), df["label_idx"].to_numpy()
    lab = dict(zip(ids, y))

    out = {"seed": C.SEED, "n_subjects": len(ids), "cv": [], "holdout": {}}

    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    for k, (tr_i, te_i) in enumerate(skf.split(ids, y)):
        tr, va = inner_split(ids[tr_i], y[tr_i], C.SEED + k)
        out["cv"].append({"fold": k, "train": tr, "inner_val": va, "test": sorted(ids[te_i])})

    tr_all, te = train_test_split(ids, test_size=C.HOLDOUT_FRAC, stratify=y, random_state=C.SEED)
    tr, va = inner_split(tr_all, [lab[i] for i in tr_all], C.SEED)
    out["holdout"] = {"train": tr, "inner_val": va, "test": sorted(te)}

    # sanity: no participant in two partitions of the same fold
    for f in out["cv"] + [out["holdout"]]:
        s = [set(f["train"]), set(f["inner_val"]), set(f["test"])]
        assert not (s[0] & s[1] or s[0] & s[2] or s[1] & s[2]), "participant leakage"

    C.SPLITS.parent.mkdir(parents=True, exist_ok=True)
    C.SPLITS.write_text(json.dumps(out, indent=1, default=str))

    def counts(part):
        return pd.Series([lab[i] for i in part]).map(dict(enumerate(C.CLASS_DIRS))).value_counts().to_dict()
    for f in out["cv"]:
        print(f"fold {f['fold']}: train {counts(f['train'])} | inner_val {counts(f['inner_val'])} "
              f"| test {counts(f['test'])}")
    h = out["holdout"]
    print(f"holdout: train {counts(h['train'])} | inner_val {counts(h['inner_val'])} | test {counts(h['test'])}")


if __name__ == "__main__":
    main()
