"""Extra participant-level partitions for the robustness study (DESIGN_robustness_study.md).

    python make_extra_splits.py

Writes work/splits_p720.json (R3: the 81 recordings of 720 x 1280 only) and
work/splits_seed43.json, work/splits_seed44.json (R4: new five-fold partitions of all 127).
work/splits.json is not touched.
"""
import json

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

import config as C


def make(ids, y, seed):
    out = {"seed": seed, "n_subjects": len(ids), "cv": []}
    for k, (tr_i, te_i) in enumerate(StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=seed).split(ids, y)):
        tr, va = train_test_split(ids[tr_i], test_size=C.INNER_VAL_FRAC, stratify=y[tr_i], random_state=seed + k)
        f = {"fold": k, "train": sorted(tr), "inner_val": sorted(va), "test": sorted(ids[te_i])}
        assert not (set(f["train"]) & set(f["test"]) or set(f["inner_val"]) & set(f["test"]) or set(f["train"]) & set(f["inner_val"]))
        out["cv"].append(f)
    return out


def main():
    df = pd.read_csv(C.MANIFEST)
    df = df[df["n_faces"] >= C.SEQ_LEN].reset_index(drop=True)
    res = pd.read_csv(C.DATA_ROOT / "work" / "au_study" / "features.csv")[["subject_id", "info_resolution"]]
    df = df.merge(res, on="subject_id")
    hd = df[df["info_resolution"] == "720x1280"]
    jobs = {"splits_p720.json": (hd, C.SEED), "splits_seed43.json": (df, 43), "splits_seed44.json": (df, 44)}
    for name, (d, seed) in jobs.items():
        s = make(d["subject_id"].to_numpy(), d["label_idx"].to_numpy(), seed)
        (C.SPLITS.parent / name).write_text(json.dumps(s, indent=1, default=str))
        print(name, "participants", len(d), "test sizes", [len(f["test"]) for f in s["cv"]])


if __name__ == "__main__":
    main()
