"""Action-unit study, step 1: one row of features per participant from the per-frame py-feat
files (see DESIGN_au_study.md). Output: work/au_study/features.csv + feature_sets.json.

All dynamic features are computed after resampling each recording to 30 Hz on its own time
column, so the native frame rate cannot leak into the features.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import config as C

AU_DIR = C.DATA_ROOT / "Depression_v2 action units"
OUT = C.DATA_ROOT / "work" / "au_study"
HZ = 30.0
AUS = ["AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU11", "AU12", "AU14",
       "AU15", "AU17", "AU20", "AU23", "AU24", "AU25", "AU26", "AU28", "AU43"]
POSE = ["Pitch", "Roll", "Yaw"]
GAZE = ["gaze_pitch", "gaze_yaw", "gaze_angle"]
EMO = ["Neutral", "Happy", "Sad", "Surprise", "Fear", "Disgust", "Anger"]
AFF = ["valence", "arousal"]
NUM = AUS + POSE + GAZE + EMO + AFF


def episodes(active):
    """Number of runs of True and their mean length in samples."""
    a = np.asarray(active, dtype=np.int8)
    starts = np.flatnonzero(np.diff(np.r_[0, a]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[a, 0]) == -1)
    n = len(starts)
    return n, (float(np.mean(ends - starts + 1)) if n else 0.0)


def one(meta_path):
    m = json.loads(meta_path.read_text(encoding="utf-8"))
    cls = meta_path.parent.name.replace("_v2", "")
    df = pd.read_csv(meta_path.with_name(m["csv"]), usecols=NUM + ["time", "FaceScore", "n_faces"])
    n_all = len(df)
    df = df[(df["n_faces"] >= 1) & (df["FaceScore"] >= 0.9)].dropna(subset=NUM).sort_values("time")
    t = df["time"].to_numpy()
    grid = np.arange(t[0], t[-1], 1 / HZ)
    R = {c: np.interp(grid, t, df[c].to_numpy()) for c in NUM}        # resampled to 30 Hz
    minutes = len(grid) / HZ / 60

    f = {"subject_id": f"{cls}__{m['video'].rsplit('.', 1)[0]}", "label": cls,
         "label_idx": C.CLASS_DIRS.index(cls)}
    # ---- set S: recording settings only
    f.update(S_fps=m["fps"], S_pixels=m["width"] * m["height"], S_portrait=int(m["height"] > m["width"]),
             S_face_frac=m["face_h_frac"]["median"])
    # ---- set B: standard AU summaries
    for a in AUS:
        f[f"B_{a}_mean"] = R[a].mean()
        f[f"B_{a}_std"] = R[a].std()
    # ---- set C extras: behaviour
    for a in AUS:
        f[f"C_{a}_active"] = (R[a] > 0.5).mean()
    nb, db = episodes(R["AU43"] > 0.5)
    f.update(C_blink_per_min=nb / minutes, C_blink_dur_s=db / HZ)
    smile = R["AU12"] > 0.5
    ns, ds = episodes(smile)
    f.update(C_smile_per_min=ns / minutes, C_smile_dur_s=ds / HZ,
             C_duchenne_share=float((R["AU06"][smile] > 0.5).mean()) if smile.any() else 0.0)
    d = np.stack([np.diff(R[p]) for p in POSE]) * HZ
    f["C_head_speed"] = np.sqrt((d ** 2).sum(0)).mean()
    for p in POSE:
        f[f"C_{p}_std"] = R[p].std()
    f.update(C_gaze_pitch_mean=R["gaze_pitch"].mean(), C_gaze_yaw_absmean=np.abs(R["gaze_yaw"]).mean(),
             C_gaze_angle_mean=R["gaze_angle"].mean(), C_gaze_angle_std=R["gaze_angle"].std(),
             C_gaze_speed=(np.abs(np.diff(R["gaze_angle"])) * HZ).mean())
    f["C_face_speed"] = np.mean([np.abs(np.diff(R[a])).mean() * HZ for a in AUS])
    for e in EMO:
        f[f"C_{e}_mean"] = R[e].mean()
    for a in AFF:
        f[f"C_{a}_mean"] = R[a].mean()
        f[f"C_{a}_std"] = R[a].std()
    # ---- set W: speech rate (exploratory) and bookkeeping
    f["W_wpm"] = m.get("words", 0) / (m["frames"] / m["fps"] / 60)
    f.update(info_minutes=minutes, info_frames_used=len(df), info_frac_dropped=1 - len(df) / n_all,
             info_resolution=f"{m['width']}x{m['height']}")
    return f


def main():
    metas = sorted(AU_DIR.glob("*/*.meta.json"))
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(one, metas))
    df = pd.DataFrame(rows).sort_values("subject_id").reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "features.csv", index=False)
    cols = lambda p: [c for c in df.columns if c.startswith(p)]
    sets = {"S": cols("S_"), "B": cols("B_"), "C": cols("B_") + cols("C_"), "W": cols("W_")}
    (OUT / "feature_sets.json").write_text(json.dumps(sets, indent=1))
    print(df.groupby("label").size().to_dict(), "| features:", {k: len(v) for k, v in sets.items()})
    print(df.groupby("label")[["info_minutes", "info_frac_dropped"]].median().round(3))
    print("non-finite values:", int((~np.isfinite(df.select_dtypes(float))).sum().sum()))


if __name__ == "__main__":
    main()
