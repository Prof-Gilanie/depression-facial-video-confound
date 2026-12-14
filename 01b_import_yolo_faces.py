"""Step 1, alternative to 01_extract_faces.py: reuse the face crops that already exist in
"Yolo frames/<class>/<video name>/frame_<N>_face_<M>.jpg" instead of running MTCNN.

For every participant (= one video folder) it
  * keeps one crop per frame (the largest image when YOLO saved more than one face),
  * resamples to config.EXTRACT_FPS using the native frame rate stored in the action-unit
    meta files (videos were recorded at 26-60 fps),
  * resizes to 224 x 224 and writes work/faces/<class>__<video>/<index>.jpg,
  * writes work/manifest.csv in the same format as 01_extract_faces.py.

The YOLO crops are tight boxes and are not eye-aligned; the manuscript's "MTCNN detection and
alignment" sentence must be changed to describe YOLO detection if this route is used.

    python 01b_import_yolo_faces.py            # resumable
"""
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

import config as C

YOLO_DIR = C.DATA_ROOT / "Yolo frames"
AU_DIR = C.DATA_ROOT / "Depression_v2 action units"
PAT = re.compile(r"frame_(\d+)_face_(\d+)\.jpg$", re.I)


def native_fps():
    """(class, video stem) -> fps, read from the action-unit meta files."""
    out = {}
    for f in AU_DIR.glob("*/*.meta.json"):
        m = json.loads(f.read_text(encoding="utf-8"))
        cls = f.parent.name.replace("_v2", "")
        out[(cls, Path(m["video"]).stem)] = float(m["fps"])
    return out


def import_subject(args):
    label, src, fps = args
    sid = f"{label}__{src.name}"
    dst = C.FACES_DIR / sid
    if (dst / "DONE").exists():
        return sid, label, str(src), fps, None, len(list(dst.glob("*.jpg"))), None, 0
    dst.mkdir(parents=True, exist_ok=True)

    by_frame = {}                                   # frame number -> candidate files
    for f in src.iterdir():
        m = PAT.search(f.name)
        if m:
            by_frame.setdefault(int(m.group(1)), []).append(f)
    frames = sorted(by_frame)
    n_multi = sum(len(v) > 1 for v in by_frame.values())

    step = max(1.0, fps / C.EXTRACT_FPS) if C.EXTRACT_FPS else 1.0
    kept, next_t = 0, float(frames[0]) if frames else 0.0
    for n in frames:
        if n + 1e-6 < next_t:
            continue
        next_t += step
        out_idx = int(round((n - frames[0]) / step))  # index on the resampled time line, gaps stay visible
        cands = by_frame[n]
        best = cands[0]
        if len(cands) > 1:                          # largest crop = the participant, not a bystander
            best = max(cands, key=lambda p: Image.open(p).size[0] * Image.open(p).size[1])
        with Image.open(best) as im:
            im.convert("RGB").resize((C.IMG_SIZE, C.IMG_SIZE), Image.BICUBIC) \
              .save(dst / f"{out_idx:06d}.jpg", quality=C.JPEG_QUALITY)
        kept += 1
    (dst / "DONE").write_text("ok")
    return sid, label, str(src), fps, len(frames), kept, n_multi, len(frames) - kept


def main():
    fps = native_fps()
    jobs = []
    for label in C.CLASS_DIRS:
        for src in sorted((YOLO_DIR / label).iterdir()):
            if src.is_dir():
                jobs.append((label, src, fps.get((label, src.name), 30.0)))
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for sid, label, src, f, n_src, kept, n_multi, dropped in ex.map(import_subject, jobs):
            rows.append(dict(subject_id=sid, label=label, label_idx=C.CLASS_DIRS.index(label), video=src,
                             native_fps=round(f, 2), n_read=n_src, n_faces=kept, n_missed=0,
                             n_multi_face_frames=n_multi, n_dropped_resample=dropped))
            print(f"{sid}: {kept} crops kept ({f:.0f} fps native)")
    df = pd.DataFrame(rows)
    C.MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.MANIFEST, index=False)
    print("\nParticipants per class:\n", df.groupby("label").size())
    print("Face crops per class:\n", df.groupby("label")["n_faces"].sum())


if __name__ == "__main__":
    main()
