# Depression severity from clinical facial video: analysis code

Code for the paper "Depression Severity Classification from Clinical Facial Video: A
Confound-Controlled Evaluation of a Spatiotemporal Deep Learning Framework".

This folder contains code and the analysis plans only. It contains no recordings, no face
crops, no participant-level files and no clinical record sheet. The recordings show
identifiable faces and are not distributed.

## Data layout expected

Set the environment variable `DEPRESSION_DATA_ROOT` to a folder that holds

- `normal/`, `mild/`, `moderate/`, `severe/`: one video per participant;
- `Yolo frames/<class>/<video name>/frame_<N>_face_<M>.jpg`: face crops produced by a face
  detector (the crops used in the paper were supplied in this form).

Everything the code writes goes to `<DEPRESSION_DATA_ROOT>/work`.

## Environment

Python 3.12, one CUDA GPU with 24 GB of memory. Install with `pip install -r requirements.txt`.

## Run order

| Step | Command | Paper |
|---|---|---|
| 1 | `python 01b_import_yolo_faces.py` | 3.2: one crop per frame, resampled to 30 fps, 224 px |
| 2 | `python 02_make_splits.py` | 3.2: participant-level five folds with inner validation |
| 3 | `python run_all.py` | 3.3 to 3.5: nine configurations, five folds each |
| 4 | `python train.py --exp proposed --subset patients` (folds 0 to 4) | 3.6: patients-only severity model |
| 5 | `python video_eval.py` | Tables 3 to 5, Fig. 7 |
| 6 | `python au_features.py` then `python au_experiments.py` | 3.7, 4.4: action units, recording-settings reference |
| 7 | `python make_extra_splits.py` | 3.8: partitions for the robustness runs |
| 8 | `python train.py --exp proposed --subset p720`, `--exp convnext_spatial --subset p720`, `--exp proposed --subset patients --split-seed 43` and `44` | 3.8 |
| 9 | `python robust_features.py`, `python robust_experiments.py`, `python robust_eval.py` | 4.5, Table 6 |
| 10 | `python make_method_figs.py` | Figs 1 to 6 |

`au_features.py` reads per-frame Py-Feat output and Whisper transcripts from `work/`; these are
produced with the Py-Feat `Detector` and faster-whisper `large-v3` on each video.

## Analysis plans

`DESIGN_video_study.md`, `DESIGN_au_study.md` and `DESIGN_robustness_study.md` were written
before the corresponding experiments were run. They state the outcomes, the tests and the
results that would stop each claim.

## Data availability

The recordings cannot be shared publicly because they show identifiable faces of patients.
Requests for access for research purposes can be addressed to the corresponding author and are
subject to approval by the institutional ethics office.

## Licence and citation

The code is released under the MIT licence (see `LICENSE`). The citation of the paper will be
added here once it is published.
