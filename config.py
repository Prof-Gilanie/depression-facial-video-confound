"""Central configuration for the depression-severity pipeline.

Every value that the manuscript states is marked  # paper: <section>.
Values the manuscript leaves open are marked     # NOT IN PAPER: <choice made>.
Edit paths here; nothing else needs to change between machines.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
DATA_ROOT = Path(os.environ.get("DEPRESSION_DATA_ROOT", "data"))  # folder with normal/ mild/ moderate/ severe/ and "Yolo frames"/
CLASS_DIRS = ["normal", "mild", "moderate", "severe"]          # paper: 3.1, label order 0..3
FACES_DIR = DATA_ROOT / "work" / "faces"                       # one sub-folder of JPEG crops per participant
MANIFEST = DATA_ROOT / "work" / "manifest.csv"                 # one row per participant
SPLITS = DATA_ROOT / "work" / "splits.json"
RUNS_DIR = DATA_ROOT / "work" / "runs"

# ---------------------------------------------------------------- preprocessing (paper: 3.2)
EXTRACT_FPS = 30        # paper says 60 fps. NOT IN PAPER: the recordings are mostly 30 fps
                        # (some 26-60), so 60 would duplicate frames; every video is resampled
                        # to one common rate so a 32-frame window spans the same time in all
                        # classes (the native rate differs by class folder and would leak).
IMG_SIZE = 224          # paper: 3.2
FACE_MARGIN = 0.20      # NOT IN PAPER: margin around the MTCNN box before cropping
MTCNN_DETECT_WIDTH = 640  # NOT IN PAPER: frames are downscaled to this width for detection only
JPEG_QUALITY = 95

# ---------------------------------------------------------------- sequences / splits
SEQ_LEN = 32            # paper: 3.2, non-overlapping windows of 32 consecutive frames
N_FOLDS = 5             # paper: 3.2 / 3.5, participant-level five-fold CV
HOLDOUT_FRAC = 0.20     # paper: 3.2, 80/20 per severity class
INNER_VAL_FRAC = 0.15   # NOT IN PAPER: participants carved out of each training fold for
                        # early stopping, so the reported fold is never used for selection
SEED = 42

# ---------------------------------------------------------------- training (paper: 3.5)
BATCH_SIZE = 32         # paper: 3.5 (sequences per optimiser step)
MICRO_BATCH = 8         # NOT IN PAPER: gradient accumulation; 32 x 32 frames at 224 px does not
                        # fit the GPU in one pass. Effective batch stays BATCH_SIZE.
FRAME_BATCH = 64        # batch size for frame-level (spatial-only) models
EPOCHS = 50             # paper: 3.5
LR = 1e-4               # paper: 3.5, Adam
PATIENCE = 10           # paper: 3.5, early stopping on validation loss
LR_FACTOR, LR_PATIENCE = 0.5, 3   # NOT IN PAPER: "a learning-rate scheduler" -> ReduceLROnPlateau
LSTM_UNITS = 256        # paper: 3.3.5
HEAD_UNITS = (256, 128) # NOT IN PAPER: "a stack of fully connected layers"
DROPOUT = 0.5           # NOT IN PAPER (tuned in 3.8)
SE_REDUCTION = 16       # NOT IN PAPER: standard SE/CBAM reduction ratio
CBAM_KERNEL = 7         # NOT IN PAPER: standard CBAM spatial kernel
NUM_WORKERS = 8
AMP = True              # mixed precision

# Paper 3.5 quotes class weights normal 0.82, mild 0.92, moderate 0.56, severe 1.03.
# They are inverse frame frequency scaled by ~0.79. The code recomputes them from the
# training participants of each fold (weight_c = N / (K * n_c)) instead of hard-coding them.
PAPER_CLASS_WEIGHTS = [0.82, 0.92, 0.56, 1.03]

# NOT IN PAPER: cap on sequences drawn per participant per training epoch (fresh random draw
# every epoch). None = every sequence, as the paper implies; that is ~100k+ sequences/epoch.
MAX_SEQS_PER_SUBJECT = 40      # reduced run (DESIGN_video_study.md); also balances long and short recordings
VAL_MAX_SEQS = 40              # inner-validation: evenly spaced sequences per participant (test uses all)

# ---------------------------------------------------------------- experiments (Tables 3 and 4)
# name: (backbone timm id, use_se, use_cbam, temporal)  temporal in {"frame", "mean", "lstm"}
EXPERIMENTS = {
    # Table 3 baselines: single-backbone, frame-level ("purely spatial, single-frame view")
    "resnet18":      ("resnet18", False, False, "frame"),
    "swin":          ("swin_tiny_patch4_window7_224", False, False, "frame"),
    "densenet121":   ("densenet121", False, False, "frame"),
    "vit":           ("vit_base_patch16_224", False, False, "frame"),
    # Table 4 ablation ladder
    "convnext_spatial": ("convnext_tiny.fb_in22k_ft_in1k", False, False, "frame"),  # ConvNeXt-Tiny (spatial only)
    "convnext_td":      ("convnext_tiny.fb_in22k_ft_in1k", False, False, "mean"),   # + time-distributed
    "convnext_td_se":   ("convnext_tiny.fb_in22k_ft_in1k", True, False, "mean"),    # + SE
    "convnext_td_se_cbam": ("convnext_tiny.fb_in22k_ft_in1k", True, True, "mean"),  # + CBAM
    "proposed":         ("convnext_tiny.fb_in22k_ft_in1k", True, True, "lstm"),     # + LSTM (full model)
}
