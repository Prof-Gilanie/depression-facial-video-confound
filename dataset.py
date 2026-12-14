"""Sequence dataset (paper 3.2): non-overlapping windows of SEQ_LEN consecutive face crops per
participant, pixels in [0, 1], label-preserving augmentation on the training partition only.

The same augmentation parameters are applied to every frame of a sequence, so augmentation
does not inject artificial frame-to-frame motion that the LSTM could learn from.
"""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

import config as C


def subject_windows(subject_dir: Path, seq_len=C.SEQ_LEN, max_gap=2):
    """Split a participant's crops into runs of near-consecutive frames (a missed detection of
    up to `max_gap` frames does not break a run), then cut each run into non-overlapping
    windows of seq_len frames. Returns a list of lists of file paths."""
    files = sorted(subject_dir.glob("*.jpg"))
    if not files:
        return []
    idx = np.array([int(f.stem) for f in files])
    breaks = np.where(np.diff(idx) > max_gap + 1)[0] + 1
    windows = []
    for run in np.split(np.arange(len(files)), breaks):
        for s in range(0, len(run) - seq_len + 1, seq_len):
            windows.append([files[j] for j in run[s:s + seq_len]])
    return windows


class SequenceDataset(Dataset):
    """Items: (tensor [T, 3, H, W] in [0,1], label, subject_id)."""

    def __init__(self, subject_ids, labels, train=False, max_seqs_per_subject=None,
                 frames_per_item=None, seed=C.SEED):
        self.train = train
        self.max_seqs = max_seqs_per_subject
        self.frames_per_item = frames_per_item      # frame-level models: sample k frames/sequence
        self.rng = random.Random(seed)
        self.all_windows = {}
        for sid in subject_ids:
            w = subject_windows(C.FACES_DIR / sid)
            if w:
                self.all_windows[sid] = w
        self.labels = {sid: int(labels[sid]) for sid in self.all_windows}
        self.resample()

    def resample(self):
        """Called at the start of every training epoch: fresh random subset of windows per
        participant when MAX_SEQS_PER_SUBJECT is set; otherwise all windows."""
        items = []
        for sid, wins in self.all_windows.items():
            chosen = wins
            if self.max_seqs and len(wins) > self.max_seqs:
                if self.train:
                    chosen = self.rng.sample(wins, self.max_seqs)
                else:                                   # evaluation: fixed, evenly spaced over the recording
                    pick = np.linspace(0, len(wins) - 1, self.max_seqs).round().astype(int)
                    chosen = [wins[j] for j in pick]
            items += [(w, self.labels[sid], sid) for w in chosen]
        self.items = items

    def frame_label_counts(self):
        """Frames per class over all windows (used for inverse-frequency class weights)."""
        counts = np.zeros(max(self.labels.values()) + 1)
        for sid, wins in self.all_windows.items():
            counts[self.labels[sid]] += len(wins) * C.SEQ_LEN
        return counts

    def __len__(self):
        return len(self.items)

    def _augment_params(self):
        return dict(angle=random.uniform(-10, 10),                     # random rotation
                    flip=random.random() < 0.5,                        # horizontal flip
                    translate=[int(random.uniform(-0.1, 0.1) * C.IMG_SIZE),
                               int(random.uniform(-0.1, 0.1) * C.IMG_SIZE)],  # translation
                    brightness=random.uniform(0.8, 1.2))               # brightness perturbation

    def __getitem__(self, i):
        files, label, sid = self.items[i]
        if self.frames_per_item and self.train:
            files = sorted(random.sample(files, self.frames_per_item))
        frames = [TF.to_tensor(Image.open(f).convert("RGB")) for f in files]   # [0, 1]
        x = torch.stack(frames)                                                # T,3,H,W
        if self.train:
            p = self._augment_params()
            x = TF.affine(x, angle=p["angle"], translate=p["translate"], scale=1.0, shear=[0.0])
            if p["flip"]:
                x = TF.hflip(x)
            x = TF.adjust_brightness(x, p["brightness"]).clamp(0, 1)
        return x, label, sid
