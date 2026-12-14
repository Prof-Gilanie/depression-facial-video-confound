"""Step 3 (paper 3.5): train one model on one fold and score its held-out participants.

    python train.py --exp proposed --fold 0          # one CV fold
    python train.py --exp proposed --protocol holdout
    python train.py --exp resnet18 --fold all

Weighted categorical cross-entropy (inverse frame frequency of the fold's training
participants), Adam lr 1e-4, ReduceLROnPlateau, effective batch 32, up to 50 epochs, early
stopping patience 10 on the inner-validation loss. The best inner-validation checkpoint is
then applied once to the fold's test participants.

Outputs in work/runs/<exp>/<fold>/: best.pt, history.csv, test_sequences.csv,
test_subjects.csv, metrics.json.
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config as C
from dataset import SequenceDataset
from metrics import aggregate_to_subjects, subject_metrics
from models import build_model, count_params


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_split(protocol, fold, path=None):
    s = json.loads((path or C.SPLITS).read_text())
    return s["holdout"] if protocol == "holdout" else s["cv"][fold]


def run_tag(exp, subset="all", split_seed=None):
    return exp + ("" if subset == "all" else f"__{subset}") + (f"__s{split_seed}" if split_seed else "")


def class_weights(train_ds):
    """weight_c = N / (K * n_c) over training frames (paper 3.5: inversely proportional to
    frame frequency)."""
    n = train_ds.frame_label_counts()
    w = n.sum() / (len(n) * np.maximum(n, 1))
    return torch.tensor(w, dtype=torch.float32)


def loss_fn(model, logits, y, crit):
    if model.temporal == "frame":                          # every frame carries the sequence label
        B, T, K = logits.shape
        return crit(logits.reshape(B * T, K), y.repeat_interleave(T))
    return crit(logits, y)


@torch.no_grad()
def predict(model, loader, device, crit=None):
    model.eval()
    rows, tot, n = [], 0.0, 0
    for x, y, sid in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=C.AMP and device.type == "cuda"):
            logits = model(x)
            if crit is not None:
                tot += loss_fn(model, logits, y, crit).item() * len(y); n += len(y)
        p = (logits.float().softmax(-1).mean(1) if model.temporal == "frame" else logits.float().softmax(-1)).cpu().numpy()
        for s, lab, pr in zip(sid, y.cpu().numpy(), p):
            rows.append({"subject_id": s, "label": int(lab), **{f"p{k}": float(v) for k, v in enumerate(pr)}})
    return pd.DataFrame(rows), (tot / n if n else float("nan"))


def run(exp, protocol, fold, device, overrides=None, out_dir=None, epochs=C.EPOCHS, evaluate_test=True,
        subset="all", split_seed=None):
    """subset="patients": three-class severity (mild, moderate, severe) on patients only; the
    normal participants are removed from every partition of the same folds."""
    overrides = dict(overrides or {})
    # robustness study (DESIGN_robustness_study.md): "p720" = two-class model on the 720x1280
    # recordings only (its own partition); split_seed = another five-fold partition of everyone
    seed_all(C.SEED + (0 if fold is None else fold) + (split_seed or 0))
    spath = (C.SPLITS.with_name("splits_p720.json") if subset == "p720"
             else C.SPLITS.with_name(f"splits_seed{split_seed}.json") if split_seed else None)
    split = load_split(protocol, fold, spath)
    man = pd.read_csv(C.MANIFEST)
    labels = dict(zip(man["subject_id"], man["label_idx"]))
    tag = run_tag(exp, subset, split_seed)
    if subset == "p720":
        labels = {s: int(l > 0) for s, l in labels.items()}
        overrides["n_classes"] = 2
    if subset == "patients":
        split = {k: [s for s in v if labels[s] > 0] for k, v in split.items() if isinstance(v, list)}
        labels = {s: l - 1 for s, l in labels.items() if l > 0}
        overrides["n_classes"] = 3
    out_dir = out_dir or C.RUNS_DIR / tag / (protocol if protocol == "holdout" else f"fold{fold}")
    out_dir.mkdir(parents=True, exist_ok=True)

    lr = overrides.pop("lr", C.LR)
    batch_size = overrides.pop("batch_size", C.BATCH_SIZE)
    model = build_model(exp, **overrides).to(device)
    frame_mode = model.temporal == "frame"

    train_ds = SequenceDataset(split["train"], labels, train=True,
                               max_seqs_per_subject=C.MAX_SEQS_PER_SUBJECT,
                               frames_per_item=8 if frame_mode else None)   # NOT IN PAPER: 8 frames/seq for frame-level models
    val_ds = SequenceDataset(split["inner_val"], labels, train=False, max_seqs_per_subject=C.VAL_MAX_SEQS)
    test_ds = SequenceDataset(split["test"], labels, train=False)

    micro = C.MICRO_BATCH if not frame_mode else max(1, C.FRAME_BATCH // 8)
    accum = max(1, batch_size // micro)
    dl_kw = dict(num_workers=C.NUM_WORKERS, pin_memory=True, persistent_workers=C.NUM_WORKERS > 0)
    val_dl = DataLoader(val_ds, batch_size=micro, shuffle=False, **dl_kw)
    test_dl = DataLoader(test_ds, batch_size=micro, shuffle=False, **dl_kw)

    w = class_weights(train_ds)
    print(f"[{exp} {out_dir.name}] params {count_params(model)/1e6:.1f}M | train/val/test seqs "
          f"{len(train_ds)}/{len(val_ds)}/{len(test_ds)} | class weights {np.round(w.numpy(), 3)} "
          f"(paper quotes {C.PAPER_CLASS_WEIGHTS})")
    crit = nn.CrossEntropyLoss(weight=w.to(device))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=C.LR_FACTOR, patience=C.LR_PATIENCE)
    scaler = torch.amp.GradScaler(enabled=C.AMP and device.type == "cuda")

    best, bad, hist = float("inf"), 0, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        train_ds.resample()
        train_dl = DataLoader(train_ds, batch_size=micro, shuffle=True, drop_last=False,
                              num_workers=C.NUM_WORKERS, pin_memory=True)
        model.train(); opt.zero_grad(set_to_none=True)
        tl, tn = 0.0, 0
        for i, (x, y, _) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=C.AMP and device.type == "cuda"):
                loss = loss_fn(model, model(x), y, crit)
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0 or i + 1 == len(train_dl):
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            tl += loss.item() * len(y); tn += len(y)
        val_seq, vl = predict(model, val_dl, device, crit)
        vm = subject_metrics(aggregate_to_subjects(val_seq))
        sched.step(vl)
        hist.append(dict(epoch=ep, train_loss=tl / tn, val_loss=vl, val_acc=vm["accuracy"],
                         val_macro_f1=vm["macro_f1"], lr=opt.param_groups[0]["lr"], sec=time.time() - t0))
        pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
        print(f"  ep {ep:02d} train {tl/tn:.4f} val {vl:.4f} acc {vm['accuracy']:.3f} "
              f"F1 {vm['macro_f1']:.3f} ({time.time()-t0:.0f}s)")
        if vl < best:
            best, bad = vl, 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            bad += 1
            if bad >= C.PATIENCE:
                print(f"  early stop at epoch {ep}")
                break

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    result = {"exp": exp, "protocol": protocol, "fold": fold, "best_val_loss": best,
              "epochs_run": len(hist), "val": subject_metrics(aggregate_to_subjects(predict(model, val_dl, device)[0]))}
    if evaluate_test:
        seq, _ = predict(model, test_dl, device)
        sub = aggregate_to_subjects(seq)
        seq.to_csv(out_dir / "test_sequences.csv", index=False)
        sub.to_csv(out_dir / "test_subjects.csv", index=False)
        result["test"] = subject_metrics(sub)
        t = result["test"]
        print(f"[{exp} {out_dir.name}] TEST acc {t['accuracy']:.3f} macro-F1 {t['macro_f1']:.3f} "
              f"macro-AUC {t['macro_auc']:.3f}")
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=1))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(C.EXPERIMENTS))
    ap.add_argument("--protocol", default="cv", choices=["cv", "holdout"])
    ap.add_argument("--fold", default="all", help="0..4 or 'all' (cv only)")
    ap.add_argument("--subset", default="all", choices=["all", "patients", "p720"])
    ap.add_argument("--split-seed", type=int, default=None, help="use work/splits_seed<N>.json")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.protocol == "holdout":
        run(args.exp, "holdout", None, device, subset=args.subset)
    else:
        folds = range(C.N_FOLDS) if args.fold == "all" else [int(args.fold)]
        for f in folds:
            tag = run_tag(args.exp, args.subset, args.split_seed)
            if (C.RUNS_DIR / tag / f"fold{f}" / "metrics.json").exists():
                print(f"skip {tag} fold{f} (done)")
                continue
            run(args.exp, "cv", f, device, subset=args.subset, split_seed=args.split_seed)


if __name__ == "__main__":
    main()
