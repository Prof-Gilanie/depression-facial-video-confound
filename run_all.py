"""Step 4: run every experiment of Tables 3 and 4 on the same five participant-level folds.

    python run_all.py                  # everything (9 models x 5 folds)
    python run_all.py --exps proposed resnet18
    python run_all.py --protocol holdout

A fold whose metrics.json already exists is skipped, so the run can be stopped and resumed.
"""
import argparse

import torch

import config as C
from train import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="*", default=list(C.EXPERIMENTS))
    ap.add_argument("--protocol", default="cv", choices=["cv", "holdout"])
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = [None] if args.protocol == "holdout" else list(range(C.N_FOLDS))
    for exp in args.exps:
        for f in folds:
            tag = "holdout" if f is None else f"fold{f}"
            if (C.RUNS_DIR / exp / tag / "metrics.json").exists():
                print(f"skip {exp} {tag} (done)")
                continue
            run(exp, args.protocol, f, device)


if __name__ == "__main__":
    main()
