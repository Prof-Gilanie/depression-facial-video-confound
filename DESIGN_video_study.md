# Video-model study (reduced run): design fixed before training (7 Dec 2026)

Known before this design: the action-unit study found no severity signal among patients and no
detection signal beyond recording settings (see work/au_study/results.json). No video model has
been trained on this data.

## Data

YOLO face crops, largest face per frame, resampled to 30 fps, 224 x 224 (work/faces; 484,509
crops, 127 participants). Non-overlapping 32-frame sequences. Folds: work/splits.json
(participant level; inner validation participants for early stopping; test fold scored once).

## Runs, in this order

1. **V1 (primary). Proposed model, patients only, 3 classes** (mild, moderate, severe; n = 86).
   Recording settings do not separate these classes, so a signal here is not a camera effect.
2. **V2. Proposed model, 4 classes, all 127** (the manuscript's task).
3. **V3. ConvNeXt-Tiny frame-level baseline, 4 classes** (ablation row 1), if time allows.

Reduced settings: at most 40 randomly drawn sequences per participant per training epoch (fresh
draw each epoch), 40 evenly spaced sequences per inner-validation participant, all sequences
for test participants. Everything else as in config.py (Adam 1e-4, weighted cross-entropy,
effective batch 32, up to 50 epochs, early stopping patience 10). ImageNet-22k pretrained
ConvNeXt-Tiny (timm `convnext_tiny.fb_in22k_ft_in1k`). No hyperparameter search.

**Amendment, 8 Dec 2026 (after V1-V3 results were seen).** Seven further 4-class runs were added
to fill the manuscript's comparison and ablation tables: convnext_td, convnext_td_se,
convnext_td_se_cbam, resnet18, densenet121, swin, vit. Same folds, settings and evaluation as
V2/V3. They are secondary and descriptive; no claim rests on a p-value from them.

## Evaluation (subject level, pooled out-of-fold test predictions; each participant tested once)

* V1: Spearman correlation between expected severity and true severity (headline), balanced
  accuracy, quadratic weighted kappa; AUC for mild vs moderate-or-severe.
* V2/V3: balanced accuracy and macro-F1 over 4 classes; AUC normal vs depressed on all
  participants and on the 720x1280-only subset (38 normal, 43 patients); severity Spearman among
  the patients inside the 4-class predictions.
* 95% CI by bootstrap over participants (2,000). Permutation p-value by shuffling labels against
  the fixed out-of-fold predictions (10,000 shuffles; within the subset being tested).

## Results that stop a claim

* V1 permutation p >= 0.05: no severity signal from face video at this sample size.
* V2 normal-vs-depressed counts only if the 720p-subset AUC has permutation p < 0.05; the
  all-participant AUC is reported next to the settings-only AUC (0.73) and not claimed alone.
* 4-class accuracy is reported with the settings-only figure (balanced accuracy 0.30) beside it.
