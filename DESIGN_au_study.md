# Action-unit study: design fixed before any outcome analysis (7 Dec 2026)

Data: 127 participants (41 normal, 28 mild, 47 moderate, 11 severe), one video each, per-frame
py-feat output in `Depression_v2 action units`. Labels are clinical categories; there is no score.

What was already looked at before this design: file counts, recording settings per class, and a
settings-only classifier (normal vs depressed AUC 0.69; patients-only severity at chance). No facial
feature has been compared between classes.

## Questions

* **Q1 (primary). Severity among patients (n = 86).** Do facial-behaviour features order mild <
  moderate < severe? Recording settings do not separate these groups, so this is the clean question.
* **Q2. Normal vs depressed.** All participants (41 vs 86) and the 720x1280-only subset (38 vs 43),
  which removes the resolution difference between groups.
* **Q3. Four classes** (normal, mild, moderate, severe), for comparison with the manuscript.

## Feature sets (one row per participant; all rates use the time column, not frame counts)

* **S. Settings only**: fps, pixel count, orientation, face size in frame. The confound baseline.
* **B. Standard AU summaries**: mean and standard deviation of the 20 action units.
* **C. B + behaviour**: per-AU activation fraction, blink rate and duration, smile episodes
  and Duchenne share, head-movement speed and range, gaze direction and variability, overall facial
  movement speed, emotion means, valence and arousal mean and variability.
* **W. Speech rate** (words per minute): exploratory only; transcripts may include the interviewer.

Frames with no face or face score < 0.9 are dropped. Series are resampled to 30 Hz before any
dynamic feature is computed, so the native frame rate (26-60 fps) cannot enter the features.

## Models and validation

* Primary model: standardised L2 logistic regression, penalty chosen by inner 5-fold CV.
  Secondary: random forest, 500 trees, default settings. Both use balanced class weights.
  No other models, no tuning beyond this.
* Participant-level stratified 5-fold CV repeated 20 times; every feature set is scored on the
  same folds. Scaling and penalty selection happen inside the training folds only.
* Metrics. Q1: Spearman correlation between predicted severity (expected class) and true severity,
  balanced accuracy, quadratic weighted kappa; also AUC for mild vs moderate-or-severe.
  Q2: AUC. Q3: balanced accuracy, macro-F1.
* Uncertainty: bootstrap over participants on out-of-fold predictions (2,000 resamples, 95% CI).
  Significance: label-permutation test (500 permutations) for the primary model on Q1 and Q2.
* Single-feature analysis: Spearman trend across severity among patients (Q1) and Mann-Whitney
  normal vs depressed in the 720p subset (Q2), Benjamini-Hochberg FDR at 0.05 within each family.

## Results that stop a claim

* Q1: if the permutation p-value for set C is 0.05 or more, the paper states that no severity
  signal was detected in facial behaviour at this sample size.
* Q2: a face result counts only if it beats set S on the same folds (bootstrap CI of the AUC
  difference excludes 0) **and** stays above chance in the 720p subset (permutation p < 0.05).
* If set C does not beat set B, the paper states that behaviour features add nothing over
  standard AU summaries.
* Severe (n = 11) is never reported alone without its confidence interval.

No untouched test set exists at this sample size; every number is a cross-validated estimate and
is reported as such. Independent replication needs the new cohort.
