# Robustness study: plan written before the runs (11 Dec 2026)

Purpose: answer the objections a critical reviewer would raise against the revised paper.
Nothing below changes the earlier plans (`DESIGN_au_study.md`, `DESIGN_video_study.md`); every
analysis here is secondary to them and is reported whatever it shows.

A separate collection that the investigators judged unreliable is not used. Participants: the same 127.

## R1. Do the face crops themselves carry the recording conditions?

Objection: the confound is measured with four variables of the video file, but the networks see
only 224 px face crops. Is acquisition information present in the crops?

- Inputs per participant, from 64 evenly spaced crops:
  - **I**: image statistics (channel means and SDs, luminance mean and SD, saturation, sharpness
    as variance of the Laplacian, high-frequency energy). No behaviour.
  - **L**: the mean 8 × 8 thumbnail of the crops (192 values). Too coarse for expression.
  - **F**: mean frozen ConvNeXt-Tiny embedding (768 values, ImageNet weights, no training).
- Probe task: predict "recorded at 720 × 1280" from I, L and F, on all participants and on
  patients only (so that diagnosis cannot mediate). Logistic regression, 20 × 5-fold CV, AUC with
  bootstrap CI. Descriptive: an AUC well above 0.5 means the crops encode the device.

## R2. Do non-behavioural image inputs predict the label?

Same inputs I, L and F, same tasks and statistics as the action-unit study: control versus
patient on all participants and inside the 720 × 1280 subset (trained and tested inside it),
severity among patients (Spearman), four classes (balanced accuracy). Permutation tests (500,
refitted) for the 720 × 1280 and patients-only tasks.

- Reading: I and L contain no expression. If they match the fine-tuned networks on all
  participants, the networks' detection figure needs no behaviour to explain it.
- F doubles as the "frozen features" baseline a reviewer will ask for, because fine-tuning
  overfitted within one epoch.
- Claim rule: a behavioural detection or severity claim from F needs p < 0.0167 (0.05 / 3 sets)
  in the 720 × 1280 subset or among patients. Otherwise: no claim.

## R3. Models trained inside the single-resolution subset

Objection: the subset test scored models that were trained on all participants and may have
learned the resolution shortcut; that can lower as well as raise the subset AUC.

- Train the proposed framework and the frame-level ConvNeXt-Tiny as two-class models (control
  versus patient) on the 81 recordings of 720 × 1280 only, new participant-level five-fold split
  stratified by the four classes, all settings as in the paper.
- Statistic: AUC on pooled out-of-fold predictions, bootstrap CI, 10,000 label permutations.
- Claim rule (proposed framework is primary): detection is claimed only if p < 0.05. The
  frame-level model is secondary and its p-value is reported with a note on multiplicity.

## R4. Does the primary severity result survive a different partition?

Objection: the primary result (Spearman 0.20, p = 0.033, patients only) comes from one
five-fold partition, and with 86 patients the estimate depends on the partition.

- Repeat the patients-only training of the proposed framework on two further five-fold
  partitions (split seeds 43 and 44), all else unchanged.
- Rule: the result counts as **replicated** if at least two of the three partitions give
  p < 0.05 and the mean correlation is at least 0.15. Otherwise the paper states that the
  primary result is not robust to the partition.

## R5. What could this cohort have detected?

Simulation (20,000 draws): the smallest true AUC (binormal) detectable with 80% power by a
one-sided test at 0.05 for 38 versus 43 and for 41 versus 86 participants, and the smallest true
Spearman correlation for 28/47/11 patients. Reported so that "not significant" is not read as
"absent".

## R6. Gender

Gender is known per class only (125 of 127). Report the association of gender with diagnosis and
with severity (chi-square) and the AUC that gender alone would give. No adjustment is possible
without per-recording gender, and the paper says so.

## Stop rules

- If R2 shows I or L reaching the networks' AUC on all participants, the paper states that
  all-participant detection figures on this cohort are uninterpretable, with no qualification.
- If R3 is significant for the proposed framework, the paper reports detection in the subset as
  a positive finding with its interval, and the abstract is changed accordingly.
- If R4 fails, the abstract and conclusion stop calling the severity ordering a finding.
