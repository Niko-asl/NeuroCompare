# Changelog

## 2026-10-11

### Fixes (runs before this date are affected)

- `cb_focal` and `bce_logits` losses were silently unweighted: class counts were computed on a Python list and came out as zero, and `bce_logits` ignored them.
- Weight decay was applied twice (optimizer plus an explicit unsquared L2 term in the loss); now optimizer only.
- Unreadable volumes were replaced by all-zero images with the true label; they now raise an error.
- Training was unseeded; `--seed` (default 42) now controls initialisation, augmentation and sampling.
- Splits merged on subject ID alone, so a subject with scans under both labels could land in two splits; splits are now keyed by (cohort, subject) and checked for label conflicts and leakage.
- `scripts/preprocess_data.py` imported a class that no longer exists; it now forwards to `scripts/preprocess.py`.
- `--margin` has no effect (predictions are always p > 0.5); left in place for config compatibility.

### Additions

- Manifest-driven preprocessing (`--manifest`, with subject / label / cohort columns) and sharding for SLURM arrays (`--num_shards`, shard taken from `$SLURM_ARRAY_TASK_ID`).
- `scripts/make_splits.py`: subject-level random splits, leave-one-cohort-out (`--holdout_cohort`; the held-out cohort becomes split `external`), or reuse of existing split assignments (`--splits_from`).
- `train.py` evaluates val and every other split in the CSV (test, external, ...) and saves per-scan predictions with subject, cohort and scan IDs; `--export_features` saves row-aligned penultimate features for every split, including an unaugmented pass over train.
- Cohort-adversarial training (`--dann`, `--dann_conditional`, `--dann_weight`) for cnn, densenet, vit and hybrid.
- `scripts/cohort_decodability.py`: grouped-CV linear cohort probe on exported features, overall and within each class.
- `scripts/build_fm_manifest.py`: manifests restricted to the scans used in the foundation-model benchmark (first-scan and all-sessions), with per-cohort match and label-agreement counts.

## 2025-08-20

- Added MINiT / MIGNiT / NiT models (Singla et al., 2022) and CNN-hybridised variants.
- Added preprocessing and evaluation scripts for external datasets.

## 2025-07-29

- Added DenseNet models (121, 169, 201, 264).

## 2025-07-25

- Added config file support: model parameters can be declared in a YAML/JSON file instead of on the command line.

## 2025-07-22

- Added HDF5 support to the data loaders (NIfTI or HDF5).
- Added MONAI-based GPU augmentations, with the CPU pipeline kept as a fallback.
