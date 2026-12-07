# NeuroCompare

A framework for training and comparing end-to-end 3D deep learning models on structural brain MRI, built for Alzheimer's disease vs. control classification across multiple cohorts.

All models share one preprocessing pipeline, data loader, augmentation set and training loop, so differences in results come from the architecture rather than from implementation details. Every setting is a command-line flag or a config entry; no code changes are needed between runs.

**Status:** research code, under active development. See [CHANGELOG.md](CHANGELOG.md), including fixes that affect runs before 2026-10-11.

## Features

- **Models:** residual 3D CNN, DenseNet-121/169/201/264, 3D ViT, CNN-ViT hybrid, MINiT-family transformers (NiT, MINiT, MIGNiT; Singla et al., 2022) and CNN-MINiT hybrids
- **Preprocessing:** DICOM→NIfTI (dcm2niix), skull stripping (HD-BET), registration to MNI152 1 mm (FSL FLIRT), 2nd–98th percentile intensity normalisation; manifest-driven and shardable across SLURM arrays
- **Splits:** subject-level random splits, leave-one-cohort-out, or reuse of an existing assignment; keyed by (cohort, subject) and checked for leakage and label conflicts
- **Training:** seeded runs, balanced sampling, seven loss functions, LR warmup and scheduling, MONAI GPU augmentation with a CPU fallback, NIfTI or HDF5 input
- **Domain shift:** cohort-adversarial training (DANN, optionally class-conditional) and a grouped-CV linear probe to test whether cohort information was actually removed
- **Outputs:** per-scan predictions for every split, and row-aligned penultimate-layer features for downstream analysis

## Installation

```bash
git clone https://github.com/Niko-asl/NeuroCompare.git
cd NeuroCompare
conda env create -f environment.yml
conda activate neurocompare
```

Install the PyTorch build that matches your CUDA version if the default does not (see [pytorch.org](https://pytorch.org/get-started/locally/)). Preprocessing also needs [FSL](https://fsl.fmrib.ox.ac.uk/fsl/) installed with `$FSLDIR` set.

## Data format

Training reads a single CSV (`dataset_splits.csv`) with one row per scan:

| column | meaning |
|---|---|
| `final_file` | path to the preprocessed volume (`.nii`, `.nii.gz` or `.h5`), absolute or relative to `--base_dir` |
| `group` | `AD` or control |
| `split` | `train`, `val`, `test`, and optionally `external` or any other name |
| `cohort` / `dataset` / `Dataset` | optional; required for leave-one-cohort-out and `--dann` |

`scripts/preprocess.py` and `scripts/make_splits.py` produce this file.

## Quick start

```bash
# Preprocess from a manifest (one row per scan)
python scripts/preprocess.py --manifest manifest.csv --output_dir prep

# Build subject-level splits
python scripts/make_splits.py --scans 'prep/preprocessing_results*.csv' --out splits.csv

# Train
python scripts/train.py --data splits.csv --model cnn --balanced_sampling --exp_name cnn_baseline
```

Equivalent runs can be driven from a config file: `python scripts/train.py --config configs/baseline.yaml` (command-line flags override config values). All training options are listed in [docs/train_options.md](docs/train_options.md) and via `python scripts/train.py --help`.

## Leave-one-cohort-out workflow

```bash
# 0. Manifests restricted to the foundation-model benchmark scans (present in every embedding file),
#    first sessions only, plus an all-sessions manifest for the same subjects
python scripts/build_fm_manifest.py --scans_root scans --embeddings 'emb/common_*.csv' \
    --sessions sessions.csv --out manifests/fm        # see the script header for --strip / --subject_regex

# 1. Preprocess from a manifest, sharded across a SLURM array
python scripts/preprocess.py --manifest manifests/fm_first_scan.csv --path_col path --subject_col sub_id \
    --label_col label --cohort_col Dataset --scan_col scan_id --output_dir prep --num_shards 50

# 2. Hold out a cohort
python scripts/make_splits.py --scans 'prep/preprocessing_results*.csv' --holdout_cohort AIBL --out splits_AIBL.csv

# 3. Train with and without the cohort adversary, same seed
python scripts/train.py --data splits_AIBL.csv --model cnn --seed 1 --export_features --exp_name cnn_AIBL_s1
python scripts/train.py --data splits_AIBL.csv --model cnn --seed 1 --export_features \
    --dann --dann_conditional --exp_name cnn_AIBL_dann_s1

# 4. Check whether cohort information was actually removed (the in-training adversary accuracy is not evidence)
python scripts/cohort_decodability.py --run_dir output/cnn_AIBL_dann_s1 --model cnn --splits train val test
```

With `--dann_conditional` there is one cohort classifier per diagnostic class, so the backbone removes cohort information within AD and within controls, rather than anything that differs between cohorts with different AD prevalence or control definitions. MINiT-family models have no single penultimate feature vector and are not supported with `--dann`.

## External evaluation

```bash
# Preprocess an external dataset laid out as <root>/AD and <root>/Ctrl
python scripts/preprocess_ext.py --external_data_dir /path/to/external --output_dir ext_prep

# Evaluate a trained run (architecture is read from the experiment folder)
python scripts/evaluate.py --model_folder output/cnn_baseline --external_csv ext_prep/external_dataset.csv
```

`scripts/evaluate_model.py` is a lighter standalone evaluator for a single checkpoint (`--model`, `--data`).

## Repository layout

```
configs/         example YAML config
data/            dataset, augmentation, split logic
models/          architectures and factories, DANN head
preprocessing/   conversion, brain extraction, normalisation
scripts/         command-line entry points
utils/           CLI/config parsing, losses, model utilities
docs/            option reference
```

## Citation

If you use NeuroCompare, please cite the archived release:

> Aslanichvili, N. *NeuroCompare*. Zenodo. https://doi.org/10.5281/zenodo.XXXXXXX
