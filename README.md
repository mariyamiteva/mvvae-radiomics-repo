# Multi-View VAE for MGMT Methylation Prediction from MRI Radiomics

Repository-ready implementation of a multi-view learning approach for predicting MGMT promoter methylation status in glioblastoma using radiomic features from T1Gd and FLAIR MRI.

This project refactors an experimental workflow into a clean, modular, and reproducible pipeline.

---

## Overview

The repository implements a hybrid pipeline combining:
- classical machine learning baselines
- multi-view representation learning via β-VAE
- downstream classification on learned latent embeddings

The goal is to evaluate whether multi-view latent representations improve predictive performance over early-fusion baselines.

---

## Repository Scope

This repository contains a cleaned and modularized implementation of the methodology.

Exploratory notebooks used during experimentation are intentionally excluded in order to:
- improve reproducibility
- reduce noise in the codebase
- focus on the core training pipeline

---

## Repository Structure

```text
mvvae-radiomics-repo/
├── config/
│   └── example_config.json
├── scripts/
│   └── run_experiment.py
├── src/
│   └── radiomics_mgmt/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── features.py
│       ├── models.py
│       ├── plots.py
│       └── training.py
├── requirements.txt
└── README.md
```

---

## Methodology

### Task

Predict MGMT promoter methylation status using radiomic features extracted from glioblastoma MRI.

---

### Data Processing

The pipeline assumes three input sources:
1. Radiomic features from T1Gd (necrotic core)
2. Radiomic features from FLAIR (necrotic core)
3. Clinical metadata with MGMT labels

Processing steps:

- align datasets by subject identifier
- filter modality-complete patients with valid labels
- retain numeric radiomic features only
- drop empty columns
- impute missing values using column median
- apply modality-specific normalization using training statistics

---

### Classical Baselines

Early-fusion is applied by concatenating T1Gd and FLAIR features.

#### Baseline Random Forest
- `n_estimators=100`
- `class_weight='balanced'`

#### Tuned Random Forest
Grid search over:
- `n_estimators`: 100, 200, 400
- `max_depth`: None, 10, 20
- `min_samples_split`: 2, 5, 10
- `min_samples_leaf`: 1, 2, 4
- `max_features`: sqrt, log2, None

---

### Multi-View β-VAE

The model learns a joint latent representation from two complementary modalities:

- separate encoder per modality (T1Gd, FLAIR)
- architecture: 128 → 64 → latent (dim=6)
- Gaussian latent space with reparameterization
- separate decoder per modality
- dropout: 0.1
- L2 regularization: 1e-4

Loss function:

- reconstruction loss (T1Gd)
- reconstruction loss (FLAIR)
- KL divergence weighted by β = 0.3

---

### Latent Fusion

After training, the latent means are concatenated:

z_fused = [mu_T1Gd, mu_FLAIR]

Resulting in a 12-dimensional representation.

---

### Classification on Latent Space

A Random Forest classifier is trained on the fused latent space:

- `n_estimators`: 200, 400, 600
- `max_depth`: None, 10, 20
- `min_samples_split`: 2, 5
- `min_samples_leaf`: 1, 2
- `max_features`: sqrt, log2
- `class_weight`: None, balanced

---

## Outputs

The pipeline generates:

- `results.csv`
- `classification_reports.json`
- `vae_history.csv`
- `z_train.npy`
- `z_test.npy`
- `latent_pred_proba.npy`
- `config.json`

---

## How to Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_experiment.py \
  --t1-path data/raw/Radiomic_Features_CaPTk_automaticsegm_T1GD_NC.csv \
  --flair-path data/raw/Radiomic_Features_CaPTk_automaticsegm_FLAIR_NC.csv \
  --clinical-path data/raw/UPENN-GBM_clinical_info_v2.1.csv \
  --output-dir artifacts
```

Or via config:

```bash
python scripts/run_experiment.py --config config/example_config.json
```

---

## Design Considerations

- modality-specific preprocessing to preserve signal characteristics
- separation of representation learning and classification stages
- controlled latent dimensionality for interpretability
- reproducible pipeline with explicit configuration

---

## Limitations

- relies on precomputed radiomics (no raw image pipeline)
- single split evaluation (no cross-validation by default)
- not optimized for clinical deployment

---

## Future Work

- cross-validation and robustness analysis
- integration with raw imaging pipelines (MONAI)
- model calibration and uncertainty estimation
- interpretability analysis in latent space
- deployment-ready packaging

---

## Summary

This repository demonstrates a structured approach to multi-view learning in medical imaging, combining classical ML and deep generative models within a reproducible experimental pipeline.
