# GRF-Net: Gallery-Conditioned Recovery and Reliability-Aware Fusion for Missing-Modality Palmprint–Palm-Vein Recognition

This repository implements **GRF-Net** (Gallery-Conditioned Recovery and Fusion Network) for closed-set palmprint and palm-vein recognition when one query modality is missing at inference. It provides a self-contained pipeline covering modality-specific image preprocessing, deterministic identity-disjoint gallery/probe protocol generation, ArcFace ResNet-18 encoder training and evaluation, Paired-Gallery-Conditioned Feature Recovery (**GCFR**), Conflict-Aware Uncertainty-Calibrated Evidential Fusion (**CUEF**), two-stage GRF-Net training, component ablations, and held-out missing-modality evaluation.

## Contents

1. [Repository Structure](#1-repository-structure)
2. [Environment Setup](#2-environment-setup)
3. [Dataset Preparation](#3-dataset-preparation)
4. [Protocol Generation](#4-protocol-generation)
5. [Training and Evaluation Pipeline](#5-training-and-evaluation-pipeline)
6. [Component Ablations and Sensitivity Hyperparameters](#6-component-ablations-and-sensitivity-hyperparameters)

---

## 1. Repository Structure

```text
pv_missing_modility/
├── README.md
├── requirements.txt
├── train_encoder.py                      # Train palmprint / palm-vein ResNet-18 encoders with ArcFace
├── test_encoder.py                       # Evaluate single-modality encoders on gallery/probe splits
├── train_grf_net.py                      # Train GRF-Net (validation selection & full-split replay)
├── test_grf_net.py                       # Evaluate GRF-Net under PM and VM missing-modality protocols
├── models/
│   ├── __init__.py
│   ├── backbones.py                      # Modality-specific ResNet-18 encoders (256-D global + 256×7×7 spatial)
│   ├── gcfr.py                           # Paired-Gallery-Conditioned Feature Recovery (SA, SE, Coarse Decoder, RR)
│   ├── cuef.py                           # Conflict-Aware Uncertainty-Calibrated Evidential Fusion
│   └── grf_net.py                        # Full GRFNet wrapper, ablation presets, and synthetic smoke test
└── utils/
    ├── __init__.py
    ├── analytic_cca.py                   # Regularized CCA projector for SA initialization
    ├── stable_differentiable_cca.py      # Cholesky DCCA and NR-DCCA losses for Stage 1
    ├── head.py                           # ArcFace classification head for encoder pretraining
    ├── preprocess.py                     # 224×224 grayscale resize, CLAHE, and modality augmentations
    ├── datasets_txt.py                   # Identity-disjoint protocol builder and PyTorch Datasets
    ├── feature_extraction.py             # Paired/single feature loaders and global feature helpers
    ├── grf_net_feature_extraction.py     # Frozen-encoder global + FP16 spatial feature cache
    ├── grf_net_training.py               # Two-stage GRF-Net training loop and multi-objective losses
    ├── evaluation.py                     # Gallery/probe EER, Top-k, and TAR@FAR metrics
    ├── checkpoint.py                     # Frozen ResNet-18 checkpoint loader
    ├── checkpoint_io.py                  # SHA-256 fingerprinting and atomic checkpoint I/O
    ├── runtime.py                        # Seed control, device resolution, LR scheduling, and DataLoader helper
    └── scenarios.py                      # Scenario identifiers (complete, palmprint_missing, palmvein_missing)
```

| Component | Module(s) |
| --- | --- |
| Modality-specific ResNet-18 encoders & ArcFace head | [models/backbones.py](models/backbones.py), [utils/head.py](utils/head.py) |
| Encoder pretraining & single-modality evaluation | [train_encoder.py](train_encoder.py), [test_encoder.py](test_encoder.py) |
| Paired-Gallery-Conditioned Feature Recovery (GCFR) | [models/gcfr.py](models/gcfr.py) |
| Conflict-Aware Uncertainty-Calibrated Evidential Fusion (CUEF) | [models/cuef.py](models/cuef.py) |
| Full GRF-Net architecture, ablation presets & smoke test | [models/grf_net.py](models/grf_net.py) |
| Image preprocessing, CLAHE & modality augmentations | [utils/preprocess.py](utils/preprocess.py) |
| Protocol builder & PyTorch Datasets | [utils/datasets_txt.py](utils/datasets_txt.py) |
| Regularized CCA & Cholesky DCCA / NR-DCCA losses | [utils/analytic_cca.py](utils/analytic_cca.py), [utils/stable_differentiable_cca.py](utils/stable_differentiable_cca.py) |
| GRF-Net training engine & spatial feature cache | [utils/grf_net_training.py](utils/grf_net_training.py), [utils/grf_net_feature_extraction.py](utils/grf_net_feature_extraction.py) |
| Metrics, checkpoint I/O, loaders & runtime helpers | [utils/evaluation.py](utils/evaluation.py), [utils/checkpoint.py](utils/checkpoint.py), [utils/checkpoint_io.py](utils/checkpoint_io.py), [utils/feature_extraction.py](utils/feature_extraction.py), [utils/runtime.py](utils/runtime.py), [utils/scenarios.py](utils/scenarios.py) |
| GRF-Net training & held-out test CLIs | [train_grf_net.py](train_grf_net.py), [test_grf_net.py](test_grf_net.py) |

---

## 2. Environment Setup

Use a 64-bit Conda installation (Python 3.10) on Windows or Linux and run commands from the repository root.

```sh
git clone https://github.com/shockhoney/pv_missing_modility.git
cd pv_missing_modility
conda create -n pvmd python=3.10 pip -y
conda activate pvmd
```

Install a matching PyTorch and Torchvision build (tested with PyTorch 2.7.1 / Torchvision 0.22.1; minimum versions in [requirements.txt](requirements.txt) are `torch>=2.1.0` and `torchvision>=0.16.0`):

```sh
# CUDA 11.8 (NVIDIA GPU with compatible driver)
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```

```sh
# CPU-only
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies and verify the installation with the synthetic forward-pass smoke test and CLI checks:

```sh
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, 'CUDA:', torch.cuda.is_available())"
python -m models.grf_net
python -m utils.datasets_txt --help
python train_encoder.py --help
python test_encoder.py --help
python train_grf_net.py --help
python test_grf_net.py --help
```

> **Note:** `opencv-python` is optional. When it is not installed, [utils/preprocess.py](utils/preprocess.py) automatically uses its built-in pure-NumPy CLAHE implementation.

---

## 3. Dataset Preparation

Datasets are not bundled in this repository and must be obtained from their respective providers under their license terms. Arrange paired palmprint and palm-vein ROI images by palm identity under `data/` using matching relative filenames (an optional `_roi` suffix is stripped when matching pairs). Avoid whitespace in directory or file names because protocol manifests use whitespace-separated fields.

| Dataset | Expected layout under `data/` | Reference |
| --- | --- | --- |
| Tongji (Session 1) | `data/tongji/palm_session1/<palm>/` and `data/tongji/vein_session1/<palm>/` (e.g., `0001/01.bmp`) | [Palmprint release](https://cslinzhang.github.io/ContactlessPalm/), [Palm-vein paper](https://www.mdpi.com/2073-8994/10/4/78) |
| CUMT-HMD | `data/CUMT/palmprint/<palm>/` and `data/CUMT/palmvein/<palm>/` (e.g., `001/001_0.jpg`) | [Dataset paper](https://html.rhhz.net/tis/html/202310002.htm) |
| PolyU Multispectral | `data/PolyU/Green/<palm>/` (palmprint) and `data/PolyU/NIR/<palm>/` (palm vein) (e.g., `0001/1_01_s.jpg`) | [PolyU documentation](https://archive.ph/3ka1f) |

Only **Tongji Session 1** is used (`600` palm identities, `10` paired samples per identity). For flat official five-digit Tongji ROI filenames, group every consecutive block of ten images into a four-digit palm directory (`00001.bmp` -> `0001/01.bmp`, `00010.bmp` -> `0001/10.bmp`, `00011.bmp` -> `0002/01.bmp`) identically for both modalities.

### ImageNet-1K V1 backbone weights (for palm-vein encoder pretraining)

By default, `train_encoder.py --modality vein` initializes its ResNet-18 backbone from a local weight file at `pretrained/resnet18_imagenet1k_v1.pth` (`--vein_pretrained`). If you do not already have this file locally, export the standard Torchvision ImageNet-1K V1 checkpoint once before training the vein encoder:

```sh
python -c "import os, torch; from torchvision.models import ResNet18_Weights; os.makedirs('pretrained', exist_ok=True); torch.save(ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True), 'pretrained/resnet18_imagenet1k_v1.pth')"
```

---

## 4. Protocol Generation

Run [utils/datasets_txt.py](utils/datasets_txt.py) to generate deterministic identity-disjoint closed-set gallery/probe manifests under `data_txt/<dataset>/` (split seed `2026`):

```sh
# Generate manifests for Tongji Session 1, CUMT-HMD, and PolyU
python -m utils.datasets_txt --dataset all --seed 2026

# Generate only Tongji Session 1 manifests and manifest.json
python -m utils.datasets_txt --dataset tongji --seed 2026
```

Pass `--root_dir` or `--output_dir` to override default input or output paths. Each manifest row contains six whitespace-separated fields:

```text
palm_path vein_path label palm_exists vein_exists split
```

Missing modalities are encoded with `NA` and presence flag `0` under `palmprint_missing` (palm vein observed) and `palmvein_missing` (palmprint observed), alongside `complete`, `train`, and `gallery` entries.

| Dataset | Identities (Total) | Train / Test Identities | Gallery / Probe Pairs per Test ID | Generated Files under `data_txt/<dataset>/` |
| --- | ---: | --- | :---: | --- |
| Tongji (Session 1) | 600 | 480 (`432` train + `48` val) / 120 | 8 / 2 | `ssfd_train_full.txt`, `ssfd_trainval_full.txt`, `ssfd_val_gallery_full.txt`, `ssfd_val_protocol.txt`, `ssfd_gallery_full.txt`, `ssfd_test_protocol.txt`, `{train,val,test}_identities.txt`, `manifest.json` |
| CUMT-HMD | 290 | 232 / 58 | 8 / 2 | `ssfd_train_full.txt`, `ssfd_gallery_full.txt`, `ssfd_test_protocol.txt` |
| PolyU (Green / NIR) | 500 | 400 / 100 | 10 / 2 | `ssfd_train_full.txt`, `ssfd_gallery_full.txt`, `ssfd_test_protocol.txt` |

- Held-out test identities are strictly disjoint from training/validation identities (exact `80% / 20%` split).
- Gallery and probe samples within each test identity are disjoint; identical probe pairs are evaluated under both `palmprint_missing` (PM) and `palmvein_missing` (VM).
- For Tongji Session 1, `manifest.json` records SHA-256 digests verified automatically by `validate_tongji_session1_protocol`. For CUMT-HMD and PolyU, validation splits can be provided via `--val_gallery_list` and `--val_protocol_list` when running validation-based epoch selection.

---

## 5. Training and Evaluation Pipeline

### Method Overview

GRF-Net operates on frozen modality-specific [ResNet-18 encoders](models/backbones.py) (`256`-D global embedding `f_a` + `256 × 7 × 7` spatial feature map `X_a`; the palm-vein branch includes an `SEBlock` after stage 4). On top of these frozen features, [GRFNet](models/grf_net.py) combines:

- **GCFR** ([models/gcfr.py](models/gcfr.py), `PairedGalleryConditionedRecovery`):
  1. *Shared Identity Alignment (SA)*: fits a regularized linear CCA projection ([utils/analytic_cca.py](utils/analytic_cca.py)) on paired training embeddings and adds a zero-initialized residual MLP to output `192`-D L2-normalized shared representations `s_a`.
  2. *Structure-Conditioned Coarse Feature Recovery (SE + `D_c`)*: encodes `X_a` with multi-scale depthwise convolutions (`1×1`, `3×3` with dilations `1` and `2`), shared-conditioned common-component suppression, four-directional selective state-space scanning (`ConditionedSelectiveScan2D`), and role-attention aggregation (`4` queries, dimension `128`), then decodes coarse target features `f_t^c` and log-variances `l_t^c` conditioned on full-gallery posterior priors (`τ = 0.05`).
  3. *Candidate-Prior-Guided Residual Refinement (RR / `D_ref`)*: attends to the Top-`K` (`K = 5`) gallery candidates to predict a bounded residual update (`α = α_max · σ(r_α)`, `α_max = 0.25`) and log-variance refinement.
- **CUEF** ([models/cuef.py](models/cuef.py), `ConflictAwareUncertaintyEvidentialFusion`): performs per-query cohort standardization with learnable direction-branch scales `κ_{d,b} ∈ [0.25, 4.0]`, extracts `9` evidence statistics and KL consensus conflict per branch, models branch interactions via a 1-layer Transformer encoder (`4` heads, dimension `64`), penalizes reliability by predicted/external uncertainty and conflict, and fuses branches with bounded recovery weight `w_rec ∈ [0.15, 0.75]` and observed-branch floor `δ = 0.02`.

All images are preprocessed by [utils/preprocess.py](utils/preprocess.py): resized to `224 × 224`, converted to 3-channel grayscale, and ImageNet-normalized. Palm-vein images apply CLAHE (`clip_limit=2.0`, `tile_grid_size=(8, 8)`). Training adds mild random affine and intensity/color jitter; validation and testing disable stochastic augmentations.

### 5.1 Train and Evaluate Frozen Modality Encoders

Train independent palmprint and palm-vein ResNet-18 encoders with [train_encoder.py](train_encoder.py) (ArcFace head from [utils/head.py](utils/head.py), SGD with momentum `0.9`, cosine annealing, locked to `--seed 42`):

| Modality | Init & Backbone | Default Schedule (`train_encoder.py`) | Checkpoint Selection |
| --- | --- | --- | --- |
| `palm` | Random init, ResNet-18 | 200 epochs, `lr=1e-2`, `wd=1e-4`, `batch_size=16`, ArcFace `s=32, m=0.25` | Maximizes `Top-1 + TAR@1e-3 + TAR@1e-4 - EER` on validation split -> `palm_best.pth` |
| `vein` | ImageNet-1K V1 (`--vein_pretrained`), ResNet-18 + `SEBlock` | 100 epochs, `lr=1e-3`, `backbone_lr=3e-4`, `wd=5e-4`, `warmup=5`, `label_smoothing=0.05`, ArcFace `s=32, m=0.15` | Same validation selection score -> `vein_best.pth` |

Example on Tongji Session 1:

```sh
# 1. Train palmprint encoder
python train_encoder.py \
  --modality palm \
  --train_list data_txt/tongji/ssfd_train_full.txt \
  --val_gallery_list data_txt/tongji/ssfd_val_gallery_full.txt \
  --val_protocol_list data_txt/tongji/ssfd_val_protocol.txt \
  --save_dir outputs/encoders \
  --seed 42

# 2. Train palm-vein encoder (requires pretrained/resnet18_imagenet1k_v1.pth)
python train_encoder.py \
  --modality vein \
  --vein_pretrained pretrained/resnet18_imagenet1k_v1.pth \
  --train_list data_txt/tongji/ssfd_train_full.txt \
  --val_gallery_list data_txt/tongji/ssfd_val_gallery_full.txt \
  --val_protocol_list data_txt/tongji/ssfd_val_protocol.txt \
  --save_dir outputs/encoders \
  --seed 42
```

Evaluate either single-modality encoder on the held-out test gallery/probe split with [test_encoder.py](test_encoder.py):

```sh
python test_encoder.py \
  --modality palm \
  --ckpt outputs/encoders/palm_best.pth \
  --gallery_list data_txt/tongji/ssfd_gallery_full.txt \
  --protocol_list data_txt/tongji/ssfd_test_protocol.txt

python test_encoder.py \
  --modality vein \
  --ckpt outputs/encoders/vein_best.pth \
  --gallery_list data_txt/tongji/ssfd_gallery_full.txt \
  --protocol_list data_txt/tongji/ssfd_test_protocol.txt
```

### 5.2 Train GRF-Net

[train_grf_net.py](train_grf_net.py) executes two-stage optimization ([utils/grf_net_training.py](utils/grf_net_training.py)) on cached frozen-encoder embeddings and FP16 spatial maps ([utils/grf_net_feature_extraction.py](utils/grf_net_feature_extraction.py)):

| Stage | Trainable Modules & Objectives | Schedule & Selection |
| --- | --- | --- |
| Stage 1 (Shared alignment) | SA residual projections and identity proxies (`--shared_stage_epochs 2`); supervised contrastive, proxy CE, paired cosine, [Cholesky DCCA / NR-DCCA](utils/stable_differentiable_cca.py), and CCA anchor losses. | AdamW (`lr=3e-4`, `wd=1e-4`, cosine decay to `1e-5`), identity-balanced batches (`32` identities × `2` samples). |
| Stage 2 (Recovery & fusion) | Freeze SA; optimize SE, `D_c`, `D_ref`, cycle heads, and CUEF with episodic gallery/query splits (`0.5`), retrieval dropout (`0.10`), and candidate dropout (`0.20`). Losses: heteroscedastic reconstruction, specific metric, orthogonality, cycle, identity, hard-margin ranking, CUEF margin-target calibration, and low-FAR pAUC. | Runs to `--epochs 30`; selects the epoch minimizing mean validation EER across PM and VM directions. |
| Full-split replay (`--fixed_full_train`) | Reinitializes GRF-Net from scratch and trains on combined train + validation identities for the `best_epoch` recorded in `--selection_ckpt`. | Atomically saves `best.pth` with weights, config, history, and SHA-256 fingerprints. |

Example on Tongji Session 1:

```sh
# 1. Identity-disjoint validation selection
python train_grf_net.py \
  --train_list data_txt/tongji/ssfd_train_full.txt \
  --val_gallery_list data_txt/tongji/ssfd_val_gallery_full.txt \
  --val_protocol_list data_txt/tongji/ssfd_val_protocol.txt \
  --palm_ckpt outputs/encoders/palm_best.pth \
  --vein_ckpt outputs/encoders/vein_best.pth \
  --save_dir outputs/grf_net/checkpoints/tongji/seed_42/full_validation \
  --cache_dir outputs/grf_net/cache/tongji_validation \
  --ablation full \
  --epochs 30 \
  --seed 42

# 2. Full-split replay for the selected epoch count
python train_grf_net.py \
  --fixed_full_train \
  --selection_ckpt outputs/grf_net/checkpoints/tongji/seed_42/full_validation/best.pth \
  --train_list data_txt/tongji/ssfd_trainval_full.txt \
  --palm_ckpt outputs/encoders/palm_best.pth \
  --vein_ckpt outputs/encoders/vein_best.pth \
  --save_dir outputs/grf_net/checkpoints/tongji/seed_42/full \
  --cache_dir outputs/grf_net/cache/tongji_full \
  --ablation full \
  --seed 42
```

To train on CUMT-HMD or PolyU, substitute the corresponding manifest lists, encoder checkpoints, and output/cache directories. Pass `--force_recache` to regenerate cached frozen features.

### 5.3 Evaluate on the Held-Out Test Protocol

Evaluate a trained GRF-Net checkpoint under both `palmprint_missing` and `palmvein_missing` directions with [test_grf_net.py](test_grf_net.py):

```sh
python test_grf_net.py \
  --ckpt outputs/grf_net/checkpoints/tongji/seed_42/full/best.pth \
  --gallery_list data_txt/tongji/ssfd_gallery_full.txt \
  --protocol_list data_txt/tongji/ssfd_test_protocol.txt \
  --palm_ckpt outputs/encoders/palm_best.pth \
  --vein_ckpt outputs/encoders/vein_best.pth \
  --output outputs/grf_net/results/tongji/seed_42/full.json
```

[test_grf_net.py](test_grf_net.py) verifies that `--palm_ckpt` and `--vein_ckpt` match the SHA-256 fingerprints stored in `--ckpt`, builds L2-normalized per-identity paired gallery memory, and evaluates all probes via [utils/evaluation.py](utils/evaluation.py). For each direction, it prints and exports EER, Top-1 / Top-5 accuracy, and TAR@FAR=`1e-3` / `1e-4` for:

- individual score branches (`available`, `shared_same`, `shared_cross`, `recovered`),
- 3-branch retrieval fusion without recovery (`fusion without recovery`), and
- 4-branch final CUEF decision fusion (`fusion with recovery`),

along with posterior confidence/entropy, recovery weight distributions, calibration scales, branch uncertainty/conflict, and GCFR refinement/orthogonality diagnostics. On CUMT-HMD (`6,612` impostor scores per direction), the smallest positive empirical FAR is `1.5124e-4`, so TAR@FAR=`1e-4` reports the empirical `FAR = 0` operating point. For CPU evaluation, add `--device cpu --num_workers 0`.

---

## 6. Component Ablations and Sensitivity Hyperparameters

All component ablations are built directly into [models/grf_net.py](models/grf_net.py) (`ABLATION_PRESETS`) and selectable via `--ablation` in [train_grf_net.py](train_grf_net.py):

| `--ablation` preset | SA | SE | RR | Calibration | Conflict | Uncertainty |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `without_sa` | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `without_se` | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ |
| `without_rr` | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ |
| `without_se_rr` | ✓ | ✗ | ✗ | ✓ | ✓ | ✓ |
| `without_calibration` | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |
| `without_conflict` | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `without_uncertainty` | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| `full` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

Example ablation run (`without_rr`):

```sh
python train_grf_net.py \
  --train_list data_txt/tongji/ssfd_train_full.txt \
  --val_gallery_list data_txt/tongji/ssfd_val_gallery_full.txt \
  --val_protocol_list data_txt/tongji/ssfd_val_protocol.txt \
  --palm_ckpt outputs/encoders/palm_best.pth \
  --vein_ckpt outputs/encoders/vein_best.pth \
  --save_dir outputs/grf_net/checkpoints/tongji/seed_42/without_rr_validation \
  --cache_dir outputs/grf_net/cache/tongji_validation \
  --ablation without_rr \
  --epochs 30 \
  --seed 42
```

Key recovery and fusion sensitivity hyperparameters exposed on [train_grf_net.py](train_grf_net.py):

- `--topk_candidates`: Top-`K` gallery candidate count in `D_ref` (default `5`; sensitivity values: `3`, `5`, `8`).
- `--max_refinement`: upper bound `α_max` on candidate residual scaling (default `0.25`; sensitivity values: `0.10`, `0.25`, `0.50`).
- `--max_recovery_weight`: upper bound `w_max` on CUEF recovery-branch weight (default `0.75`; sensitivity values: `0.55`, `0.75`, `0.95`).
