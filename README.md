# Gallery-Conditioned Recovery and Reliability-Aware Fusion for Missing-Modality Palmprint–Palm-Vein Recognition

This repository implements **GRF-Net** (Gallery-Conditioned Recovery and Fusion Network) for closed-set palmprint and palm-vein recognition when one query modality is missing at inference. It includes modality-specific preprocessing, deterministic identity-disjoint gallery/probe protocol generation, frozen ResNet-18 feature encoders, Paired-Gallery-Conditioned Feature Recovery (GCFR), Conflict-Aware Uncertainty-Calibrated Evidential Fusion (CUEF), two-stage training, component ablations, and held-out missing-modality evaluation.

## 1. Set up a clean environment

Clone the repository and run the commands below from its root. Use a 64-bit Conda installation on Windows or Linux. On Windows, run the commands in Anaconda Prompt or a Conda-initialized PowerShell.

```sh
git clone https://github.com/shockhoney/pv_missing_modility.git
cd pv_missing_modility
conda create -n pvmd python=3.10 pip -y
conda activate pvmd
```

Install one of the following matching PyTorch and Torchvision builds.

```sh
# CUDA 11.8, for an NVIDIA GPU with a compatible driver
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
```

```sh
# CPU
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

Then install the project dependencies and check the environment.

```sh
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, 'CUDA:', torch.cuda.is_available())"
python -m models.grf_net
python train_grf_net.py --help
python test_grf_net.py --help
```

`opencv-python` is optional; when absent, [utils/preprocess.py](utils/preprocess.py) uses its built-in NumPy CLAHE fallback. For details on wheel and driver compatibility, see the [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/#v271).

## 2. Prepare the input images

Obtain the datasets from their providers and follow their access terms. The pipeline expects paired regions of interest (ROIs) arranged by palm identity as shown below. Use matching relative filenames (ignoring an optional `_roi` suffix) for paired palmprint and palm-vein samples. Keep image names and directories free of spaces because the protocol manifests use whitespace-separated fields.

| Dataset | Expected layout under `data/` | Reference source |
| --- | --- | --- |
| Tongji (Session 1) | `tongji/palm_session1/<palm>/` and `tongji/vein_session1/<palm>/`, for example `0001/01.bmp` under both roots | [Palmprint release](https://cslinzhang.github.io/ContactlessPalm/) and [palm-vein dataset paper](https://www.mdpi.com/2073-8994/10/4/78) |
| CUMT-HMD | `CUMT/palmprint/<palm>/` and `CUMT/palmvein/<palm>/`, for example `001/001_0.jpg` | [Dataset paper and access link](https://html.rhhz.net/tis/html/202310002.htm) |
| PolyU Multispectral | `PolyU/Green/<palm>/` for palmprint and `PolyU/NIR/<palm>/` for palm vein, preserving the ROI filenames such as `0001/1_01_s.jpg` | [PolyU release documentation](https://archive.ph/3ka1f) |

Only Tongji Session 1 is used (600 palm identities, 10 paired samples per identity). For flat Tongji ROI files that follow the official five-digit image numbering, group each block of ten images into a four-digit palm directory: `00001.bmp` becomes `0001/01.bmp`, `00010.bmp` becomes `0001/10.bmp`, and `00011.bmp` becomes `0002/01.bmp`, using the same numbering for both modalities.

## 3. Generate and verify the dataset splits

Run [utils/datasets_txt.py](utils/datasets_txt.py) to create the identity-disjoint closed-set manifests with split seed `2026`.

```sh
# Generate protocols for Tongji, CUMT-HMD, and PolyU
python -m utils.datasets_txt --dataset all --seed 2026

# Generate only the Tongji Session 1 protocol and manifest.json
python -m utils.datasets_txt --dataset tongji --seed 2026
```

By default, manifests are written under `data_txt/<dataset>/`. Pass `--root_dir` or `--output_dir` to override input or output paths. Each manifest row uses six whitespace-separated fields:

```text
palm_path vein_path label palm_exists vein_exists split
```

Missing modalities are encoded with `NA` and a `0` presence flag under `palmprint_missing` (palm vein available) and `palmvein_missing` (palmprint available), alongside `complete`, `train`, and `gallery` rows.

The identity split uses an exact 80% / 20% identity-disjoint partition with seed `2026`. Held-out test identities never overlap with training or validation identities. Within each held-out identity, gallery and probe samples are disjoint, with complete paired samples enrolled in the gallery and identical probe pairs evaluated under both missing-modality directions. For CUMT-HMD and PolyU, the two probe samples per identity are drawn from separate acquisition groups. For Tongji Session 1, the 480 training identities are additionally partitioned into 432 training and 48 validation identities, and `data_txt/tongji/manifest.json` records SHA-256 digests verified by `validate_tongji_session1_protocol`.

| Dataset | Total palm identities | Train / test identities | Gallery / probe pairs per test identity | Main manifest directory |
| --- | --- | --- | --- | --- |
| Tongji (Session 1) | 600 | 480 (432 train + 48 val) / 120 | 8 / 2 | `data_txt/tongji/` |
| CUMT-HMD | 290 | 232 / 58 | 8 / 2 | `data_txt/cumt/` |
| PolyU (Green / NIR) | 500 | 400 / 100 | 10 / 2 | `data_txt/polyu/` |

## 4. Model architecture and training settings

GRF-Net operates on frozen modality-specific [ResNet-18 encoders](models/backbones.py) that output a 256-dimensional global feature `f_a` and a `256 × 7 × 7` spatial feature map `X_a` for each observed modality. On top of these frozen encoders, [GRFNet](models/grf_net.py) combines two modules:

- [GCFR](models/gcfr.py) (`PairedGalleryConditionedRecovery`):
  1. **Shared Identity Alignment (SA)**: initializes a linear base projection from paired training embeddings via [regularized CCA](utils/analytic_cca.py), adds a zero-initialized residual network to produce a 192-dimensional L2-normalized shared representation `s_a`, and computes three observed-branch cosine scores against paired gallery memory.
  2. **Structure-Conditioned Coarse Feature Recovery (SE + `D_c`)**: encodes `X_a` with multi-scale depthwise convolutions (`1×1` and dilated `3×3`, `d ∈ {1, 2}`), shared-conditioned common-component suppression, four-directional selective state-space scanning (`ConditionedSelectiveScan2D`), and role-attention aggregation (`4` role queries, dimension `128`) into structure tokens `H_a` and specific representation `q_a`; decodes coarse target feature `f_t^c` and log-variance `l_t^c` from `H_a`, `s_a`, and full-posterior-weighted gallery priors (`τ = 0.05`).
  3. **Candidate-Prior-Guided Residual Refinement (RR / `D_ref`)**: retrieves the Top-`K` (`K = 5`) gallery identity templates and predicts a bounded residual update (`α = α_max · σ(r_α)`, `α_max = 0.25`) and log-variance correction via two-level cross-attention.
- [CUEF](models/cuef.py) (`ConflictAwareUncertaintyEvidentialFusion`): performs per-query cohort standardization with learnable direction-branch scales `κ_{d,b} ∈ [0.25, 4]`, extracts 9 evidence statistics per branch, models inter-branch consensus conflict through a 1-layer Transformer encoder (`4` heads, dimension `64`), penalizes reliability by predicted/external uncertainty and KL conflict, and fuses scores with bounded recovery weight `w_rec ∈ [0.15, 0.75]` and observed-branch floor `δ = 0.02`. CUEF is used for both 3-branch identity-prior retrieval and 4-branch final recognition.

| Stage | Optimization and batch configuration | Validation and checkpoint selection |
| --- | --- | --- |
| Frozen modality encoders | Two independent ResNet-18 encoders (256-D global + `256×7×7` spatial), trained with ArcFace and frozen during GRF-Net optimization. | Saved per dataset under `outputs/encoders/` and bound via SHA-256 fingerprints. |
| GRF-Net Stage 1 (Shared alignment) | Optimize SA residual projections and identity proxies (`--shared_stage_epochs 2`). Supervised contrastive, proxy cross-entropy, paired cosine alignment, [Cholesky DCCA / NR-DCCA](utils/stable_differentiable_cca.py), and CCA anchor losses. | Proceeds into Stage 2 under the same AdamW cosine schedule (`lr=3e-4`, `wd=1e-4`, identity-balanced batches of 32 identities × 2 samples). |
| GRF-Net Stage 2 (GCFR recovery & CUEF fusion) | Freeze SA; optimize SE, `D_c`, `D_ref`, cycle heads, and CUEF for up to 30 epochs. Episodic gallery/query splits with retrieval dropout (`0.10`) and candidate dropout (`0.20`). Heteroscedastic reconstruction, specific cosine, orthogonality, cycle, identity, hard-margin ranking, CUEF margin-target calibration, and low-FAR pAUC losses. | Evaluate on identity-disjoint validation gallery/probe splits each epoch; select the epoch minimizing mean EER across PM and VM directions. |
| Full-split replay | Reinitialize GRF-Net from scratch (`--fixed_full_train`) and train on the combined training + validation identities for the selected epoch count. | Save final `best.pth` with encoder/protocol fingerprints for one-shot held-out testing. |

Inputs are processed by [utils/preprocess.py](utils/preprocess.py): all images are resized to `224 × 224`, converted to three-channel grayscale, and normalized with ImageNet mean and standard deviation. Palmprint training applies mild random affine and brightness/contrast jitter; palm-vein preprocessing applies CLAHE (`clip_limit=2.0`, `tile_grid_size=(8, 8)`), with intensity jitter and random affine added during training. Validation and test evaluation disable all stochastic augmentations.

### Train GRF-Net

Supply the frozen palmprint and palm-vein encoder checkpoints (`--palm_ckpt` and `--vein_ckpt`) and protocol manifests. The example below runs Tongji validation-based epoch selection followed by full-split retraining with model seed `42`.

```sh
# 1. Identity-disjoint validation selection
python train_grf_net.py \
  --train_list data_txt/tongji/ssfd_train_full.txt \
  --val_gallery_list data_txt/tongji/ssfd_val_gallery_full.txt \
  --val_protocol_list data_txt/tongji/ssfd_val_protocol.txt \
  --palm_ckpt outputs/encoders/palm_best.pth \
  --vein_ckpt outputs/encoders/vein_best.pth \
  --save_dir outputs/grf_net/ablations/checkpoints/tongji/seed_42/full_validation \
  --cache_dir outputs/grf_net/cache/tongji_validation \
  --ablation full \
  --epochs 30 \
  --seed 42
```

```sh
# 2. Full-split retraining for the selected epoch count
python train_grf_net.py \
  --fixed_full_train \
  --selection_ckpt outputs/grf_net/ablations/checkpoints/tongji/seed_42/full_validation/best.pth \
  --train_list data_txt/tongji/ssfd_trainval_full.txt \
  --palm_ckpt outputs/encoders/palm_best.pth \
  --vein_ckpt outputs/encoders/vein_best.pth \
  --save_dir outputs/grf_net/ablations/checkpoints/tongji/seed_42/full \
  --cache_dir outputs/grf_net/cache/tongji_full \
  --ablation full \
  --seed 42
```

[train_grf_net.py](train_grf_net.py) caches fingerprinted frozen-encoder embeddings and FP16 spatial maps under `--cache_dir` via [utils/grf_net_feature_extraction.py](utils/grf_net_feature_extraction.py), and atomically writes `best.pth` to `--save_dir` with model weights, hyperparameters, `best_epoch`, training history, and SHA-256 fingerprints. To train on CUMT-HMD or PolyU, substitute the corresponding manifest paths, encoder checkpoints, and output/cache directories.

## 5. Evaluate the held-out test set

Evaluate a trained GRF-Net checkpoint under both missing-modality directions (`palmprint_missing` and `palmvein_missing`) with [test_grf_net.py](test_grf_net.py).

```sh
python test_grf_net.py \
  --ckpt outputs/grf_net/ablations/checkpoints/tongji/seed_42/full/best.pth \
  --gallery_list data_txt/tongji/ssfd_gallery_full.txt \
  --protocol_list data_txt/tongji/ssfd_test_protocol.txt \
  --palm_ckpt outputs/encoders/palm_best.pth \
  --vein_ckpt outputs/encoders/vein_best.pth \
  --output outputs/grf_net/ablations/results/tongji/seed_42/full.json
```

[test_grf_net.py](test_grf_net.py) verifies that the provided encoder checkpoints match the SHA-256 fingerprints recorded during training, constructs L2-normalized per-identity paired gallery templates, and evaluates every probe against all enrolled identities using [utils/evaluation.py](utils/evaluation.py). For each missing direction, it prints and exports EER, Top-1 / Top-5 identification accuracy, and TAR at FAR=`1e-3` and `1e-4` for:

- each individual score branch (`available`, `shared_same`, `shared_cross`, `recovered`),
- 3-branch retrieval fusion without recovery (`fusion without recovery`), and
- 4-branch final CUEF decision fusion (`fusion with recovery`),

together with posterior confidence/entropy, recovery weight distributions, calibration scales, branch uncertainty, conflict statistics, and GCFR refinement/orthogonality diagnostics. On CUMT-HMD (6,612 impostor scores per direction), the smallest positive empirical FAR is `1.5124e-4`, so TAR@FAR=`1e-4` is evaluated at the empirical `FAR = 0` operating point. Pass `--device cpu --num_workers 0` for local CPU evaluation.

## 6. Component ablations and parameter sensitivity

All component ablations reported in the paper can be reproduced by passing `--ablation` to [train_grf_net.py](train_grf_net.py) (or `GRFNet(ablation=...)` in [models/grf_net.py](models/grf_net.py)):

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
  --save_dir outputs/grf_net/ablations/checkpoints/tongji/seed_42/without_rr_validation \
  --cache_dir outputs/grf_net/cache/tongji_validation \
  --ablation without_rr \
  --epochs 30 \
  --seed 42
```

Key recovery and fusion sensitivity hyperparameters are exposed directly on the training CLI:

- `--topk_candidates`: candidate count `K` in `D_ref` (default `5`; sensitivity range `3`, `5`, `8`).
- `--max_refinement`: upper bound `α_max` on candidate residual scaling (default `0.25`; sensitivity range `0.10`, `0.25`, `0.50`).
- `--max_recovery_weight`: upper bound `w_max` on CUEF recovery-branch weight (default `0.75`; sensitivity range `0.55`, `0.75`, `0.95`).

### Repository layout

| Purpose | Path |
| --- | --- |
| Modality-specific ResNet-18 encoders | [models/backbones.py](models/backbones.py) |
| Paired-Gallery-Conditioned Feature Recovery (GCFR) | [models/gcfr.py](models/gcfr.py) |
| Conflict-Aware Uncertainty-Calibrated Evidential Fusion (CUEF) | [models/cuef.py](models/cuef.py) |
| Full GRF-Net model, ablation presets, and synthetic smoke test | [models/grf_net.py](models/grf_net.py) |
| Image preprocessing, CLAHE, and modality augmentations | [utils/preprocess.py](utils/preprocess.py) |
| Closed-set protocol builder and PyTorch Datasets | [utils/datasets_txt.py](utils/datasets_txt.py) |
| Regularized CCA initializer and Cholesky DCCA / NR-DCCA losses | [utils/analytic_cca.py](utils/analytic_cca.py), [utils/stable_differentiable_cca.py](utils/stable_differentiable_cca.py) |
| Two-stage GRF-Net training engine and frozen spatial feature cache | [utils/grf_net_training.py](utils/grf_net_training.py), [utils/grf_net_feature_extraction.py](utils/grf_net_feature_extraction.py) |
| Biometric evaluation metrics, encoder loader, and runtime helpers | [utils/evaluation.py](utils/evaluation.py), [utils/checkpoint.py](utils/checkpoint.py), [utils/checkpoint_io.py](utils/checkpoint_io.py), [utils/feature_extraction.py](utils/feature_extraction.py), [utils/runtime.py](utils/runtime.py), [utils/scenarios.py](utils/scenarios.py) |
| GRF-Net training and held-out test entry points | [train_grf_net.py](train_grf_net.py), [test_grf_net.py](test_grf_net.py) |
