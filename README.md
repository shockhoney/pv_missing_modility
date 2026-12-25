# GRF-Net: Gallery-Conditioned Recovery and Reliability-Aware Fusion for Missing-Modality Palmprint–Palm-Vein Recognition

[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Task](https://img.shields.io/badge/Task-Missing--Modality%20Biometrics-0A7E8C.svg)](#overview)

Official architecture and preprocessing implementation for **"Gallery-Conditioned Recovery and Reliability-Aware Fusion for Missing-Modality Palmprint–Palm-Vein Recognition"**.

**Authors:** Jin Gan<sup>1</sup>, Huikai Shao<sup>2,3</sup>, Dexing Zhong<sup>2\*</sup>, Shengjun Xu<sup>1,4\*</sup>  
<sup>1</sup>School of Information and Control Engineering, Xi'an University of Architecture and Technology, Xi'an, China  
<sup>2</sup>School of Automation Science and Engineering, Xi'an Jiaotong University, Xi'an, China  
<sup>3</sup>Sichuan Digital Economy Industry Development Research Institute, Chengdu, China  
<sup>4</sup>Xi'an Key Laboratory of Intelligent Technology for Building Manufacturing, Xi'an, China  
<sup>\*</sup>Corresponding authors: `bell@xjtu.edu.cn`, `duplin@sina.com`

---

## Overview

Palmprint and palm-vein biometrics provide complementary surface-texture and subcutaneous vascular cues, yet real-world acquisition systems frequently encounter missing modalities due to sensor failure, illumination variation, low vascular contrast, or pose deviation.

**GRF-Net** (*Gallery-Conditioned Recovery and Fusion Network*) addresses closed-set missing-modality palmprint–palm-vein recognition by exploiting the paired templates already enrolled in the gallery while explicitly regulating inferred evidence reliability:

- **GCFR (Paired-Gallery-Conditioned Feature Recovery)** (`models/gcfr.py`):
  1. **Shared Identity Alignment & Identity-Prior Estimation (SA)**: Maps frozen global features $f_a \in \mathbb{R}^{256}$ via a regularized CCA-initialized projection and a zero-initialized residual network into a 192-D shared identity space $s_a$, matches against paired gallery templates across three observed branches, and obtains a full gallery identity posterior $p$ via CUEF retrieval fusion.
  2. **Structure-Conditioned Coarse Feature Recovery (SE + $D_c$)**: Extracts modality-specific structure tokens $H_a$ and representation $q_a \in \mathbb{R}^{128}$ from spatial maps $X_a \in \mathbb{R}^{256 \times 7 \times 7}$ through multi-scale depthwise convolutions, shared-component suppression, four-directional conditioned selective state-space scanning (4-way SSM), and role-attention aggregation; combines $H_a$ with full-posterior-weighted gallery priors $(\tilde{f}_t, \tilde{q}_t)$ in a Transformer coarse decoder $D_c$.
  3. **Candidate-Prior-Guided Residual Refinement (RR / $D_{\text{ref}}$)**: Retrieves the Top-$K$ ($K=5$) gallery identity templates and predicts bounded feature residuals ($\alpha = \alpha_{\max}\sigma(r_\alpha)$, $\alpha_{\max}=0.25$) and log-variance updates via two-level cross-attention.
- **CUEF (Conflict-Aware Uncertainty-Calibrated Evidential Fusion)** (`models/cuef.py`):
  - Standardizes per-query branch scores over enrolled identities with learnable direction-branch calibration factors $\kappa_{d,b} \in [0.25, 4]$.
  - Summarizes each score branch into a 9-D evidence descriptor, models inter-branch consensus conflict via a single-layer Transformer encoder, and penalizes reliability by both learned/external uncertainty and KL conflict.
  - Produces bounded sample-adaptive fusion weights ($w_{\text{rec}} \in [0.15, 0.75]$, observed branch floor $\delta = 0.02$) for both 3-branch identity-prior retrieval and 4-branch final recognition.

```mermaid
flowchart LR
    X["Observed Query Image x_a"] --> E["Frozen ResNet-18 Encoder"]
    E --> F["Global Feature f_a (256-D)"]
    E --> S["Spatial Map X_a (256x7x7)"]
    F --> SA["GCFR: Shared Alignment (SA)"]
    SA --> CUEF1["CUEF (3-Branch Retrieval)"]
    G[("Paired Gallery Memory")] --> CUEF1
    CUEF1 --> P["Identity Posterior p"]
    S --> SE["GCFR: Structure Encoding (SE / 4-Way SSM)"]
    SA --> SE
    P --> DC["GCFR: Coarse Decoder D_c"]
    G --> DC
    SE --> DC
    DC --> RR["GCFR: Top-K Residual Refiner D_ref (RR)"]
    P --> RR
    G --> RR
    RR --> REC["Recovered Feature f_hat_t + Variance sigma^2"]
    REC --> CUEF2["CUEF (4-Branch Evidential Fusion)"]
    F --> CUEF2
    SA --> CUEF2
    G --> CUEF2
    CUEF2 --> OUT["Final Recognition Score r_fused(y)"]
```

---

## Repository Structure

This public repository provides the **model architecture**, **image preprocessing**, and **closed-set protocol construction** code corresponding to the paper:

```text
pv_missing_modility/
├── models/
│   ├── __init__.py          # Public model exports
│   ├── backbones.py         # Modality-specific ResNet-18 encoders (256-D global + 256x7x7 spatial)
│   ├── gcfr.py              # GCFR: SA, SE (4-way SSM + role attention), Coarse Decoder D_c, Top-K Refiner D_ref
│   ├── cuef.py              # CUEF: Score calibration, conflict Transformer, uncertainty-aware evidential fusion
│   └── grf_net.py           # GRF-Net: End-to-end GCFR + CUEF network, Table 4 ablation presets, smoke test
├── utils/
│   ├── __init__.py          # Public utility exports
│   ├── preprocess.py        # 224x224 grayscale preprocessing, CLAHE, vein intensity jitter, affine transforms
│   ├── datasets_txt.py      # Identity-disjoint closed-set gallery/probe protocol builder and PyTorch Datasets
│   ├── scenarios.py         # Modality scenario constants (complete, palmprint_missing, palmvein_missing)
│   ├── analytic_cca.py      # Regularized CCA projector for GCFR Eq. (1) base initialization
│   └── checkpoint_io.py     # Safe checkpoint loading and SHA-256 helpers
├── requirements.txt         # Python dependencies
├── .gitignore
└── README.md
```

---

## Installation

The experiments in the paper were conducted with **Python 3.10+** and **PyTorch 2.7.1** (CUDA 11.8) on a single NVIDIA GeForce RTX 4090 GPU.

```bash
git clone https://github.com/shockhoney/pv_missing_modility.git
cd pv_missing_modility

# Create environment (optional)
conda create -n grfnet python=3.10 -y
conda activate grfnet

# Install PyTorch (CUDA 11.8 build used in the paper; adjust for your CUDA/CPU platform)
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
pip install -r requirements.txt
```

> **Note:** `opencv-python` is optional. If installed, `utils.preprocess.CLAHE` uses OpenCV's CLAHE implementation; otherwise it falls back to an equivalent pure-NumPy implementation automatically.

---

## Dataset Preparation & Preprocessing

### Benchmark Datasets & Splits

We evaluate on three public multimodal palmprint–palm-vein benchmarks under identity-disjoint closed-set protocols (split seed `2026`, Table 1 in the paper):

| Dataset | Palmprint / Palm-Vein Source | Total IDs | Train IDs | Test IDs | Gallery / ID | Probe / ID |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Tongji** (Session 1) | `palm_session1` / `vein_session1` | 600 | 480<sup>†</sup> | 120 | 8 | 2 |
| **CUMT-HMD** | `palmprint` / `palmvein` | 290 | 232 | 58 | 8 | 2 |
| **PolyU** | `Green` / `NIR` | 500 | 400 | 100 | 10 | 2 |

<sup>†</sup>For Tongji validation-based model selection, the 480 training identities are further partitioned into 432 training and 48 validation identities (`build_tongji_session1_protocol`), followed by full-split retraining on all 480 identities.

Place the third-party datasets under `data/` using per-identity subdirectories:

```text
data/
├── tongji/
│   ├── palm_session1/<identity_id>/*.bmp
│   └── vein_session1/<identity_id>/*.bmp
├── CUMT/
│   ├── palmprint/<identity_id>/*
│   └── palmvein/<identity_id>/*
└── PolyU/
    ├── Green/<identity_id>/*
    └── NIR/<identity_id>/*
```

### Generate Closed-Set Protocol Files

```bash
# Build protocols for all three benchmarks (Tongji, CUMT-HMD, PolyU) with seed 2026
python -m utils.datasets_txt --dataset all --seed 2026

# Or build a single dataset protocol
python -m utils.datasets_txt --dataset tongji --seed 2026
```

### Image Preprocessing

`utils/preprocess.py` implements the exact preprocessing pipeline from Section 4.1.2:
- **Common**: 3-channel grayscale conversion, resize to `224 × 224`, ImageNet mean/std normalization.
- **Palmprint (`build_palm_transform`)**: mild `RandomAffine` and `ColorJitter` during training; disabled at validation/test.
- **Palm-vein (`build_vein_transform`)**: `CLAHE` enhancement (`clip_limit=2.0`, `tile_grid_size=(8, 8)`), plus `VeinIntensityJitter` and `RandomAffine` during training; stochastic augmentations disabled at validation/test.

---

## Quick Start

### 1. Run Built-In Architecture Smoke Test

Verify all GRF-Net (GCFR + CUEF) tensor shapes on synthetic paired gallery and missing-modality probe features:

```bash
python -m models.grf_net
```

### 2. Minimal Forward Example

```python
import torch
from models import GRFNet, build_encoder
from utils import (
    RegularizedSharedIdentityProjector,
    build_palm_transform,
    build_vein_transform,
)

# 1. Modality-specific ResNet-18 encoders (frozen during GRF-Net recovery training)
palm_encoder = build_encoder("palm", embedding_size=256).eval()
vein_encoder = build_encoder("vein", embedding_size=256).eval()

# Extract 256-D global features and 256x7x7 spatial maps from 224x224 images
palm_imgs = torch.randn(16, 3, 224, 224)
vein_imgs = torch.randn(16, 3, 224, 224)
with torch.no_grad():
    palm_feat, palm_spatial = palm_encoder.forward_with_spatial(palm_imgs)
    vein_feat, vein_spatial = vein_encoder.forward_with_spatial(vein_imgs)

# 2. Fit regularized CCA base projection on paired training embeddings (Eq. 1)
cca = RegularizedSharedIdentityProjector(dim=256)
cca.fit(palm_feat, vein_feat, eigen_floor=1e-2)

# 3. Instantiate GRF-Net (default hyperparameters from Paper Section 4.1.2)
model = GRFNet(
    input_dim=256,
    shared_dim=192,
    specific_dim=128,
    num_heads=4,
    role_queries=4,
    topk_candidates=5,
    max_refinement=0.25,
    min_recovery_weight=0.15,
    max_recovery_weight=0.75,
    branch_floor=0.02,
    ablation="full",
).eval()
model.initialize_from_cca(cca)

# 4. Construct fixed paired-gallery identity memory
gallery = {
    "palm": palm_feat,
    "vein": vein_feat,
    "palm_spatial": palm_spatial,
    "vein_spatial": vein_spatial,
    "labels": torch.arange(4).repeat_interleave(4),
}
memory = model.build_gallery_memory(gallery)

# 5. Missing-modality inference (e.g., palmprint missing -> only palm-vein observed)
with torch.no_grad():
    outputs = model(
        available_features=vein_feat[:2],
        available_spatial=vein_spatial[:2],
        available_modality="vein",
        memory=memory,
    )

print("Fused similarity matrix:", outputs["fused_scores"].shape)      # [2, 4]
print("Recovered palm feature :", outputs["recovered_feature"].shape) # [2, 256]
print("Recovery branch weight :", outputs["recovery_weight"])         # bounded in [0.15, 0.75]
```

### 3. Component Ablation Configurations (Table 4)

All component ablations reported in Table 4 can be instantiated directly via the `ablation` argument:

```python
from models import ABLATION_PRESETS, GRFNet

# Available presets:
# "full", "without_sa", "without_se", "without_rr", "without_se_rr",
# "without_calibration", "without_conflict", "without_uncertainty"
ablated_model = GRFNet(ablation="without_rr")
```

---

## Main Results

### Missing-Modality Recognition & Verification (Tables 2 & 3)

Performance under complete **Palmprint Missing (PM)** and **Palm-Vein Missing (VM)** probes (all metrics in `%`; bold denotes best):

| Dataset | Method | PM EER ↓ | PM Top-1 ↑ | PM TAR@10⁻³ ↑ | PM TAR@10⁻⁴ ↑ | VM EER ↓ | VM Top-1 ↑ | VM TAR@10⁻³ ↑ | VM TAR@10⁻⁴ ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tongji** | Unimodal | 3.98 | 96.42 | 88.64 | 84.74 | 2.95 | 97.76 | 91.61 | 84.21 |
| | DMRNet | 1.51 | 93.79 | 92.41 | 80.24 | 1.53 | 91.98 | 91.89 | 86.87 |
| | SSFDNet | 3.21 | 90.04 | 90.18 | 78.24 | 1.98 | 92.67 | 90.21 | 80.24 |
| | HCMIG | 2.41 | 91.21 | 96.14 | 85.28 | 1.67 | 90.21 | 92.02 | 86.75 |
| | SimMLM | 1.25 | 98.83 | 92.76 | 81.08 | 0.53 | 94.59 | 92.24 | 87.08 |
| | MMANet | 1.95 | 95.14 | 96.57 | 89.48 | 2.01 | 98.75 | 96.47 | 91.47 |
| | **GRF-Net (Ours)** | **0.29** | **99.58** | **98.33** | **96.66** | **0.23** | **99.58** | **99.58** | **98.75** |
| **CUMT-HMD** | Unimodal | 2.28 | 98.13 | 93.13 | 90.51 | 2.74 | 93.14 | 88.75 | 84.31 |
| | DMRNet | 1.55 | 96.73 | 97.84 | 89.29 | 1.79 | 95.01 | 93.75 | 90.27 |
| | SSFDNet | 0.61 | 98.84 | 97.28 | 92.12 | 1.94 | 90.98 | 92.68 | 88.73 |
| | HCMIG | 1.42 | 89.17 | 98.37 | 91.58 | 1.57 | 94.04 | 94.62 | 90.73 |
| | SimMLM | 0.87 | 91.10 | 98.71 | 95.09 | 2.14 | 89.34 | 94.08 | 85.76 |
| | MMANet | 1.27 | 97.42 | 99.04 | 94.48 | 1.11 | 92.78 | 94.83 | 88.27 |
| | **GRF-Net (Ours)** | **0.07** | **100.00** | **100.00** | **99.13** | **0.86** | **95.68** | **95.68** | **91.34** |
| **PolyU** | Unimodal | 0.98 | 96.55 | 96.47 | 92.50 | 0.98 | 97.50 | 96.87 | 91.27 |
| | DMRNet | 0.38 | 96.64 | 97.27 | 95.04 | 0.41 | 98.16 | 98.14 | 96.27 |
| | SSFDNet | 0.32 | 96.71 | 97.48 | 95.11 | 0.34 | 98.28 | 97.58 | 96.19 |
| | HCMIG | 0.41 | 95.86 | 97.07 | 94.31 | 0.54 | 99.24 | 98.99 | 97.97 |
| | SimMLM | 0.45 | 95.76 | 96.94 | 94.78 | 0.27 | 98.47 | 97.63 | 96.48 |
| | MMANet | 0.24 | 97.04 | 98.27 | 95.89 | 0.21 | 99.18 | 98.94 | 97.48 |
| | **GRF-Net (Ours)** | **0.14** | **97.50** | **99.50** | **96.50** | **0.16** | **100.00** | **99.50** | **98.00** |

Averaged over PM and VM, **GRF-Net** achieves mean EERs of **0.26%** (Tongji), **0.47%** (CUMT-HMD), and **0.15%** (PolyU).

### Ablation Study on Tongji (Table 4)

Macro-averaged over PM and VM directions (seed 42):

| Preset (`ablation=`) | SA | SE | RR | Calibration | Conflict | Uncertainty | EER (%) ↓ | Top-1 (%) ↑ | TAR@10⁻³ (%) ↑ | TAR@10⁻⁴ (%) ↑ |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :---: | :---: | :---: | :---: |
| `without_sa` | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | 1.32 | 96.46 | 93.54 | 81.25 |
| `without_se` | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | 0.51 | 99.38 | 96.13 | 90.10 |
| `without_rr` | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | 0.87 | 99.27 | 95.57 | 90.84 |
| `without_se_rr` | ✓ | ✗ | ✗ | ✓ | ✓ | ✓ | 0.97 | 99.14 | 92.19 | 89.42 |
| `without_calibration` | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | 1.18 | 99.18 | 96.06 | 92.41 |
| `without_conflict` | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | 0.82 | 99.29 | 93.60 | 88.76 |
| `without_uncertainty` | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | 0.48 | 99.45 | 95.47 | 92.07 |
| **`full`** | **✓** | **✓** | **✓** | **✓** | **✓** | **✓** | **0.26** | **99.58** | **98.96** | **97.70** |

---

## Data Availability

The Tongji, CUMT-HMD, and PolyU multispectral palmprint–palm-vein databases are third-party datasets and remain subject to their original providers' licensing terms. Please request access directly from the respective dataset authors.

---

## Citation

If you find this repository helpful in your research, please consider citing our work:

```bibtex
@article{gan2026grfnet,
  title   = {Gallery-Conditioned Recovery and Reliability-Aware Fusion for Missing-Modality Palmprint--Palm-Vein Recognition},
  author  = {Gan, Jin and Shao, Huikai and Zhong, Dexing and Xu, Shengjun},
  year    = {2026},
  note    = {Code available at https://github.com/shockhoney/pv_missing_modility}
}
```
