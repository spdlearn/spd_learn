---
name: spd-learn
description: Build, train and debug deep learning models on symmetric positive definite (SPD) matrices (covariance, correlation, connectivity) in PyTorch with SPD Learn. Use when the task involves SPDNet, TSMNet, Tensor-CSPNet, MAtt, GREEN or other Riemannian networks; EEG/MEG/fMRI decoding from covariance matrices; BiMap/ReEig/LogEig layers; Riemannian batch normalization; AIRM or Log-Euclidean distances and means; or reproducing a published SPD-network paper.
---

# SPD Learn

SPD Learn (`pip install spd_learn`, import `spd_learn`) is a pure PyTorch library
for geometric deep learning on SPD matrices. Docs: https://spdlearn.org
(every page also as Markdown: replace `.html` with `.md`; full text:
https://spdlearn.org/llms-full.txt).

Design is functional-first:
`spd_learn.functional` (pure ops) -> `spd_learn.modules` (layers) -> `spd_learn.models` (architectures).
Python 3.11+, PyTorch 2.0+.

## Quick start (verified)

```python
import torch
from spd_learn.models import SPDNet

x = torch.randn(8, 22, 250)  # (batch, channels, time) raw EEG
model = SPDNet(n_chans=22, n_outputs=4, subspacedim=16)
logits = model(x)  # (8, 4)

# Precomputed covariances instead of raw signals:
from spd_learn.modules import CovLayer

covs = CovLayer()(x)  # (8, 22, 22) SPD matrices
model = SPDNet(input_type="cov", n_chans=22, n_outputs=4, subspacedim=16)
logits = model(covs)
```

Build your own network from layers:

```python
from spd_learn.modules import BiMap, CovLayer, LogEig, ReEig

model = torch.nn.Sequential(
    CovLayer(),  # signals -> covariance (SPD)
    BiMap(in_features=22, out_features=16),  # W^T X W, stays SPD
    ReEig(),  # eigenvalue rectification
    LogEig(),  # log map to tangent space, flattened
    torch.nn.LazyLinear(4),
)
```

Distances and means live in `spd_learn.functional`, e.g. `airm_distance`,
`log_euclidean_mean`, `airm_geometric_mean`, `bures_wasserstein_mean`, `frechet_mean`.

## Choosing a model

Every model implements a published paper (full list with links:
https://spdlearn.org/papers.html).

| Model | Paper | Authors, year |
|---|---|---|
| `CorAtt` | A Correlation Manifold Self-Attention Network for EEG Decoding | Hu et al., 2025 |
| `CorNet` | Riemannian Networks over Full-Rank Correlation Matrices | Chen et al., 2026 |
| `DeepGeoCCA` | Deep Geodesic Canonical Correlation Analysis for Covariance-Based Neuroimaging Data | Ju et al., 2024 |
| `EEGSPDNet` | Deep Riemannian networks for EEG decoding | Wilson et al., 2025 |
| `GBWAtt` | Towards Robust EEG Decoding Based on Riemannian Self-Attention | Jin et al., 2026 |
| `GraphCSPNet` | Graph Neural Networks on SPD Manifolds for Motor Imagery Classification: A Perspective From the Time-Frequency Analysis | Ju & Guan, 2024 |
| `Green` | GREEN: a lightweight architecture using learnable wavelets and Riemannian geometry for biomarker exploration | Paillard et al., 2025 |
| `GyroAtt` | Towards a General Attention Framework on Gyrovector Spaces for Matrix Manifolds | Wang et al., 2025 |
| `GyroSPD` | Building Neural Networks on Matrix Manifolds: A Gyrovector Space Approach | Nguyen & Yang, 2023 |
| `MAtt` | MAtt: A manifold attention network for EEG decoding | Pan et al., 2022 |
| `PhaseSPDNet` | Geometric neural network based on phase space for BCI-EEG decoding | Carrara* et al., 2024 |
| `RCEEGNet` | Geometry-Aware Convolutional Neural Networks on SPD Manifolds | Tibermacine et al., 2025 |
| `SPDMetaFormer` | SPD-MetaFormer Is What You Need for Small-Data Brain Decoding | Wang et al., 2026 |
| `SPDNet` | A Riemannian network for SPD matrix learning | Huang & Van Gool, 2017 |
| `SPDNetAE` | SPDNet-AE: a Compact SPD Representation through Riemannian Autoencoding | Boucherie et al., 2026 |
| `SPDResNet` | Adaptive Log-Euclidean Metrics for SPD Matrix Learning | Chen et al., 2024 |
| `SPNN` | Building Transformation Layers for Riemannian Neural Networks | Chen et al., 2026 |
| `SSGCNet` | Stiefel-SPD Manifold Graph Convolution for End-to-End EEG Learning | Tibermacine et al., 2026 |
| `STaRNet` | STaRNet: A spatio-temporal and Riemannian network for high-performance motor imagery decoding | Wang et al., 2024 |
| `TSMNet` | SPD domain-specific batch normalization to crack interpretable unsupervised domain adaptation in EEG | Kobler et al., 2022 |
| `TensorCSPNet` | Tensor-CSPNet: A Novel Geometric Deep Learning Framework for Motor Imagery Classification | Ju & Guan, 2023 |

## Gotchas

- Inputs must be SPD. Regularize ill-conditioned covariances (`spd_learn.modules.Shrinkage`)
  before eigenvalue-based layers; NaNs during training usually mean near-zero eigenvalues.
  See https://spdlearn.org/numerical_stability.html.
- Use float64 when debugging gradients of matrix functions; reset with
  `torch.set_default_dtype(torch.float32)` afterwards.
- Riemannian batch normalization: `SPDBatchNormMeanVar` (domain adaptation, TSMNet),
  `SPDBatchNormLie` (LieBN), `SPDBatchNormMean`, `SPDBatchNormBW`, `SPDBatchNormCholesky`.
- Datasets: works with MOABB and braindecode/EEGDash datasets (see https://spdlearn.org/faq.html).

## Cite

If results use SPD Learn, cite the original paper of the model and SPD Learn
(`CITATION.cff` in https://github.com/spdlearn/spd_learn).
