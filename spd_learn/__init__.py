# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""SPD Learn: Deep Learning on Riemannian Manifolds.

A pure PyTorch library for Symmetric Positive Definite (SPD) matrix learning.
"""

# Initialization functions (like torch.nn.init)
from . import init

# Models
from .models import (
    MENDR,
    SPNN,
    CorAtt,
    CorNet,
    DeepGeoCCA,
    EEGSPDNet,
    GBWAtt,
    GraphCSPNet,
    Green,
    GyroAtt,
    GyroSPD,
    MAtt,
    PhaseSPDNet,
    RCEEGNet,
    SPDMetaFormer,
    SPDNet,
    SPDNetAE,
    SPDResNet,
    SPDTransNet,
    SSGCNet,
    STaRNet,
    TensorCSPNet,
    TSMNet,
)

# Modules (layers)
from .modules import (
    RHOP,
    SPDRMLR,
    ActivatedPooling,
    BatchReNorm,
    BiMap,
    BiMapIncreaseDim,
    CovLayer,
    ExpEig,
    GaussianSPD,
    LogEig,
    PatchEmbeddingLayer,
    ReEig,
    Shrinkage,
    SPDBatchNormBW,
    SPDBatchNormCholesky,
    SPDBatchNormHarmonic,
    SPDBatchNormLie,
    SPDBatchNormMean,
    SPDBatchNormMeanVar,
    SPDDropout,
    SPDLinear,
    SPMultiheadAttention,
    TraceNorm,
    Vec,
    Vech,
    WaveletConv,
)
from .monitoring import SPDMonitor
from .version import __version__


__all__ = [
    # Version
    "__version__",
    # Monitoring
    "SPDMonitor",
    # Initialization (like torch.nn.init)
    "init",
    # Models
    "EEGSPDNet",
    "Green",
    "MAtt",
    "PhaseSPDNet",
    "SPDNet",
    "TensorCSPNet",
    "TSMNet",
    # Modules
    "BatchReNorm",
    "BiMap",
    "BiMapIncreaseDim",
    "CovLayer",
    "ExpEig",
    "LogEig",
    "PatchEmbeddingLayer",
    "ReEig",
    "Shrinkage",
    "SPDBatchNormLie",
    "SPDBatchNormMean",
    "SPDBatchNormMeanVar",
    "SPDDropout",
    "TraceNorm",
    "Vec",
    "Vech",
    "WaveletConv",
    "RCEEGNet",
    "STaRNet",
    "SPDResNet",
    "GyroSPD",
    "GraphCSPNet",
    "DeepGeoCCA",
    "SPDNetAE",
    "SSGCNet",
    "GBWAtt",
    "SPNN",
    "GyroAtt",
    "SPDMetaFormer",
    "SPDTransNet",
    "GaussianSPD",
    "RHOP",
    "ActivatedPooling",
    "SPDLinear",
    "SPDRMLR",
    "SPMultiheadAttention",
    "CorAtt",
    "CorNet",
    "MENDR",
    "SPDBatchNormBW",
    "SPDBatchNormCholesky",
    "SPDBatchNormHarmonic",
]
