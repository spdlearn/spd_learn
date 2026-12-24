# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Tests of the activated-pooling layer of MatFAE."""

import pytest
import torch

from torch.autograd import gradcheck

from spd_learn.functional import (
    ensure_sym,
    log_cholesky_distance,
    log_cholesky_mean,
    log_euclidean_distance,
    mean_logeuclid,
)
from spd_learn.modules import ActivatedPooling


GEOMETRIES = {
    "LEM": (mean_logeuclid, log_euclidean_distance),
    "LCM": (log_cholesky_mean, log_cholesky_distance),
}


def random_heads():
    """Five samples with three SPD matrices each."""
    torch.manual_seed(0)
    factors = torch.randn(5, 3, 4, 8, dtype=torch.float64)
    return factors @ factors.mT / 8


@pytest.mark.parametrize("metric", ["LEM", "LCM"])
def test_shrinks_the_frechet_mean_toward_the_identity(metric):
    frechet_mean, distance = GEOMETRIES[metric]
    heads, identity = random_heads(), torch.eye(4, dtype=torch.float64)
    mean = ActivatedPooling(alpha=1.0, metric=metric)(heads)
    torch.testing.assert_close(mean[0], frechet_mean(heads[0]))
    pooled = ActivatedPooling(alpha=0.3, metric=metric)(heads)
    torch.testing.assert_close(
        distance(identity, pooled), 0.3 * distance(identity, mean)
    )


@pytest.mark.parametrize("metric", ["LEM", "LCM"])
def test_gradient(metric):
    pooling = ActivatedPooling(metric=metric)
    heads = random_heads()[:2].requires_grad_()
    assert gradcheck(lambda X: pooling(ensure_sym(X)), (heads,))


@pytest.mark.parametrize("kwargs", [{"alpha": 0}, {"alpha": 1.5}, {"metric": "AIRM"}])
def test_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        ActivatedPooling(**kwargs)
