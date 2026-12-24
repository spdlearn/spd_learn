# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Tests of the retraction-free updates on the Stiefel manifold."""

import math

import pytest
import torch

from spd_learn.functional import (
    ensure_sym,
    orthogonal_polar_factor,
    stiefel_landing,
    stiefel_tangent_projection,
)


def random_point_and_direction():
    torch.manual_seed(0)
    W, direction = torch.randn(2, 4, 3, 9, 4, dtype=torch.float64)
    return orthogonal_polar_factor(W), direction


def test_tangent_projection_is_orthogonal():
    W, direction = random_point_and_direction()
    tangent = stiefel_tangent_projection(W, direction)
    # A direction is tangent at W when its product with W is antisymmetric.
    product = W.mT @ tangent
    torch.testing.assert_close(product, -product.mT)
    # The removed part is W times a symmetric matrix, so it is orthogonal to
    # every tangent direction.
    removed = direction - tangent
    torch.testing.assert_close(removed, W @ ensure_sym(W.mT @ removed))


def test_landing_is_a_gradient_step():
    W, direction = random_point_and_direction()
    torch.testing.assert_close(stiefel_landing(W, step_size=0.2), W)

    start = (W + 0.1 * direction).requires_grad_()
    gram_error = start.mT @ start - torch.eye(4, dtype=start.dtype)
    (gradient,) = torch.autograd.grad(0.25 * gram_error.square().sum(), start)
    torch.testing.assert_close(
        stiefel_landing(start, step_size=0.2), start - 0.2 * gradient
    )


@pytest.mark.parametrize("step_size", [0.05, 1 / 3, 0.9])
def test_landing_converges_to_the_polar_factor(step_size):
    polar_factor, _ = random_point_and_direction()
    largest = 0.95 * math.sqrt(1 + 1 / step_size)
    singular_values = torch.linspace(0.1, largest, 4, dtype=torch.float64)
    W = polar_factor * singular_values
    for _ in range(300):
        W = stiefel_landing(W, step_size)
    torch.testing.assert_close(W, polar_factor)
