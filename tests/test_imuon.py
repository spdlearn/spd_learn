# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""SPD iMuon oracles from Li et al., Proposition 3.1 and Appendix F.4."""

import math

import pytest
import torch

from spd_learn.functional import exp_map_airm, imuon_direction


@pytest.mark.parametrize(
    "norm, weights",
    [
        ("spectral", [-1, 0, 1]),
        ("frobenius", [-4 / math.sqrt(17), 0, 1 / math.sqrt(17)]),
        ("nuclear", [-1, 0, 0]),
    ],
)
def test_signed_spectrum_and_zero_gradient(norm, weights):
    X = torch.diag(torch.tensor([4, 2, 0.5], dtype=torch.float64))
    G = torch.diag(X.new_tensor([-1, 0, 2]))
    batch = torch.stack((G, G * 0, G * 1e-200, G * 1e200)).requires_grad_()
    direction = imuon_direction(X, batch, norm=norm)
    expected = torch.diag(X.diag() * X.new_tensor(weights))
    torch.testing.assert_close(
        direction, torch.stack((expected, G * 0, expected, expected))
    )
    assert not direction.requires_grad


@pytest.mark.parametrize(
    "norm, primal, dual",
    [("spectral", 2, "nuc"), ("frobenius", "fro", "fro"), ("nuclear", "nuc", 2)],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_unit_ball_duality_and_change_of_basis(norm, primal, dual, dtype):
    X = torch.tensor([[2, 0.6], [0.6, 1]], dtype=dtype)
    G = X.new_tensor([[1.2, 0.8], [0.8, -0.5]])
    L = torch.linalg.cholesky(X)
    D = imuon_direction(X, G, norm=norm)
    inv_L = torch.linalg.inv(L)
    norm_of_step = torch.linalg.matrix_norm(inv_L @ D @ inv_L.T, ord=primal)
    torch.testing.assert_close(norm_of_step, X.new_tensor(1))
    torch.testing.assert_close(
        (D * G).sum(), torch.linalg.matrix_norm(L.T @ G @ L, ord=dual)
    )

    A = X.new_tensor([[3, 0.7], [-0.4, 0.5]])
    inv_A = torch.linalg.inv(A)
    transformed = imuon_direction(A @ X @ A.T, inv_A.T @ G @ inv_A, norm=norm)
    torch.testing.assert_close(transformed, A @ D @ A.T)
    updated = exp_map_airm(X, D, t=-0.2)
    assert torch.linalg.eigvalsh(updated).min() > 0
    torch.testing.assert_close(
        exp_map_airm(A @ X @ A.T, transformed, t=-0.2), A @ updated @ A.T
    )


def test_spectral_nullspace_and_skew_part():
    X = torch.tensor([[2, 0.3], [0.3, 1]], dtype=torch.float64)
    v = X.new_tensor([0.4, 0.7])
    skew = X.new_tensor([[0, 1], [-1, 0]])
    D = imuon_direction(X, torch.outer(v, v) + skew)
    torch.testing.assert_close(D, torch.outer(X @ v, X @ v) / (v @ X @ v))


def test_invalid_inputs():
    X = torch.eye(2)
    with pytest.raises(ValueError, match="norm"):
        imuon_direction(X, X, norm="invalid")
    with pytest.raises(ValueError, match="square matrices"):
        imuon_direction(X, torch.ones(1, 2))
    with pytest.raises(ValueError, match="real"):
        imuon_direction(X.to(torch.complex64), X)
    with pytest.raises(torch.linalg.LinAlgError):
        imuon_direction(-X, X)
