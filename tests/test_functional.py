# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from torch.autograd import gradcheck, gradgradcheck


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matrix_log_gradient_independent_of_batch_scale(dtype):
    """An unrelated high-scale matrix must not change this matrix's derivative."""
    from spd_learn.functional import matrix_log

    x = torch.diag(torch.tensor([1.0, 2.0], dtype=dtype)).requires_grad_()
    matrix_log.apply(x).sum().backward()
    batched = torch.stack([x.detach(), 1e16 * x.detach()]).requires_grad_()
    matrix_log.apply(batched).sum().backward()
    torch.testing.assert_close(batched.grad[0], x.grad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(
    "operation, threshold_name, args, expected_valid",
    [
        ("matrix_log", "eigval_log", (), 0.25),
        ("matrix_sqrt", "eigval_sqrt", (), 0.25),
        ("matrix_inv_sqrt", "eigval_inv_sqrt", (), -0.0625),
        ("matrix_power", "eigval_power", (1.5,), 3.0),
    ],
)
def test_spectral_derivative_preserves_nan(
    dtype, device, operation, threshold_name, args, expected_valid, request
):
    from spd_learn import functional
    from spd_learn.functional.numerical import get_epsilon

    if device == "cuda":
        device = request.getfixturevalue("cuda_device")
    threshold = get_epsilon(dtype, threshold_name)
    spectrum = torch.tensor(
        [torch.nan, threshold / 2, threshold, 4.0], dtype=dtype, device=device
    )
    derivative = getattr(functional, operation).derivative(spectrum, *args)
    expected = spectrum.new_tensor([torch.nan, 0.0, 0.0, expected_valid])
    torch.testing.assert_close(derivative, expected, rtol=0, atol=0, equal_nan=True)


def test_matrix_log():
    from spd_learn.functional import ensure_sym, matrix_log

    ndim = 10
    threshold = 1e-3

    # generate random SPD matrix
    A = torch.randn((1, ndim, ndim), dtype=torch.double)
    U, s, _ = torch.linalg.svd(A)
    s = s.clamp(min=threshold)
    X = U @ torch.diag_embed(s) @ U.transpose(-1, -2)

    # test forward pass
    log_X = U @ torch.diag_embed(s.log()) @ U.transpose(-1, -2)
    assert matrix_log.apply(X).allclose(log_X)
    X.requires_grad_(True)

    # Numerical tests for backward pass
    def safe_matrix_log(matrix):
        return matrix_log.apply(ensure_sym(matrix))

    assert gradcheck(safe_matrix_log, X)


@pytest.mark.parametrize("clamp_min", [0.25, 0.5])
def test_matrix_log_with_floor_gradient_at_repeated_eigenvalues(clamp_min):
    from spd_learn.functional import ensure_sym, matrix_log
    from spd_learn.functional.numerical import NumericalContext

    s = torch.tensor([0.35, 0.35, 0.65, 0.65], dtype=torch.double)
    x = s.diag().requires_grad_()
    floor = s.new_tensor(clamp_min)

    def clamped_log(matrix):
        return matrix_log.apply(ensure_sym(matrix), floor)

    with NumericalContext(
        eigval_log_scale=0.4 / torch.finfo(s.dtype).eps, warn_on_clamp=False
    ):
        expected = s.clamp_min(max(0.4, clamp_min)).log().diag()
        torch.testing.assert_close(clamped_log(x), expected)
        assert gradcheck(clamped_log, x)


def test_spectral_backward_accepts_bfloat16_cotangent():
    from spd_learn.functional import matrix_log, modeig_backward

    eigenvalues = torch.tensor([1.0, 2.0, 3.0])
    eigenvectors = torch.eye(3)
    cotangent = torch.tensor(
        [[0.25, 0.5, -1.0], [2.5, -1.0, 0.25], [1.5, 0.75, 1.0]],
        dtype=torch.bfloat16,
    )
    args = (eigenvalues, eigenvectors, eigenvalues.log(), matrix_log.derivative)
    expected = modeig_backward(cotangent.float(), *args)
    actual = modeig_backward(cotangent, *args)
    torch.testing.assert_close(actual, expected)


def test_matrix_exp():
    from spd_learn.functional import ensure_sym, matrix_exp

    ndim = 10

    # generate random SPD matrix
    A = torch.randn((1, ndim, ndim), dtype=torch.double)
    U, s, _ = torch.linalg.svd(A)
    X = U @ torch.diag_embed(s) @ U.transpose(-1, -2)

    # test forward pass
    exp_X = U @ torch.diag_embed(s.exp()) @ U.transpose(-1, -2)
    assert matrix_exp.apply(X).allclose(exp_X)
    X.requires_grad_(True)

    # numerical tests for backward pass
    def safe_matrix_exp(matrix):
        return matrix_exp.apply(ensure_sym(matrix))

    assert gradcheck(safe_matrix_exp, X)


def test_clamp_eigvals():
    from spd_learn.functional import clamp_eigvals, ensure_sym

    def safe_clamp_eigvals(matrix, threshold):
        return clamp_eigvals.apply(ensure_sym(matrix), threshold)

    ndim = 10
    nsamples = 5
    threshold = 1e-3

    # generate random base SPD matrix
    A = torch.randn((1, ndim, ndim), dtype=torch.double)
    U, s, _ = torch.linalg.svd(A)

    # generate batches
    # linear case (all eigenvalues are above the threshold)
    s = threshold * 1e1 + torch.rand((nsamples, ndim), dtype=torch.double) * threshold
    X = U @ torch.diag_embed(s) @ U.transpose(-1, -2)

    assert clamp_eigvals.apply(X, threshold).allclose(X)
    X.requires_grad_(True)
    assert gradcheck(safe_clamp_eigvals, (X, threshold))

    # Keep finite-difference perturbations clear of the kink on both sides.
    s = (0.1 + 0.8 * torch.rand((nsamples, ndim), dtype=torch.double)) * threshold
    s[::2] += threshold
    X = U @ torch.diag_embed(s) @ U.transpose(-1, -2)
    assert not clamp_eigvals.apply(X, threshold).allclose(X)
    X.requires_grad_(True)
    assert gradcheck(safe_clamp_eigvals, (X, threshold))


def test_abs_eigvals():
    from spd_learn.functional import abs_eigvals, ensure_sym

    def safe_abs_eigvals(matrix):
        return abs_eigvals.apply(ensure_sym(matrix))

    ndim = 5

    # generate random base SPD matrix
    U = torch.linalg.qr(torch.randn((ndim, ndim), dtype=torch.double)).Q

    # test all positive numbers
    # avoid 0 (i.e., undefined derivative)
    s = torch.arange(1, ndim + 1).to(U)
    X_pos = U @ torch.diag_embed(s) @ U.transpose(-1, -2)
    assert abs_eigvals.apply(X_pos).allclose(X_pos)
    X_pos.requires_grad_(True)
    assert gradcheck(safe_abs_eigvals, X_pos)

    # test all negative numbers
    X_neg = U @ torch.diag_embed(s * (-1)) @ U.transpose(-1, -2)
    assert abs_eigvals.apply(X_neg).allclose(X_pos)
    X_neg.requires_grad_(True)
    assert gradcheck(safe_abs_eigvals, X_neg)


def test_matrix_power():
    from spd_learn.functional import ensure_sym, matrix_power

    def safe_matrix_power(matrix, exponent):
        return matrix_power.apply(ensure_sym(matrix), exponent)

    ndim = 5

    # generate random base SPD matrix
    A = torch.randn((1, ndim, ndim), dtype=torch.double)
    U, s, _ = torch.linalg.svd(A)
    X = U @ torch.diag_embed(s) @ U.mT

    assert matrix_power.apply(X, 3.0).allclose(X @ X @ X)
    assert matrix_power.apply(X, 3).allclose(X @ X @ X)
    X.requires_grad_(True)
    exponent = torch.tensor(0.1, dtype=torch.double, requires_grad=True)
    assert gradcheck(safe_matrix_power, (X, exponent))

    # Python-scalar exponent: backward must not crash
    safe_matrix_power(X.detach().requires_grad_(True), 0.5).sum().backward()

    # Near-singular input: exponent grad must follow subgradient-0 like X grad
    X_tiny = torch.diag(torch.tensor([1e-30, 0.5, 1.0, 2.0], dtype=torch.double))
    X_tiny.requires_grad_(True)
    e_tiny = torch.tensor(-0.5, dtype=torch.double, requires_grad=True)
    safe_matrix_power(X_tiny, e_tiny).sum().backward()
    assert e_tiny.grad.abs().item() < 1.0


def test_matrix_power_batched_exponent_grad():
    from spd_learn.functional import airm_geodesic, ensure_sym, matrix_power

    def safe_matrix_power(matrix, exponent):
        return matrix_power.apply(ensure_sym(matrix), exponent)

    torch.manual_seed(0)
    batch, ndim = 4, 3
    A = torch.randn((batch, ndim, ndim), dtype=torch.double)
    A = A @ A.mT + torch.eye(ndim, dtype=torch.double)
    B = torch.randn((batch, ndim, ndim), dtype=torch.double)
    B = B @ B.mT + torch.eye(ndim, dtype=torch.double)

    exp_per_sample = torch.tensor(
        [[0.2], [0.4], [0.6], [0.8]], dtype=torch.double, requires_grad=True
    )
    assert gradcheck(
        safe_matrix_power, (A.clone().requires_grad_(True), exp_per_sample)
    )
    assert gradcheck(lambda exponent: safe_matrix_power(A, exponent), (exp_per_sample,))

    exp_per_eig = torch.linspace(0.2, 0.8, batch * ndim, dtype=torch.double).reshape(
        batch, ndim
    )
    exp_per_eig.requires_grad_(True)
    assert gradcheck(safe_matrix_power, (A.clone().requires_grad_(True), exp_per_eig))

    t_scalar = torch.tensor(0.35, dtype=torch.double, requires_grad=True)
    assert gradcheck(
        lambda a, b, t: airm_geodesic(ensure_sym(a), ensure_sym(b), t),
        (A.clone().requires_grad_(True), B.clone().requires_grad_(True), t_scalar),
    )

    t_batch = torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=torch.double, requires_grad=True)
    assert gradcheck(
        lambda a, b, t: airm_geodesic(ensure_sym(a), ensure_sym(b), t),
        (A.clone().requires_grad_(True), B.clone().requires_grad_(True), t_batch),
    )


def test_matrix_sqrt():
    from spd_learn.functional import ensure_sym, matrix_sqrt

    def safe_matrix_sqrt(matrix):
        return matrix_sqrt.apply(ensure_sym(matrix))

    ndim = 5

    # generate random base SPD matrix
    A = torch.randn((1, ndim, ndim), dtype=torch.double)
    U, s, _ = torch.linalg.svd(A)
    s.clamp_(min=1e-3)
    X = U @ torch.diag_embed(s) @ U.mT
    X_sqrt = U @ torch.diag_embed(s.sqrt()) @ U.mT
    assert matrix_sqrt.apply(X).allclose(X_sqrt)
    X.requires_grad_(True)
    assert gradcheck(safe_matrix_sqrt, X)


def test_matrix_inv_sqrt():
    from spd_learn.functional import ensure_sym, matrix_inv_sqrt

    def safe_matrix_inv_sqrt(matrix):
        return matrix_inv_sqrt.apply(ensure_sym(matrix))

    ndim = 5

    # generate random base SPD matrix
    A = torch.randn((1, ndim, ndim), dtype=torch.double)
    U, s, _ = torch.linalg.svd(A)
    s.clamp_(min=1e-2)
    X = U @ torch.diag_embed(s) @ U.mT
    X_invsqrt = U @ torch.diag_embed(s.rsqrt()) @ U.mT
    assert matrix_inv_sqrt.apply(X).allclose(X_invsqrt)
    X.requires_grad_(True)
    assert gradcheck(safe_matrix_inv_sqrt, X)


def test_matrix_sqrt_inv():
    from spd_learn.functional import ensure_sym, matrix_sqrt_inv

    def safe_matrix_sqrt_inv(matrix):
        return matrix_sqrt_inv.apply(ensure_sym(matrix))

    ndim = 5

    # generate random base SPD matrix
    A = torch.randn((1, ndim, ndim), dtype=torch.double)
    U, s, _ = torch.linalg.svd(A)
    s.clamp_(min=1e-2)
    X = U @ torch.diag_embed(s) @ U.mT
    X_sqrt = U @ torch.diag_embed(s.sqrt()) @ U.mT
    X_invsqrt = U @ torch.diag_embed(s.rsqrt()) @ U.mT

    X_sqrt_hat, X_invsqrt_hat = matrix_sqrt_inv.apply(X)
    assert X_sqrt_hat.allclose(X_sqrt)
    assert X_invsqrt_hat.allclose(X_invsqrt)
    X.requires_grad_(True)
    assert gradcheck(safe_matrix_sqrt_inv, X)


def test_log_euclidean_mean():
    from spd_learn.functional import log_euclidean_mean, matrix_exp, matrix_log

    torch.manual_seed(0)
    batch_size = 4
    ndim = 5

    A = torch.randn((batch_size, ndim, ndim), dtype=torch.double)
    V = A @ A.transpose(-1, -2) + 1e-3 * torch.eye(ndim, dtype=torch.double)

    # Test uniform weights
    weights = torch.full((1, batch_size), 1.0 / batch_size, dtype=torch.double)
    mean_uniform = log_euclidean_mean(weights, V).squeeze(0)

    # Verify against direct computation: exp(mean(log(V)))
    log_V = matrix_log.apply(V)
    expected_mean = matrix_exp.apply(log_V.mean(dim=0))
    assert mean_uniform.allclose(expected_mean, atol=1e-6, rtol=1e-5)

    # Test custom weights
    weights_custom = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.double)
    weights_custom = weights_custom / weights_custom.sum()
    mean_weighted = log_euclidean_mean(weights_custom, V)

    # Verify weighted mean has correct shape
    assert mean_weighted.shape == (1, ndim, ndim)


def test_spd_egrad2rgrad():
    from spd_learn.functional import ensure_sym, spd_egrad2rgrad

    ndim = 5

    # generate random base SPD matrix
    A = torch.randn((1, ndim, ndim), dtype=torch.double)
    U, s, _ = torch.linalg.svd(A)
    X = U @ torch.diag_embed(s) @ U.mT

    # generate random Euclidean gradient
    grad_euc = torch.randn((1, ndim, ndim), dtype=torch.double)

    grad_riem = spd_egrad2rgrad(X, grad_euc)

    # Symmetry: gradient must lie in the tangent space (symmetric matrices)
    assert ensure_sym(grad_riem).allclose(grad_riem)

    # Batched check: shapes and symmetry preserved
    batch = 4
    A = torch.randn((batch, ndim, ndim), dtype=torch.double)
    U, s, _ = torch.linalg.svd(A)
    XB = U @ torch.diag_embed(s.clamp(min=1e-3)) @ U.mT
    GB = torch.randn((batch, ndim, ndim), dtype=torch.double)
    GR = spd_egrad2rgrad(XB, GB)
    assert GR.shape == XB.shape
    assert ensure_sym(GR).allclose(GR)


def test_airm_distance_matches_metric_impl():
    from spd_learn.functional import airm_distance
    from spd_learn.functional.metrics.affine_invariant import (
        airm_distance as airm_distance_impl,
    )

    torch.manual_seed(0)
    ndim = 4

    A = torch.randn((ndim, ndim), dtype=torch.double)
    B = torch.randn((ndim, ndim), dtype=torch.double)
    A = A @ A.T + 1e-3 * torch.eye(ndim, dtype=torch.double)
    B = B @ B.T + 1e-3 * torch.eye(ndim, dtype=torch.double)

    d_exported = airm_distance(A, B)
    d_impl = airm_distance_impl(A, B)
    assert d_exported.allclose(d_impl, atol=1e-8, rtol=1e-6)


def test_dropout_spd_sets_dropped_diag_to_epsilon():
    from spd_learn.functional import dropout_spd

    torch.manual_seed(0)
    ndim = 5
    epsilon = 1e-4

    A = torch.randn((ndim, ndim), dtype=torch.double)
    X = A @ A.T + 1e-3 * torch.eye(ndim, dtype=torch.double)

    dropped = dropout_spd(X, p=1.0, use_scaling=True, epsilon=epsilon)
    expected = epsilon * torch.eye(ndim, dtype=torch.double)
    assert dropped.allclose(expected)


def test_bures_wasserstein_geodesic_tensor_t():
    from spd_learn.functional import bures_wasserstein_geodesic

    torch.manual_seed(0)
    batch = 3
    ndim = 4

    A = torch.randn((batch, ndim, ndim), dtype=torch.double)
    B = torch.randn((batch, ndim, ndim), dtype=torch.double)
    A = A @ A.transpose(-1, -2) + 1e-3 * torch.eye(ndim, dtype=torch.double)
    B = B @ B.transpose(-1, -2) + 1e-3 * torch.eye(ndim, dtype=torch.double)

    t = torch.tensor([0.0, 0.5, 1.0], dtype=torch.double)
    out = bures_wasserstein_geodesic(A, B, t)
    assert out[0].allclose(A[0])
    assert out[2].allclose(B[2])


def test_cross_covariance_batched_shape():
    from spd_learn.functional import cross_covariance

    torch.manual_seed(0)
    batch1, batch2 = 2, 3
    n_freqs, n_chans, n_times = 4, 5, 6
    X = torch.randn((batch1, batch2, n_freqs, n_chans, n_times), dtype=torch.double)

    cov = cross_covariance(X)
    assert cov.shape == (batch1, batch2, n_freqs * n_chans, n_freqs * n_chans)


def test_sym_to_upper_vec_to_sym_roundtrip():
    from spd_learn.functional import sym_to_upper, vec_to_sym

    torch.manual_seed(0)
    ndim = 5
    batch_size = 3

    # Create symmetric matrices
    A = torch.randn((batch_size, ndim, ndim), dtype=torch.double)
    X = (A + A.transpose(-1, -2)) / 2

    # Test with preserve_norm=True, upper=True (defaults)
    v = sym_to_upper(X)
    X_reconstructed = vec_to_sym(v)
    assert X_reconstructed.allclose(X)

    # Test with preserve_norm=False, upper=True
    v_raw = sym_to_upper(X, preserve_norm=False)
    X_reconstructed_raw = vec_to_sym(v_raw, preserve_norm=False)
    assert X_reconstructed_raw.allclose(X)

    # Test with preserve_norm=True, upper=False (lower triangular)
    v_lower = sym_to_upper(X, upper=False)
    X_reconstructed_lower = vec_to_sym(v_lower, upper=False)
    assert X_reconstructed_lower.allclose(X)

    # Test with preserve_norm=False, upper=False
    v_lower_raw = sym_to_upper(X, preserve_norm=False, upper=False)
    X_reconstructed_lower_raw = vec_to_sym(
        v_lower_raw, preserve_norm=False, upper=False
    )
    assert X_reconstructed_lower_raw.allclose(X)


def test_sym_to_upper_norm_preservation():
    import math

    from spd_learn.functional import sym_to_upper

    torch.manual_seed(0)
    ndim = 4

    # Create a symmetric matrix
    A = torch.randn((ndim, ndim), dtype=torch.double)
    X = (A + A.T) / 2

    # Frobenius norm of original matrix
    frob_norm = torch.linalg.norm(X, ord="fro")

    # With preserve_norm=True, vector norm should equal Frobenius norm
    v_preserved = sym_to_upper(X, preserve_norm=True)
    vec_norm_preserved = torch.linalg.norm(v_preserved)
    assert vec_norm_preserved.allclose(frob_norm, rtol=1e-6)

    # With preserve_norm=False, norms will differ (off-diagonals counted twice in Frobenius)
    # Raw vech doesn't preserve the norm - diagonal elements are the same
    # but off-diagonals are not scaled, so total norm differs

    # Verify the scaling factor for off-diagonals
    upper_indices = torch.triu_indices(ndim, ndim, offset=0)
    off_diag_mask = upper_indices[0] != upper_indices[1]

    # Check that off-diagonal elements are scaled by sqrt(2)
    v_scaled = sym_to_upper(X, preserve_norm=True)
    v_unscaled = sym_to_upper(X, preserve_norm=False)
    off_diag_ratio = v_scaled[off_diag_mask] / v_unscaled[off_diag_mask]
    expected_ratio = torch.full_like(off_diag_ratio, math.sqrt(2))
    assert off_diag_ratio.allclose(expected_ratio)


GRASSMANN_MAX = {  # for k = 2 mutually orthogonal subspaces
    "geodesic": 2**0.5 * torch.pi / 2,
    "chordal": 2**0.5,
    "fubini_study": torch.pi / 2,
    "binet_cauchy": 1.0,
}


@pytest.mark.parametrize("metric", GRASSMANN_MAX)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grassmann_distance_values(metric, dtype):
    from spd_learn.functional import grassmann_distance

    torch.manual_seed(0)
    eye = torch.eye(5, dtype=dtype)
    U, V = eye[:, :2], eye[:, 2:4]
    A = torch.randn(2, 2, dtype=dtype)  # invertible change of basis
    assert torch.allclose(
        grassmann_distance(U, U @ A, metric), U.new_zeros(()), atol=1e-5
    )
    assert torch.allclose(
        grassmann_distance(U, V, metric), U.new_tensor(GRASSMANN_MAX[metric]), atol=1e-5
    )
    W1, W2 = torch.randn(2, 3, 5, 2, dtype=dtype).unbind(0)
    d = grassmann_distance(W1, W2, metric)
    assert d.shape == (3,)
    assert torch.allclose(d, grassmann_distance(W2, W1 @ A, metric), atol=1e-5)
    assert torch.allclose(
        grassmann_distance(eye, eye.flip(0), metric), U.new_zeros(()), atol=1e-5
    )


def test_grassmann_distance_errors():
    from spd_learn.functional import grassmann_distance

    with pytest.raises(ValueError):
        grassmann_distance(torch.eye(5)[:, :2], torch.eye(5)[:, :3])
    with pytest.raises(ValueError):
        grassmann_distance(torch.eye(5)[:, :2], torch.eye(5)[:, :2], metric="airm")


@pytest.mark.parametrize("metric", GRASSMANN_MAX)
def test_grassmann_distance_small_angle_float32(metric):
    from spd_learn.functional import grassmann_distance

    torch.manual_seed(0)
    U = torch.linalg.qr(torch.randn(6, 2)).Q
    V = U + 1e-5 * torch.randn(6, 2)
    ref = grassmann_distance(U.double(), V.double())
    d = grassmann_distance(U, V, metric)
    assert d > 0
    assert torch.allclose(d.double(), ref, rtol=5e-2)


@pytest.mark.parametrize("metric", GRASSMANN_MAX)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grassmann_distance_gradient_finite_at_orthogonality(metric, dtype):
    from spd_learn.functional import grassmann_distance

    torch.manual_seed(0)
    eye = torch.eye(5, dtype=dtype)
    for V in (eye[:, 2:4], eye[:, 2:4] + 1e-5 * torch.randn(5, 2, dtype=dtype)):
        U = eye[:, :2].clone().requires_grad_()
        grassmann_distance(U, V, metric).backward()
        assert torch.isfinite(U.grad).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grassmann_chordal_is_projection_distance(dtype):
    from spd_learn.functional import grassmann_distance

    torch.manual_seed(0)
    W1, W2 = torch.randn(2, 3, 5, 2, dtype=dtype).unbind(0)
    Q1, Q2 = torch.linalg.qr(W1).Q, torch.linalg.qr(W2).Q
    proj = (Q1 @ Q1.mT - Q2 @ Q2.mT).norm(dim=(-2, -1)) / 2**0.5
    assert torch.allclose(grassmann_distance(W1, W2, "chordal"), proj, atol=1e-5)


@pytest.mark.parametrize("metric", GRASSMANN_MAX)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grassmann_distance_gradient_finite_at_coincidence(metric, dtype):
    from spd_learn.functional import grassmann_distance

    torch.manual_seed(0)
    eye = torch.eye(5, dtype=dtype)
    A = torch.randn(2, 2, dtype=dtype)
    U = eye[:, :2].clone().requires_grad_()
    d = grassmann_distance(U, eye[:, :2] @ A, metric)
    d.backward()
    assert torch.isfinite(U.grad).all()
    assert not torch.signbit(d)


def test_grassmann_distance_rejects_row_bases():
    from spd_learn.functional import grassmann_distance

    with pytest.raises(ValueError, match="k <= n"):
        grassmann_distance(torch.eye(64)[:3], torch.eye(64)[3:6])


@pytest.mark.parametrize("metric", GRASSMANN_MAX)
def test_grassmann_distance_complex(metric):
    from spd_learn.functional import grassmann_distance

    torch.manual_seed(0)
    U = torch.randn(5, 2, dtype=torch.complex128)
    A = torch.randn(2, 2, dtype=torch.complex128)
    assert grassmann_distance(U, U @ A, metric).abs() < 1e-6
    V = torch.randn(5, 2, dtype=torch.complex128)
    d = grassmann_distance(U, V, metric)
    assert not d.is_complex() and 0 < d <= GRASSMANN_MAX[metric] + 1e-6


def test_grassmann_distance_ignores_autocast():
    from spd_learn.functional import grassmann_distance

    torch.manual_seed(0)
    U = torch.linalg.qr(torch.randn(8, 3)).Q
    V = U @ torch.randn(3, 3)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        d = grassmann_distance(U, V)
    assert d.dtype == torch.float32 and d < 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("smallest_singular_value", [1.0, 1e-3])
@pytest.mark.parametrize("scale", [1e-9, 1.0])
def test_orthogonal_polar_factor_properties(dtype, smallest_singular_value, scale):
    """W = QP, with orthonormal columns in Q and P = Q^T W symmetric PSD."""
    from spd_learn.functional import orthogonal_polar_factor

    torch.manual_seed(0)
    U = torch.linalg.qr(torch.randn(2, 3, 8, 4, dtype=torch.double)).Q
    V = torch.linalg.qr(torch.randn(2, 3, 4, 4, dtype=torch.double)).Q
    s = torch.linspace(1.0, smallest_singular_value, 4, dtype=torch.double)
    W = (U * s @ V.mT).to(dtype)

    Q = orthogonal_polar_factor(scale * W)
    P = Q.mT @ W
    atol = 50 * torch.finfo(dtype).eps
    eye = torch.eye(4, dtype=dtype).expand_as(P)
    torch.testing.assert_close(Q @ P, W, atol=atol, rtol=0)
    torch.testing.assert_close(Q.mT @ Q, eye, atol=atol, rtol=0)
    torch.testing.assert_close(P, P.mT, atol=atol, rtol=0)
    assert torch.linalg.eigvalsh(P).min() > -atol


@pytest.mark.parametrize("shape", [(5, 3), (4, 4), (3, 5), (2, 5, 3)])
@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize("dtype", [torch.double, torch.cdouble])
def test_orthogonal_polar_factor_gradient(shape, repeated, dtype):
    from spd_learn.functional import orthogonal_polar_factor

    torch.manual_seed(0)
    W = torch.randn(shape, dtype=dtype)
    if repeated:  # all singular values are 1
        W = torch.eye(*shape[-2:], dtype=W.dtype).expand(shape).clone()
    W.requires_grad_()
    assert gradcheck(orthogonal_polar_factor, W, check_batched_grad=True)
    if not repeated:  # second derivatives need distinct singular values
        assert gradgradcheck(orthogonal_polar_factor, W)


@pytest.mark.parametrize(
    "shape, max_error",
    [
        ((8, 4), 1e-3),
        ((4, 4), 1e-5),  # square: never divides by the smallest singular value alone
        ((20000, 4), 1e-3),  # a cutoff with max(n, k) would remove that value
    ],
)
def test_orthogonal_polar_factor_gradient_ill_conditioned(shape, max_error):
    """The float32 gradient matches float64 when two columns are almost equal."""
    from spd_learn.functional import orthogonal_polar_factor

    torch.manual_seed(0)
    W, G = torch.randn(2, *shape)
    W[:, -1] = W[:, 0] + 1e-3 * W[:, -1]
    single, double = W.clone().requires_grad_(), W.double().requires_grad_()
    (orthogonal_polar_factor(single) * G).sum().backward()
    (orthogonal_polar_factor(double) * G).sum().backward()
    error = (single.grad.double() - double.grad).norm() / double.grad.norm()
    assert error < max_error


def test_orthogonal_polar_factor_gradient_independent_of_batch_scale():
    """An unrelated high-scale matrix must not change this matrix's derivative."""
    from spd_learn.functional import orthogonal_polar_factor

    torch.manual_seed(0)
    W, G = torch.randn(2, 5, 3)
    batch = torch.stack([W, 1e16 * W]).requires_grad_()
    (orthogonal_polar_factor(batch) * G).sum().backward()
    W.requires_grad_()
    (orthogonal_polar_factor(W) * G).sum().backward()
    torch.testing.assert_close(batch.grad[0], W.grad)


@pytest.mark.parametrize("shape", [(5, 3), (4, 4), (3, 5)])
def test_orthogonal_polar_factor_compiled_gradient(shape):
    from spd_learn.functional import orthogonal_polar_factor

    torch.manual_seed(0)
    W, G = torch.randn(2, *shape)
    W.requires_grad_()
    compiled = torch.compile(orthogonal_polar_factor, backend="aot_eager")
    (actual,) = torch.autograd.grad((compiled(W) * G).sum(), W)
    (expected,) = torch.autograd.grad((orthogonal_polar_factor(W) * G).sum(), W)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("shape", [(5, 3), (4, 4)])
@pytest.mark.parametrize("scale", [0.0, 1e-9, 1e9])
def test_orthogonal_polar_factor_rank_deficient(shape, scale):
    from spd_learn.functional import orthogonal_polar_factor

    torch.manual_seed(0)
    n, k = shape
    left, right = torch.randn(n, 1).double(), torch.randn(1, k).double()
    W = (scale * left @ right).requires_grad_()
    Q = orthogonal_polar_factor(W)
    torch.testing.assert_close(Q.mT @ Q, torch.eye(shape[-1], dtype=torch.double))
    Q[0, 0].backward()
    assert torch.isfinite(W.grad).all()
    # The gradient scales as 1 / W: rounding errors must not be inverted.
    assert (scale * W.grad).abs().max() < 1


@pytest.mark.parametrize("create_graph", [False, True])
def test_orthogonal_polar_factor_autocast_backward(create_graph):
    """The input is in half precision, like the output of a layer under autocast."""
    from spd_learn.functional import orthogonal_polar_factor

    torch.manual_seed(0)
    X = torch.randn(6, 3, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        W = X @ torch.eye(3)
        Q = orthogonal_polar_factor(W)
    assert W.dtype == torch.bfloat16
    (grad,) = torch.autograd.grad(Q.sum(), X, create_graph=create_graph)
    assert grad.dtype == X.dtype and torch.isfinite(grad).all()


def test_orthogonal_polar_factor_does_not_hide_infinite_input():
    from spd_learn.functional import orthogonal_polar_factor

    W = torch.eye(4).repeat(2, 1, 1)  # square: with MKL, svd raises for a small tall W
    W[1, 1, 1] = float("inf")
    try:
        Q = orthogonal_polar_factor(W)
    except torch.linalg.LinAlgError:
        return
    assert torch.isfinite(Q[0]).all() and not torch.isfinite(Q[1]).all()
