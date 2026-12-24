# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

from math import sqrt

import pytest
import torch

from spd_learn.functional import matrix_exp, matrix_inv_sqrt, matrix_log, vec_to_sym
from spd_learn.functional.batchnorm import (
    karcher_mean_iteration,
    tangent_space_variance,
)
from spd_learn.models import Green
from spd_learn.modules import (
    BatchReNorm,
    SPDBatchNormBW,
    SPDBatchNormCholesky,
    SPDBatchNormHarmonic,
    SPDBatchNormLie,
    SPDBatchNormMean,
    SPDBatchNormMeanVar,
)


@pytest.fixture()
def simulated_data():
    ndim = 4
    nobs = 128
    generator = torch.Generator().manual_seed(42)

    # define zero-mean tangent space (TS) features
    logz = vec_to_sym(torch.randn((nobs, ndim * (ndim + 1) // 2), generator=generator))
    logz = logz - logz.mean(dim=0, keepdim=True)
    # project them from tangent space at the identity matrix to the SPD
    # manifold
    z = matrix_exp.apply(logz)
    # define a linear mixing model
    eps = 0.1
    forward_model = (torch.rand((ndim, ndim), generator=generator) - 0.5) * (
        1 - eps
    ) + eps * torch.eye(ndim)
    # apply linear mixing model
    x = forward_model @ z @ forward_model.mT
    # due to invariance of the Fréchet mean we have an analytic solution:
    x_mean_expected = (forward_model @ forward_model.mT).unsqueeze(0)

    x_mean_invsq = matrix_inv_sqrt.apply(x_mean_expected)
    x_variance_expected = (
        matrix_log.apply(x_mean_invsq @ x @ x_mean_invsq)
        .square()
        .sum(dim=(-1, -2))
        .mean()
    )

    return x, x_mean_expected, x_variance_expected


def test_batchnormbrooks_running_mean(simulated_data):
    x, x_mean_expected, _ = simulated_data

    nobs = x.shape[0]
    ndim = x.shape[-1]

    # instantiate the batch norm layer
    layer = SPDBatchNormMean(
        num_features=ndim,
        momentum=1.0,
        rebias=True,
        n_iter=64,  # ensure that we have enough iterations to reach convergence
    )
    # estimate the (running) mean
    layer.train()
    layer(x)
    x_mean_estimated = layer.running_mean
    # check shapes
    assert x_mean_estimated.shape == x_mean_expected.shape
    # assert if we are close enough to the analytic solution
    atol = sqrt(1 / nobs)
    assert torch.allclose(x_mean_estimated, x_mean_expected, atol=atol, rtol=0.0)


def test_spdbatchnrom_running_stats_single_batch(simulated_data):
    x, x_mean_expected, x_variance_expected = simulated_data

    nobs = x.shape[0]
    ndim = x.shape[-1]

    # instantiate the batch norm layer
    layer = SPDBatchNormMeanVar(
        num_features=ndim,
        momentum=1.0,
        affine=False,
        n_iter=64,  # ensure that we have enough iterations to reach convergence
    )
    # estimate the (running) statistics
    layer.train()
    layer(x)
    x_mean_estimated = layer.running_mean
    x_variance_estimated = layer.running_var

    # check shapes
    assert x_mean_estimated.shape == x_mean_expected.shape
    assert x_variance_estimated.shape == x_variance_expected.shape

    # ensure that the running statistics do not require gradients
    assert x_mean_estimated.requires_grad is False
    assert x_variance_estimated.requires_grad is False

    # assert if we are close enough to the analytic solution
    atol = sqrt(1 / nobs)
    assert torch.allclose(x_mean_estimated, x_mean_expected, atol=atol, rtol=0.0)
    assert torch.allclose(
        x_variance_estimated, x_variance_expected, atol=atol, rtol=0.0
    )


def test_spdbatchnrom_running_stats_multi_batch(simulated_data):
    x, x_mean_expected, x_variance_expected = simulated_data

    nobs = x.shape[0]
    ndim = x.shape[-1]

    # instantiate the batch norm layer
    layer = SPDBatchNormMeanVar(num_features=ndim, affine=True, n_iter=1)

    # setup a dataset and dataloader
    ds = torch.utils.data.TensorDataset(x)
    loader = torch.utils.data.DataLoader(ds, batch_size=nobs // 4, drop_last=True)

    # estimate the (running) statistics over batches
    layer.train()
    n_epochs = 64 // len(loader) * 4  # more epochs for better convergence
    for epoch in range(n_epochs):
        layer.momentum = 1 / (epoch + 1)  # decay the momentum over batches
        for batch in loader:
            x = batch[0]
            layer(x)
    x_mean_estimated = layer.running_mean
    x_variance_estimated = layer.running_var

    # check shapes
    assert x_mean_estimated.shape == x_mean_expected.shape
    assert x_variance_estimated.shape == x_variance_expected.shape

    # assert if we are close enough to the analytic solution
    # variance estimation over batches is noisier, so use looser tolerance
    atol_mean = sqrt(1 / nobs)
    atol_var = 3 * sqrt(1 / nobs)
    assert torch.allclose(x_mean_estimated, x_mean_expected, atol=atol_mean, rtol=0.0)
    assert torch.allclose(
        x_variance_estimated, x_variance_expected, atol=atol_var, rtol=0.0
    )


def test_spdbatchnrom_requires_grad(simulated_data):
    x, _, _ = simulated_data

    # instantiate the batch norm layer
    layer = SPDBatchNormMeanVar(
        num_features=x.shape[-1],
    )

    # ensure that the running statistics do not require gradients
    assert layer.running_mean.requires_grad is False
    assert layer.running_var.requires_grad is False

    # estimate the (running) statistics
    layer.train()
    x.requires_grad_ = True
    output = layer(x)

    # ensure that the output requires gradients
    assert output.requires_grad is True

    # ensure that the running statistics do not require gradients
    assert layer.running_mean.requires_grad is False
    assert layer.running_var.requires_grad is False


def test_karcher_mean_iteration_gradient_flow():
    """Verify gradients flow through current_mean when detach=False."""
    ndim = 4
    nobs = 8

    # Test with detach=False: gradients should flow through current_mean
    generator = torch.Generator().manual_seed(42)
    logz = vec_to_sym(torch.randn((nobs, ndim * (ndim + 1) // 2), generator=generator))
    logz.requires_grad_(True)
    X = matrix_exp.apply(logz)

    log_mean = vec_to_sym(torch.randn((1, ndim * (ndim + 1) // 2), generator=generator))
    log_mean.requires_grad_(True)
    current_mean = matrix_exp.apply(log_mean)

    new_mean = karcher_mean_iteration(X, current_mean, detach=False)
    loss = new_mean.sum()
    loss.backward()
    assert log_mean.grad is not None
    assert log_mean.grad.abs().sum() > 0

    # Test with detach=True: gradients should NOT flow through current_mean
    # Create fresh tensors to avoid backward through freed graph
    generator = torch.Generator().manual_seed(42)
    logz = vec_to_sym(torch.randn((nobs, ndim * (ndim + 1) // 2), generator=generator))
    logz.requires_grad_(True)
    X = matrix_exp.apply(logz)

    log_mean = vec_to_sym(torch.randn((1, ndim * (ndim + 1) // 2), generator=generator))
    log_mean.requires_grad_(True)
    current_mean = matrix_exp.apply(log_mean)

    new_mean = karcher_mean_iteration(X, current_mean, detach=True)
    loss = new_mean.sum()
    loss.backward()
    # Gradient is None or zero because current_mean is detached
    assert log_mean.grad is None or log_mean.grad.abs().sum() == 0
    # But gradients should still flow through X
    assert logz.grad is not None


def test_karcher_mean_iteration_backward_compatibility():
    """Verify default behavior matches explicit detach=True."""
    generator = torch.Generator().manual_seed(42)
    ndim = 4
    nobs = 8

    # Create SPD matrices
    logz = vec_to_sym(torch.randn((nobs, ndim * (ndim + 1) // 2), generator=generator))
    X = matrix_exp.apply(logz)

    # Create initial mean
    log_mean = vec_to_sym(torch.randn((1, ndim * (ndim + 1) // 2), generator=generator))
    current_mean = matrix_exp.apply(log_mean)

    # Default behavior
    new_mean_default = karcher_mean_iteration(X, current_mean)

    # Explicit detach=True
    new_mean_explicit = karcher_mean_iteration(X, current_mean, detach=True)

    # Results should be identical
    assert torch.allclose(new_mean_default, new_mean_explicit)


@pytest.mark.parametrize("rebias", [False, True])
def test_batch_norm_rebias(rebias):
    """Optional identity bias must leave the analytically centered batch intact."""
    x = torch.diag_embed(torch.tensor([[1.0, 4.0], [9.0, 16.0]], dtype=torch.float64))
    # Diagonal matrices have coordinatewise geometric means: diag(3, 8).
    expected = torch.diag_embed(x.new_tensor([[1 / 3, 1 / 2], [3.0, 2.0]]))
    layer = SPDBatchNormMean(2, momentum=1.0, rebias=rebias, dtype=x.dtype)

    if rebias:
        assert torch.allclose(layer.bias, torch.eye(2, dtype=x.dtype).unsqueeze(0))
    else:
        assert layer.bias is None
        assert list(layer.parameters()) == []

    with torch.no_grad():
        assert torch.allclose(layer(x), expected)
        layer.eval()
        assert torch.allclose(layer(x), expected)


@pytest.mark.parametrize("layer_class", [SPDBatchNormMean, SPDBatchNormMeanVar])
def test_spd_batch_norm_applies_assigned_bias(layer_class):
    """Both SPD normalizers must apply their enabled nonidentity bias."""
    layer = layer_class(2, dtype=torch.float64).eval()
    bias = torch.diag(torch.tensor([4.0, 9.0], dtype=torch.float64)).unsqueeze(0)

    with torch.no_grad():
        layer.bias = bias
        # The initial evaluation mean is identity, so identity input returns bias.
        output = layer(torch.eye(2, dtype=bias.dtype).unsqueeze(0))

    assert torch.allclose(output, bias)


def _make_spd(shape, dtype=torch.float64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    n = shape[-1]
    a = torch.randn(*shape, generator=generator, dtype=dtype)
    return a @ a.mT / n + 0.2 * torch.eye(n, dtype=dtype)


@pytest.mark.parametrize("bi_out", [None, [4]])
def test_green_state_dict_round_trip(bi_out):
    """Trained Green checkpoints must reload into a fresh model with matching eval outputs."""
    torch.manual_seed(0)
    model = Green(n_outputs=2, n_chans=6, n_freqs_init=4, bi_out=bi_out)
    x_train = torch.randn(4, 6, 128)
    x_eval = torch.randn(3, 6, 128)

    spd_dim = bi_out[-1] if bi_out is not None else 6
    expected_feat_dim = 4 * (spd_dim * (spd_dim + 1) // 2)
    renorm = model.proj[2]
    assert renorm.running_mean.shape == (expected_feat_dim,)
    ptr_before = renorm.running_mean.data_ptr()

    model.train()
    _ = model(x_train)
    # Per-band running mean is flattened statically across wavelet frequencies and updated in place.
    assert renorm.running_mean.shape == (expected_feat_dim,)
    assert renorm.running_mean.data_ptr() == ptr_before

    model.eval()
    expected = model(x_eval).detach()

    fresh = Green(n_outputs=2, n_chans=6, n_freqs_init=4, bi_out=bi_out)
    fresh.load_state_dict(model.state_dict(), strict=True)
    fresh.eval()
    actual = fresh(x_eval).detach()

    assert fresh.proj[2].running_mean.shape == renorm.running_mean.shape
    assert torch.allclose(actual, expected)


@pytest.mark.parametrize("shape", [(6, 5), (6, 3, 5)], ids=["2d", "3d"])
def test_batchrenorm_static_shape_and_inplace_updates(shape):
    """BatchReNorm keeps fixed (d,) running_mean updated in place across any leading dims."""
    layer = BatchReNorm(num_features=5, momentum=0.5, renorm=True, dtype=torch.float64)
    x1 = torch.randn(*shape, dtype=torch.float64)
    x2 = torch.randn(*shape, dtype=torch.float64)

    ptr_before = layer.running_mean.data_ptr()
    mean_before = layer.running_mean.clone()
    _ = layer(x1)
    _ = layer(x2)

    assert layer.running_mean.shape == (5,)
    assert layer.running_mean.data_ptr() == ptr_before
    assert not torch.allclose(layer.running_mean, mean_before)

    layer.eval()
    expected = layer(x2).detach()
    fresh = BatchReNorm(num_features=5, momentum=0.5, renorm=True, dtype=torch.float64)
    fresh.load_state_dict(layer.state_dict(), strict=True)
    fresh.eval()
    assert torch.allclose(fresh(x2).detach(), expected)


@pytest.mark.parametrize(
    "make_layer",
    [
        pytest.param(lambda n: SPDBatchNormMean(n, dtype=torch.float64), id="mean"),
        pytest.param(
            lambda n: SPDBatchNormMeanVar(n, dtype=torch.float64), id="meanvar"
        ),
        pytest.param(
            lambda n: SPDBatchNormHarmonic(n, dtype=torch.float64), id="harmonic"
        ),
        pytest.param(
            lambda n: SPDBatchNormBW(n, n_iter=1, dtype=torch.float64), id="bw"
        ),
        pytest.param(
            lambda n: SPDBatchNormCholesky(n, dtype=torch.float64), id="cholesky"
        ),
        pytest.param(
            lambda n: SPDBatchNormLie(n, metric="AIM", dtype=torch.float64),
            id="lie-AIM",
        ),
        pytest.param(
            lambda n: SPDBatchNormLie(n, metric="LEM", dtype=torch.float64),
            id="lie-LEM",
        ),
        pytest.param(
            lambda n: SPDBatchNormLie(n, metric="LCM", dtype=torch.float64),
            id="lie-LCM",
        ),
    ],
)
@pytest.mark.parametrize("shape", [(4, 3, 3), (4, 2, 3, 3)], ids=["3d", "4d"])
def test_spd_batchnorm_inplace_running_stats_and_checkpoint_roundtrip(
    make_layer, shape
):
    """Training mutates fixed-shape running stats in place from step 0 and checkpoints reload cleanly."""
    n = shape[-1]
    layer = make_layer(n)
    layer.train()
    x1 = _make_spd(shape, seed=1)
    x2 = _make_spd(shape, seed=2)

    mean_ptr = layer.running_mean.data_ptr()
    has_var = hasattr(layer, "running_var")
    var_ptr = layer.running_var.data_ptr() if has_var else None
    mean_before = layer.running_mean.clone()

    _ = layer(x1)
    _ = layer(x2)

    assert layer.running_mean.shape == (1, n, n)
    assert layer.running_mean.data_ptr() == mean_ptr
    assert not torch.allclose(layer.running_mean, mean_before)
    if has_var:
        assert layer.running_var.data_ptr() == var_ptr

    # Checkpoint round-trip into a fresh module
    layer.eval()
    expected = layer(x2).detach()
    fresh = make_layer(n)
    fresh.load_state_dict(layer.state_dict(), strict=True)
    fresh.eval()
    assert torch.allclose(fresh(x2).detach(), expected)


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_tangent_space_variance_complex_hermitian(dtype):
    """Complex Hermitian tangent matrices must yield real non-negative Frobenius dispersion."""
    v = torch.tensor(
        [
            [[1.0 + 0.0j, 5.0j], [-5.0j, 1.0 + 0.0j]],
            [[-1.0 + 0.0j, -5.0j], [5.0j, -1.0 + 0.0j]],
        ],
        dtype=dtype,
    )
    mean_v = torch.zeros_like(v[:1])
    var = tangent_space_variance(v, mean_v)
    expected = torch.linalg.matrix_norm(v - mean_v, ord="fro").square().mean()

    assert not var.is_complex()
    assert torch.allclose(var, expected)


@pytest.mark.parametrize(
    "layer_class",
    [
        SPDBatchNormMean,
        SPDBatchNormMeanVar,
        SPDBatchNormHarmonic,
        SPDBatchNormBW,
        SPDBatchNormCholesky,
        SPDBatchNormLie,
    ],
)
def test_training_needs_two_matrices(layer_class):
    """One matrix is centered at itself, so the output would not depend on it."""
    layer = layer_class(3)
    two_matrices = torch.diag_embed(torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    one_matrix = two_matrices[:1]
    statistics = {name: value.clone() for name, value in layer.named_buffers()}

    for batch in (one_matrix, two_matrices[:0]):
        with pytest.raises(ValueError, match="at least 2 matrices"):
            layer(batch)
    for name, value in layer.named_buffers():  # refused before any update
        assert torch.equal(value, statistics[name])

    # Every leading dimension counts: here one trial with two matrices
    assert torch.isfinite(layer(two_matrices.unsqueeze(0))).all()
    assert torch.isfinite(layer.eval()(one_matrix)).all()
