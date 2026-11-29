# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

import math

import pytest
import torch

from torch.nn import functional as F
from torch.testing import assert_close

from spd_learn.functional.wavelet import compute_gabor_wavelet
from spd_learn.modules import WaveletConv


@pytest.mark.parametrize("shape", [(2, 3, 61), (2, 2, 3, 61)])
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("padding,stride", [(0, 1), (2, 2), ("same", 1)])
@pytest.mark.parametrize("autocast_enabled", [False, True])
def test_wavelet_matches_complex_convolution(
    shape, dtype, complex_input, padding, stride, autocast_enabled
):
    """The real-input shortcut preserves outputs and all learnable gradients."""
    torch.manual_seed(19)
    real_dtype = torch.float64 if dtype == torch.complex128 else torch.float32
    layer = WaveletConv(
        kernel_width_s=0.11,
        foi_init=torch.tensor([2.0, 3.0], dtype=real_dtype),
        sfreq=100,
        padding=padding,
        stride=stride,
        dtype=dtype,
    )
    # A strided time view also checks non-contiguous real and complex inputs.
    x = torch.randn(*shape, dtype=dtype if complex_input else real_dtype)[..., ::2]
    x.requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast_enabled):
        actual = layer(x)
    kernels = compute_gabor_wavelet(
        layer.tt, layer.foi, layer.fwhm, sfreq=100, dtype=dtype
    )
    expected = F.conv1d(
        x.to(dtype).reshape(-1, 1, x.shape[-1]),
        kernels.unsqueeze(1),
        padding=padding,
        stride=stride,
    )
    if len(shape) == 3:
        expected = expected.reshape(shape[0], shape[1], 2, -1).swapaxes(1, 2)
    else:
        expected = expected.reshape(*shape[:-1], 2, -1).permute(0, 3, 2, 1, 4)
        expected = expected.flatten(-2)
    tolerance = 1e-10 if dtype == torch.complex128 else 2e-5
    assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    weights = torch.randn_like(actual.real)
    actual_grads = torch.autograd.grad(
        (actual.abs().square() * weights).mean(), (x, layer.foi, layer.fwhm)
    )
    expected_grads = torch.autograd.grad(
        (expected.abs().square() * weights).mean(), (x, layer.foi, layer.fwhm)
    )
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        assert_close(actual_grad, expected_grad, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize(
    "time_dtype,foi_dtype,width_dtype",
    [
        (torch.float32, torch.float32, torch.float32),
        (torch.float32, torch.float64, torch.float32),
        (torch.float64, torch.float32, torch.float64),
        (torch.float64, torch.float64, torch.float64),
    ],
)
@pytest.mark.parametrize("scale", ["oct", "none"])
def test_gabor_filterbank_matches_individual_filters(
    time_dtype, foi_dtype, width_dtype, scale
):
    tt = torch.linspace(-0.2, 0.2, 67, dtype=time_dtype)[1::2].requires_grad_()
    foi = torch.tensor([0.5, 1.8, 3.0], dtype=foi_dtype, requires_grad=True)
    width = torch.tensor([-0.5, -1.1, -1.7], dtype=width_dtype, requires_grad=True)
    actual = compute_gabor_wavelet(
        tt, foi, width, sfreq=128, scaling=scale, dtype=torch.complex128
    )
    filters = []
    for f, h in zip(2**foi, 2**width):
        z = (
            torch.exp(2j * math.pi * f * tt)
            * torch.exp(-4 * math.log(2) * tt**2 / h**2)
        ).to(torch.complex128)
        z = z / torch.linalg.vector_norm(z)
        if scale == "oct":
            z = z * (math.sqrt(2 / 128) * torch.sqrt(math.log(2) * f))
        filters.append(z)
    expected = torch.stack(filters)
    assert_close(actual, expected, atol=1e-7, rtol=2e-6)
    tangent = torch.complex(
        tt.detach().expand_as(actual.real).double(), torch.ones_like(actual.real)
    )
    ga = torch.autograd.grad(actual, (tt, foi, width), tangent)
    ge = torch.autograd.grad(expected, (tt, foi, width), tangent)
    for got, want in zip(ga, ge):
        assert_close(got, want, atol=3e-5, rtol=3e-5)
