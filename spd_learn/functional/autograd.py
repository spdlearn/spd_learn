# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
import torch

from .backend import _eigh
from .numerical import get_epsilon, get_loewner_threshold
from .utils import ensure_sym


def modeig_forward(X, applied_fct, *args):
    """Forward pass for the modified eigenvalue of a symmetric matrix.

    This function computes the forward pass for a function that modifies the
    eigenvalues of a symmetric matrix.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric matrix of shape `(..., n, n)`.
    applied_fct : callable
        Function to apply to the eigenvalues.
    *args : tuple
        Additional arguments for the applied function.

    Returns
    -------
    output : torch.Tensor
        Modified matrix after applying the function to the eigenvalues.
    s : torch.Tensor
        Eigenvalues of `X`.
    U : torch.Tensor
        Eigenvectors of `X`.
    s_modified : torch.Tensor
        Modified eigenvalues after applying the function.

    """
    s, U = _eigh(X)
    s_modified = applied_fct(s, *args)
    scaled = U * s_modified.to(dtype=X.dtype).unsqueeze(-2)
    if X.is_cuda:
        # Match the old diagonal-matmul layout. A different CUDA GEMM layout
        # can amplify float32 rounding differences in a chain of SPD layers.
        scaled = scaled.contiguous()
    output = scaled @ U.mT
    return output, s, U, s_modified


def modeig_backward(grad_output, s, U, s_modified, derivative, *args):
    """Backward pass for the modified eigenvalue of a symmetric matrix.

    This function computes the backward pass for a function that modifies the
    eigenvalues of a symmetric matrix using the Loewner matrix formulation.

    Parameters
    ----------
    grad_output : torch.Tensor
        Gradient of the loss with respect to the output.
    s : torch.Tensor
        Eigenvalues of the input matrix.
    U : torch.Tensor
        Eigenvectors of the input matrix.
    s_modified : torch.Tensor
        Modified eigenvalues after applying the function.
    derivative : callable
        Derivative of the applied function with respect to the eigenvalues.
    *args : tuple
        Additional arguments for the derivative of the applied function.

    Returns
    -------
    grad_input : torch.Tensor
        Gradient of the loss with respect to the input.

    Notes
    -----
    The Loewner matrix L is computed as:

    .. math::
        L_{ij} = \\begin{cases}
            \\frac{f(\\lambda_i) - f(\\lambda_j)}{\\lambda_i - \\lambda_j}
            & \\text{if } \\lambda_i \\neq \\lambda_j \\\\
            f'(\\lambda_i) & \\text{if } \\lambda_i = \\lambda_j
        \\end{cases}

    For numerical stability, we use an adaptive threshold for detecting
    "equal" eigenvalues that scales with the magnitude of the eigenvalues.
    """
    # Autocast may return a reduced-precision matrix while eigh runs in float32.
    grad_eigenbasis = U.mT @ ensure_sym(grad_output.to(U.dtype)) @ U
    return _modeig_backward(grad_eigenbasis, s, U, s_modified, derivative, *args)


def _modeig_backward(grad_eigenbasis, s, U, s_modified, derivative, *args):
    # Compute Loewner matrix with adaptive threshold
    denominator = s.unsqueeze(-1) - s.unsqueeze(-2)

    # Use adaptive threshold that scales with eigenvalue magnitude
    threshold = get_loewner_threshold(s)
    is_eq = denominator.abs() < threshold
    use_sparse_updates = s.device.type == "cpu" and not torch.compiler.is_compiling()
    if use_sparse_updates:
        denominator[is_eq] = 1.0

    # Case: sigma_i != sigma_j
    numerator = s_modified.unsqueeze(-1) - s_modified.unsqueeze(-2)

    # Case: sigma_i == sigma_j (use derivative instead)
    s_derivative = derivative(s, *args)
    if use_sparse_updates:
        numerator[is_eq] = (
            0.5 * (s_derivative.unsqueeze(-1) + s_derivative.unsqueeze(-2))[is_eq]
        )
        L = numerator / denominator
    else:
        equal_eigenvalue_derivative = 0.5 * (
            s_derivative.unsqueeze(-1) + s_derivative.unsqueeze(-2)
        )
        denominator.masked_fill_(is_eq, 1.0)
        L = torch.where(is_eq, equal_eigenvalue_derivative, numerator / denominator)

    return U @ (L * grad_eigenbasis) @ U.mT


def clamp_eigvals_func(X, threshold):
    """Clamps the eigenvalues of a symmetric matrix.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric matrix of shape `(..., n, n)`.
    threshold : float
        The threshold to clamp the eigenvalues.

    Returns
    -------
    torch.Tensor
        The matrix with clamped eigenvalues.
    """
    return modeig_forward(X, lambda eigvals: eigvals.clamp(min=threshold))[0]


def _matrix_log_threshold(dtype, clamp_min):
    threshold = get_epsilon(dtype, "eigval_log")
    return threshold if clamp_min is None else clamp_min.clamp_min(threshold)


def matrix_log_func(X, clamp_min=None):
    """Computes the matrix logarithm of a symmetric matrix.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric matrix of shape `(..., n, n)`.
    clamp_min : torch.Tensor, optional
        Additional scalar eigenvalue floor on the same device as `X`.

    Returns
    -------
    torch.Tensor
        The matrix logarithm of `X`.

    Notes
    -----
    Eigenvalues are clamped to ensure numerical stability when taking
    the logarithm. The threshold is dtype-aware.
    """
    threshold = _matrix_log_threshold(X.dtype, clamp_min)
    return modeig_forward(X, lambda eigvals: eigvals.clamp(min=threshold).log())[0]


def matrix_exp_func(X):
    """Computes the matrix exponential of a symmetric matrix.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric matrix of shape `(..., n, n)`.

    Returns
    -------
    torch.Tensor
        The matrix exponential of `X`.
    """
    return modeig_forward(X, lambda eigvals: eigvals.exp())[0]
