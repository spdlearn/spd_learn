# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
import torch

from .loewner import loewner_generic
from .numerical import get_epsilon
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
    s, U = torch.linalg.eigh(X)
    s_modified = applied_fct(s, *args)
    scaled = U * s_modified.to(dtype=X.dtype).unsqueeze(-2)
    if X.is_cuda:
        # Match the old diagonal-matmul layout. A different CUDA GEMM layout
        # can amplify float32 rounding differences in a chain of SPD layers.
        scaled = scaled.contiguous()
    output = scaled @ U.mT
    return output, s, U, s_modified


def modeig_backward(
    grad_output, s, U, s_modified, derivative, *args, loewner_matrix=None
):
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
        Ignored when ``loewner_matrix`` is provided.
    *args : tuple
        Additional arguments for the derivative of the applied function.
    loewner_matrix : torch.Tensor, optional
        Precomputed Loewner matrix of shape ``(..., n, n)`` (for example,
        from the cancellation-free formulas in :mod:`spd_learn.functional.loewner`
        following Appendix E.1 of :cite:p:`congedo2026newlook` and
        ``ChainRulesSPD.jl`` :cite:p:`congedo2026chainrulesspd`). When omitted,
        falls back to :func:`~spd_learn.functional.loewner.loewner_generic`.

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

    When ``loewner_matrix`` is not supplied, :func:`loewner_generic` uses
    :func:`~spd_learn.functional.get_loewner_threshold` by default, or the
    pairwise relative cutoff :math:`\\varepsilon^{1/3} \\max(|\\lambda_i|, |\\lambda_j|)`
    when ``numerical_config.loewner_cancellation_free`` is enabled
    (:cite:p:`congedo2026newlook`, ``ChainRulesSPD.jl``
    :cite:p:`congedo2026chainrulesspd`).
    """
    # Autocast may return a reduced-precision matrix while eigh runs in float32.
    grad_eigenbasis = U.mT @ ensure_sym(grad_output.to(U.dtype)) @ U
    return _modeig_backward(
        grad_eigenbasis,
        s,
        U,
        s_modified,
        derivative,
        *args,
        loewner_matrix=loewner_matrix,
    )


def _modeig_backward(
    grad_eigenbasis, s, U, s_modified, derivative, *args, loewner_matrix=None
):
    if loewner_matrix is None:
        s_derivative = derivative(s, *args)
        L = loewner_generic(s, s_modified, s_derivative)
    else:
        L = loewner_matrix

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
