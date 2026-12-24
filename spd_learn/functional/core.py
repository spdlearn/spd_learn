# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
import numbers
import warnings

from math import sqrt
from typing import Any

import torch

from torch.autograd import Function

from .autograd import (
    _matrix_log_threshold,
    _modeig_backward,
    modeig_backward,
    modeig_forward,
)
from .backend import dispatch_spectral
from .loewner import (
    loewner_exp,
    loewner_generic,
    loewner_inv_sqrt,
    loewner_log,
    loewner_power,
    loewner_sqrt,
)
from .numerical import get_epsilon, numerical_config
from .utils import ensure_sym


class SpectralOp:
    """Autograd spectral operator base with optional backend dispatch."""

    forward = staticmethod(Function.forward)
    backward = staticmethod(Function.backward)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._fn = type(
            cls.__name__,
            (Function,),
            {
                "__module__": cls.__module__,
                "forward": staticmethod(cls.forward),
                "backward": staticmethod(cls.backward),
            },
        )

    @classmethod
    def apply(cls, *args: Any, **kwargs: Any):
        res = dispatch_spectral(cls.__name__, *args, **kwargs)
        return cls._fn.apply(*args, **kwargs) if res is NotImplemented else res


def softplus(s):
    """
    Scaled SoftPlus function.
    It is scaled so that: f(0) = 1, f(x) -> 0 as x -> -inf and
    f'(x) -> 1 as x -> +inf

    Parameters
    ----------
    s : torch.Tensor
        Scalar or array of scalars.

    Returns
    -------
    torch.Tensor
        SoftPlus of s
    """
    # A scalar base preserves pow's rounding without copying a tensor to CUDA.
    return torch.log2(1.0 + torch.pow(2.0, s))


def inv_softplus(s):
    """
    Inverse of the scaled SoftPlus function

    Parameters
    ----------
    s : torch.Tensor
        Scalar or array of scalars.

    Returns
    -------
    torch.Tensor
        Inverse of SoftPlus of s
    """
    return torch.log2(torch.pow(2.0, s) - 1.0)


class matrix_softplus(SpectralOp):
    r"""
    Matrix (scaled) SoftPlus of a symmetric matrix.
    It is scaled so that: f(0) = 1, f(x) -> 0 as x -> -inf and
    f'(x) -> 1 as x -> +inf.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric matrix of shape `(..., n, n)`.

    Returns
    -------
    torch.Tensor
        Matrix SoftPlus of `X`.
    """

    @staticmethod
    def applied_fct(s):
        return softplus(s)

    @staticmethod
    def derivative(s):
        return 1.0 / (1.0 + torch.pow(2.0, -s))

    @staticmethod
    def forward(ctx, X):
        output, s, U, s_modified = modeig_forward(X, matrix_softplus.applied_fct)
        ctx.save_for_backward(s, U, s_modified)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        s, U, s_modified = ctx.saved_tensors
        return modeig_backward(
            grad_output, s, U, s_modified, matrix_softplus.derivative
        )


class matrix_inv_softplus(SpectralOp):
    r"""
    Matrix inverse (scaled) SoftPlus of a symmetric matrix.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric matrix of shape `(..., n, n)`.

    Returns
    -------
    torch.Tensor
        Matrix inverse SoftPlus of `X`.
    """

    @staticmethod
    def applied_fct(s):
        return inv_softplus(s)

    @staticmethod
    def derivative(s):
        return 1.0 / (1.0 - torch.pow(2.0, -s))

    @staticmethod
    def forward(ctx, X):
        output, s, U, s_modified = modeig_forward(X, matrix_inv_softplus.applied_fct)
        ctx.save_for_backward(s, U, s_modified)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        s, U, s_modified = ctx.saved_tensors
        return modeig_backward(
            grad_output, s, U, s_modified, matrix_inv_softplus.derivative
        )


class matrix_log(SpectralOp):
    r"""Matrix logarithm of a symmetric matrix.

    This function computes the matrix logarithm of a symmetric matrix.
    Given a SPD matrix :math:`X`, its eigendecomposition is computed as:

    .. math::

        X = U \Lambda U^{T}

    where :math:`U` is an orthogonal matrix of eigenvectors and :math:`\Lambda`
    is a diagonal matrix of positive eigenvalues.

    The matrix logarithm is then defined as:

    .. math::

        \log(X) = U \log(\Lambda) U^{T}

    This approach is central to the Log-Euclidean framework on SPD manifolds,
    where operations such as distance computation and averaging are performed
    in the vector space after applying the matrix logarithm.

    This class adapts the backpropagation according to the chain rule
    :cite:p:`ionescu2015matrix`, :cite:p:`huang2017riemannian`, using the
    cancellation-free Loewner matrix formulation of :cite:p:`congedo2026newlook`
    and ``ChainRulesSPD.jl`` :cite:p:`congedo2026chainrulesspd`.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric matrix of shape `(..., n, n)`.
    clamp_min : torch.Tensor, optional
        Additional scalar eigenvalue floor on the same device as `X`.
        Gradients are computed for `X`.

    Returns
    -------
    torch.Tensor
        Matrix logarithm of `X`.

    Notes
    -----
    Clamping warnings are skipped for non-CPU inputs (except CUDA inputs not
    requiring gradients) to avoid host synchronization during training. CPU
    inputs and detached CUDA inputs retain the diagnostic when
    ``warn_on_clamp=True``.

    See Also
    --------
    :class:`matrix_exp` : Inverse operation, maps back to SPD manifold.
    :func:`log_euclidean_distance` : Distance using matrix logarithm.
    :func:`log_euclidean_mean` : Mean under Log-Euclidean metric.
    :class:`~spd_learn.modules.LogEig` : Neural network layer using matrix logarithm.
    :class:`~spd_learn.functional.log_cholesky.cholesky_log` : Alternative via Cholesky decomposition.
    """

    @staticmethod
    def applied_fct(s, clamp_min=None):
        threshold = _matrix_log_threshold(s.dtype, clamp_min)
        return s.clamp(min=threshold).log()

    @staticmethod
    def derivative(s, clamp_min=None):
        threshold = _matrix_log_threshold(s.dtype, clamp_min)
        # Zero clamped eigenvalues while letting NaN derivatives propagate.
        return torch.where(s <= threshold, 0.0, s.reciprocal())

    @staticmethod
    def forward(ctx, X, clamp_min=None):
        output, s, U, s_modified = modeig_forward(X, matrix_log.applied_fct, clamp_min)
        threshold = get_epsilon(s.dtype, "eigval_log")
        # Custom Function.forward runs with grad mode disabled, even during
        # training. Input gradient requirements are available on the context.
        if (
            numerical_config.warn_on_clamp
            and not torch.compiler.is_compiling()
            and (s.device.type == "cpu" or (s.is_cuda and not ctx.needs_input_grad[0]))
        ):
            min_eigenvalue = s.min()
            if clamp_min is not None:
                min_eigenvalue = min_eigenvalue.clamp_min(clamp_min)
            if threshold > min_eigenvalue:
                warnings.warn(
                    f"Eigenvalue clamping occurred in matrix_log: threshold "
                    f"({threshold:.2e}) > min eigenvalue ({min_eigenvalue:.2e}). "
                    f"This might lead to inaccurate results.",
                    UserWarning,
                )
        ctx.save_for_backward(s, U, s_modified, clamp_min)
        ctx.loewner_cancellation_free = numerical_config.loewner_cancellation_free
        return output

    @staticmethod
    def backward(ctx, grad_output):
        s, U, s_modified, clamp_min = ctx.saved_tensors
        L = (
            loewner_log(s, threshold=_matrix_log_threshold(s.dtype, clamp_min))
            if ctx.loewner_cancellation_free
            else None
        )
        grad_X = modeig_backward(
            grad_output,
            s,
            U,
            s_modified,
            matrix_log.derivative,
            clamp_min,
            loewner_matrix=L,
        )
        return grad_X, None

    @classmethod
    def apply(cls, X, clamp_min=None):
        return super().apply(X) if clamp_min is None else cls._fn.apply(X, clamp_min)


class matrix_exp(SpectralOp):
    r"""Matrix exponential of a symmetric matrix.

    This function computes the matrix exponential of a symmetric matrix.
    For each symmetric matrix :math:`X`, the matrix exponential is computed
    via eigenvalue decomposition:

    .. math::
        X = U \Lambda U^\top

    .. math::
        \exp(X) = U \exp(\Lambda) U^\top

    where :math:`\Lambda` is the diagonal matrix of eigenvalues and :math:`U`
    is the matrix of eigenvectors. The exponential is applied element-wise to
    the eigenvalues.

    This function is used to map matrices back to the SPD manifold after
    operations have been performed in the vector space using the matrix
    logarithm. Backpropagation uses the cancellation-free exponential Loewner
    matrix of :cite:p:`congedo2026newlook` and ``ChainRulesSPD.jl``
    :cite:p:`congedo2026chainrulesspd`.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric matrix of shape `(..., n, n)`.

    Returns
    -------
    torch.Tensor
        Matrix exponential of `X`.

    See Also
    --------
    :class:`matrix_log` : Inverse operation, maps SPD to tangent space.
    :func:`log_euclidean_mean` : Mean under Log-Euclidean metric uses exp/log.
    :class:`~spd_learn.modules.ExpEig` : Neural network layer using matrix exponential.
    :class:`~spd_learn.functional.log_cholesky.cholesky_exp` : Alternative via Cholesky decomposition.
    """

    @staticmethod
    def applied_fct(s):
        return s.exp()

    @staticmethod
    def derivative(s):
        return s.exp()

    @staticmethod
    def forward(ctx, X):
        output, s, U, s_modified = modeig_forward(X, matrix_exp.applied_fct)
        ctx.save_for_backward(s, U, s_modified)
        ctx.loewner_cancellation_free = numerical_config.loewner_cancellation_free
        return output

    @staticmethod
    def backward(ctx, grad_output):
        s, U, s_modified = ctx.saved_tensors
        L = loewner_exp(s) if ctx.loewner_cancellation_free else None
        return modeig_backward(
            grad_output, s, U, s_modified, matrix_exp.derivative, loewner_matrix=L
        )


class clamp_eigvals(SpectralOp):
    """Rectification of the eigenvalues of a symmetric matrix.

    This function computes the regularized matrix logarithm of a symmetric
    matrix `X`. It also adapts the backpropagation according to the chain
    rule :cite:p:`ionescu2015matrix`, :cite:p:`huang2017riemannian`.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric matrix of shape `(..., n, n)`.
    threshold : float
        Threshold for numerical stability.

    Returns
    -------
    torch.Tensor
        Regularized matrix.

    See Also
    --------
    :class:`~spd_learn.modules.ReEig` : Neural network layer using eigenvalue clamping.
    :class:`matrix_log` : Matrix logarithm (often used after clamping).
    """

    @staticmethod
    def applied_fct(s, threshold):
        return s.clamp(min=threshold)

    @staticmethod
    def applied_fct_complex(s, threshold):
        return clamp_complex(s, threshold)

    @staticmethod
    def derivative(s, threshold):
        return (s > threshold).to(dtype=s.dtype)

    @staticmethod
    def forward(ctx, X, threshold):
        if torch.is_complex(X):
            function_clamp = clamp_eigvals.applied_fct_complex
        else:
            function_clamp = clamp_eigvals.applied_fct

        output, s, U, s_modified = modeig_forward(X, function_clamp, threshold)
        ctx.save_for_backward(s, U, s_modified)
        ctx.threshold = threshold
        return output

    @staticmethod
    def backward(ctx, grad_output):
        s, U, s_modified = ctx.saved_tensors
        threshold = ctx.threshold
        return modeig_backward(
            grad_output, s, U, s_modified, clamp_eigvals.derivative, threshold
        ), None


class abs_eigvals(SpectralOp):
    """Absolute value of the eigenvalues of a symmetric matrix.

    This function applies the absolute value function to the eigenvalues of a
    symmetric matrix and returns the modified matrix.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric matrix of shape `(..., n, n)`.

    Returns
    -------
    torch.Tensor
        Modified matrix whose eigenvalues are `abs(eig(X))`.
    """

    @staticmethod
    def applied_fct(s):
        return s.abs()

    @staticmethod
    def derivative(s):
        return s.sign()

    @staticmethod
    def forward(ctx, X):
        output, s, U, s_modified = modeig_forward(X, abs_eigvals.applied_fct)
        ctx.save_for_backward(s, U, s_modified)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        s, U, s_modified = ctx.saved_tensors
        return modeig_backward(grad_output, s, U, s_modified, abs_eigvals.derivative)


class matrix_power(SpectralOp):
    """Computes the matrix power.

    This function computes the matrix power of a symmetric matrix `X` via
    Hermitian eigen decomposition.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric matrix of shape `(..., n, n)`.
    exponent : float or torch.Tensor
        Exponent broadcastable to the eigenvalues, with shape `(..., n)`.
        Use shape `(..., 1)` for one exponent per matrix. Python scalars
        are used directly, without creating a device tensor, to avoid a
        host-to-device copy.

    Returns
    -------
    torch.Tensor
        `X` raised to the power of `exponent`.

    Notes
    -----
    For numerical stability, eigenvalues are clamped to a minimum threshold
    before applying the power operation. This prevents NaN/Inf values for
    fractional or negative exponents with small eigenvalues. Backpropagation
    uses the cancellation-free power Loewner matrix of
    :cite:p:`congedo2026newlook` and ``ChainRulesSPD.jl``
    :cite:p:`congedo2026chainrulesspd`.

    See Also
    --------
    :class:`matrix_sqrt` : Special case with exponent 0.5.
    :class:`matrix_inv_sqrt` : Special case with exponent -0.5.
    :func:`~spd_learn.functional.airm_geodesic` : Uses matrix power for geodesics.
    """

    @staticmethod
    def applied_fct(s, exponent):
        threshold = get_epsilon(s.dtype, "eigval_power")
        return s.clamp(min=threshold).pow(exponent=exponent)

    @staticmethod
    def derivative(s, exponent):
        threshold = get_epsilon(s.dtype, "eigval_power")
        s_clamped = s.clamp(min=threshold)
        s_deriv = exponent * s_clamped.pow(exponent=exponent - 1.0)
        # pick subgradient 0 for clamped eigenvalues
        return torch.where(s <= threshold, 0.0, s_deriv)

    @staticmethod
    def forward(ctx, X, exponent):
        if isinstance(exponent, numbers.Real):
            exponent = float(exponent)
            ctx.exponent = exponent
            exponent_tensor = None
        else:
            exponent = torch.as_tensor(exponent, dtype=X.dtype, device=X.device)
            ctx.exponent = None
            exponent_tensor = exponent

        output, s, U, s_modified = modeig_forward(X, matrix_power.applied_fct, exponent)
        ctx.save_for_backward(s, U, s_modified, exponent_tensor)
        ctx.loewner_cancellation_free = numerical_config.loewner_cancellation_free
        return output

    @staticmethod
    def backward(ctx, grad_output):
        s, U, s_modified, exponent_tensor = ctx.saved_tensors
        exponent = exponent_tensor if exponent_tensor is not None else ctx.exponent

        needs_grad_X, needs_grad_exponent = ctx.needs_input_grad
        grad_out = grad_output.to(U.dtype)
        grad_eigenbasis = (
            U.mT @ (ensure_sym(grad_out) if needs_grad_X else grad_out) @ U
        )
        threshold = get_epsilon(s.dtype, "eigval_power")
        grad_X = None
        if needs_grad_X:
            # Cancellation-free formula applies when opted in and exponent is shared
            # across all eigenvalues of each matrix (scalar or trailing dim == 1).
            use_exact_loewner = ctx.loewner_cancellation_free and (
                exponent_tensor is None or exponent.ndim == 0 or exponent.shape[-1] == 1
            )
            L = (
                loewner_power(s, exponent, threshold=threshold)
                if use_exact_loewner
                else None
            )
            grad_X = _modeig_backward(
                grad_eigenbasis,
                s,
                U,
                s_modified,
                matrix_power.derivative,
                exponent,
                loewner_matrix=L,
            )

        grad_exponent = None
        if needs_grad_exponent:
            diag_G = grad_eigenbasis.diagonal(dim1=-2, dim2=-1)
            exp_g = s_modified * torch.log(s.clamp(min=threshold))
            # Match the X-gradient: subgradient 0 at clamped eigenvalues to prevent
            # exploding exponent gradients (e.g. tau^-0.5 * log(tau)) on near-singular inputs.
            exp_g = torch.where(s > threshold, exp_g, 0.0)
            grad_exponent = (diag_G * exp_g).sum_to_size(exponent.shape)

        return grad_X, grad_exponent


class matrix_sqrt(SpectralOp):
    """Matrix square root.

    This function computes the matrix square root of a symmetric positive
    definite matrix `X` via Hermitian eigen decomposition, with
    cancellation-free Loewner backpropagation
    :cite:p:`congedo2026newlook`, :cite:p:`congedo2026chainrulesspd`.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric positive definite matrix of shape `(..., n, n)`.

    Returns
    -------
    torch.Tensor
        Matrix square root of `X`.

    See Also
    --------
    :class:`matrix_sqrt_inv` : Computes both square root and inverse square root.
    :class:`matrix_inv_sqrt` : Computes only inverse square root.
    :func:`~spd_learn.functional.airm_geodesic` : Uses matrix square root for geodesics.
    :func:`~spd_learn.functional.bures_wasserstein_distance` : Uses matrix square root.
    """

    @staticmethod
    def applied_fct(s):
        threshold = get_epsilon(s.dtype, "eigval_sqrt")
        return s.clamp(min=threshold).sqrt()

    @staticmethod
    def derivative(s):
        threshold = get_epsilon(s.dtype, "eigval_sqrt")
        sder = s.rsqrt() * 0.5
        # pick subgradient 0 for clamped eigenvalues
        return torch.where(s <= threshold, 0.0, sder)

    @staticmethod
    def forward(ctx, X):
        output, s, U, s_modified = modeig_forward(X, matrix_sqrt.applied_fct)
        ctx.save_for_backward(s, U, s_modified)
        ctx.loewner_cancellation_free = numerical_config.loewner_cancellation_free
        return output

    @staticmethod
    def backward(ctx, grad_output):
        s, U, s_modified = ctx.saved_tensors
        L = (
            loewner_sqrt(s, threshold="eigval_sqrt")
            if ctx.loewner_cancellation_free
            else None
        )
        return modeig_backward(
            grad_output, s, U, s_modified, matrix_sqrt.derivative, loewner_matrix=L
        )


class matrix_inv_sqrt(SpectralOp):
    """Inverse matrix square root.

    This function computes the inverse of the matrix square root of a symmetric
    positive definite matrix `X` via Hermitian eigen decomposition, with
    cancellation-free Loewner backpropagation
    :cite:p:`congedo2026newlook`, :cite:p:`congedo2026chainrulesspd`.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric positive definite matrix of shape `(..., n, n)`.

    Returns
    -------
    torch.Tensor
        Inverse matrix square root of `X`.
    """

    @staticmethod
    def applied_fct(s):
        threshold = get_epsilon(s.dtype, "eigval_inv_sqrt")
        return s.clamp(min=threshold).rsqrt()

    @staticmethod
    def derivative(s):
        threshold = get_epsilon(s.dtype, "eigval_inv_sqrt")
        sder = -0.5 * s.pow(-1.5)
        # pick subgradient 0 for clamped eigenvalues
        return torch.where(s <= threshold, 0.0, sder)

    @staticmethod
    def forward(ctx, X):
        output, s, U, s_modified = modeig_forward(X, matrix_inv_sqrt.applied_fct)
        ctx.save_for_backward(s, U, s_modified)
        ctx.loewner_cancellation_free = numerical_config.loewner_cancellation_free
        return output

    @staticmethod
    def backward(ctx, grad_output):
        s, U, s_modified = ctx.saved_tensors
        L = (
            loewner_inv_sqrt(s, threshold="eigval_inv_sqrt")
            if ctx.loewner_cancellation_free
            else None
        )
        return modeig_backward(
            grad_output, s, U, s_modified, matrix_inv_sqrt.derivative, loewner_matrix=L
        )


class matrix_sqrt_inv(SpectralOp):
    """Matrix square root and inverse matrix square root.

    This function computes the matrix square root and its inverse for a
    symmetric positive definite matrix `X` via Hermitian eigen decomposition.

    Parameters
    ----------
    X : torch.Tensor
        Symmetric positive definite matrix of shape `(..., n, n)`.

    Returns
    -------
    torch.Tensor
        Matrix square root of `X`.
    torch.Tensor
        Inverse of the matrix square root of `X`.

    See Also
    --------
    :class:`matrix_sqrt` : Computes only matrix square root.
    :class:`matrix_inv_sqrt` : Computes only inverse square root.
    :func:`~spd_learn.functional.airm_geodesic` : Uses matrix sqrt/invsqrt for geodesics.
    :func:`parallel_transport_airm` : Uses matrix sqrt/invsqrt for transport.
    """

    @staticmethod
    def forward(ctx, X):
        output_sqrt, s, U, s_sqrt = modeig_forward(X, matrix_sqrt.applied_fct)
        s_invsqrt = matrix_inv_sqrt.applied_fct(s)
        scaled = U * s_invsqrt.to(dtype=X.dtype).unsqueeze(-2)
        if X.is_cuda:
            scaled = scaled.contiguous()
        output_invsqrt = scaled @ U.mT
        ctx.save_for_backward(s, U, s_sqrt, s_invsqrt)
        ctx.loewner_cancellation_free = numerical_config.loewner_cancellation_free
        return output_sqrt, output_invsqrt

    @staticmethod
    def backward(ctx, grad_output_sqrt, grad_output_invsqrt):
        s, U, s_sqrt, s_invsqrt = ctx.saved_tensors
        use_cf = ctx.loewner_cancellation_free
        total_eig = None
        for grad_out, s_mod, deriv_fn, loewner_fn, thresh in (
            (
                grad_output_sqrt,
                s_sqrt,
                matrix_sqrt.derivative,
                loewner_sqrt,
                "eigval_sqrt",
            ),
            (
                grad_output_invsqrt,
                s_invsqrt,
                matrix_inv_sqrt.derivative,
                loewner_inv_sqrt,
                "eigval_inv_sqrt",
            ),
        ):
            if grad_out is None:
                continue
            L = (
                loewner_fn(s, threshold=thresh)
                if use_cf
                else loewner_generic(s, s_mod, deriv_fn(s), cancellation_free=False)
            )
            term = L * (U.mT @ ensure_sym(grad_out.to(U.dtype)) @ U)
            total_eig = term if total_eig is None else total_eig + term
        if total_eig is None:
            return None
        return U @ total_eig @ U.mT


class matrix_polar(SpectralOp):
    r"""Orthogonal polar factor of a matrix.

    This function keeps the singular vectors of a matrix :math:`W` and sets
    its singular values to one. Given the thin singular value decomposition:

    .. math::

        W = U \Sigma V^\top

    the orthogonal polar factor is:

    .. math::

        W_{\perp} = U V^\top

    Unlike the other matrix functions, it does not need a symmetric matrix.

    Parameters
    ----------
    W : torch.Tensor
        Matrix of shape `(..., n, k)`.

    Returns
    -------
    torch.Tensor
        Orthogonal polar factor of `W`, with shape `(..., n, k)`.

    Notes
    -----
    Let :math:`G` be the gradient of the loss with respect to the output, and
    :math:`M = U^\top G V`. For :math:`n \geq k`, the gradient with respect to
    :math:`W` is:

    .. math::

        U K V^\top + (I - U U^\top) \, G V \Sigma^{-1} V^\top,
        \quad K_{ij} = \frac{M_{ij} - M_{ji}}{\sigma_i + \sigma_j}

    This is the derivative of the polar factor :cite:p:`gawlik2017iterative`
    applied to :math:`G`. For :math:`n < k`, the second term is
    :math:`U \Sigma^{-1} U^\top G \, (I - V V^\top)`. For a complex :math:`W`,
    the transposes and :math:`M_{ji}` are conjugated.

    The denominators are sums of singular values, so equal singular values are
    allowed. The gradient of :func:`torch.linalg.svd` divides by differences
    and is nan in that case.

    Singular values up to :math:`\sqrt{nk} \, \varepsilon \, \sigma_{\max}`
    count as zero, where :math:`\varepsilon` is the machine precision, and so do
    sums of two up to twice this level. A term that would divide by such a
    singular value or sum is set to zero.

    See Also
    --------
    :func:`orthogonal_polar_factor` : Function that applies this operator.
    :class:`matrix_inv_sqrt` : Inverse square root of a symmetric matrix.
    """

    @staticmethod
    def forward(ctx, W):
        U, s, Vh = torch.linalg.svd(W, full_matrices=False)
        ctx.save_for_backward(W, U, s, Vh)
        # For an infinite W, svd can return nan singular values with finite
        # singular vectors. Return nan too, not a factor that looks valid.
        is_finite = s.isfinite().all(dim=-1)[..., None, None]
        return torch.where(is_finite, U @ Vh, torch.nan)

    @staticmethod
    def backward(ctx, grad_output):
        W, U, s, Vh = ctx.saved_tensors
        if torch.is_grad_enabled():
            # create_graph=True: autograd treats the saved factors as constants.
            # Decompose W again, so that second derivatives see them change.
            U, s, Vh = torch.linalg.svd(W.to(U.dtype), full_matrices=False)
        # Not .mH: with it, torch.compile of PyTorch 2.3 and 2.4 mixes up U and Vh.
        Uh, V = U.adjoint(), Vh.adjoint()
        n_rows, n_cols = W.shape[-2:]

        # Autocast may return a reduced-precision matrix while svd runs in float32.
        grad_output = grad_output.to(U.dtype)
        grad_left_basis = Uh @ grad_output
        grad_singular_basis = grad_left_basis @ V  # M in the docstring

        # Singular values up to the noise level are rounding errors of svd. The usual
        # factor max(n, k) would also remove real ones for a very tall W. The root is
        # taken on a tensor: PyTorch 2.3 cannot compile the root of a dynamic size.
        sqrt_n_entries = s.new_full((), n_rows * n_cols).sqrt()
        noise_level = sqrt_n_entries * torch.finfo(s.dtype).eps * s[..., :1, None]
        pairwise_sums = s.unsqueeze(-1) + s.unsqueeze(-2)
        # Pick subgradient 0 where W is numerically rank deficient.
        inv_pairwise_sums = torch.where(
            pairwise_sums <= 2 * noise_level, 0.0, pairwise_sums.reciprocal()
        )

        # In the basis of the singular vectors, a symmetric change of W does not move
        # its polar factor: only the antisymmetric part of the gradient counts.
        antisymmetric_grad = grad_singular_basis - grad_singular_basis.mH
        grad_W = U @ (antisymmetric_grad * inv_pairwise_sums) @ Vh

        # A tall W can also move out of the span of U, and a wide W out of the span of
        # V. A square W cannot: there, this would only add rounding errors.
        inv_s = torch.where(s <= noise_level.squeeze(-1), 0.0, s.reciprocal())
        if n_rows > n_cols:
            grad_outside_U = grad_output - U @ grad_left_basis
            grad_W = grad_W + (grad_outside_U @ V * inv_s.unsqueeze(-2)) @ Vh
        elif n_rows < n_cols:
            grad_outside_V = grad_left_basis - grad_singular_basis @ Vh
            grad_W = grad_W + U @ (inv_s.unsqueeze(-1) * grad_outside_V)
        return grad_W


def sym_to_upper(X, preserve_norm=True, upper=True):
    r"""Vectorizes symmetric matrices by extracting triangular elements.

    This function extracts the upper (or lower) triangular elements of symmetric
    matrices. When ``preserve_norm=True`` (the default), a :math:`\sqrt{2}` scaling
    is applied to off-diagonal elements so that the Euclidean norm of the resulting
    vector equals the Frobenius norm of the original matrix:

    .. math::

        \|z\|_2 = \|V\|_F

    This norm-preserving property is essential for tangent-space machine learning,
    ensuring that distances computed in the vectorized Euclidean space correspond
    to intrinsic Riemannian distances on the manifold.

    When ``preserve_norm=False``, no scaling is applied and the raw triangular
    elements are extracted (equivalent to the classical ``vech`` operation).

    Parameters
    ----------
    X : torch.Tensor
        Symmetric matrices with shape `(..., n, n)`.
    preserve_norm : bool, default=True
        If True, applies sqrt(2) scaling to off-diagonal elements so that
        ``||vec(X)||_2 = ||X||_F``. If False, extracts raw triangular elements.
    upper : bool, default=True
        If True, extracts upper triangular elements. If False, extracts lower
        triangular elements.

    Returns
    -------
    torch.Tensor
        Vectorized triangular part with shape `(..., n(n+1)/2)`.

    See Also
    --------
    :func:`vec_to_sym` : Inverse operation, reconstructs symmetric matrix.
    :class:`~spd_learn.modules.LogEig` : Uses this vectorization after matrix log.

    References
    ----------
    See :cite:p:`barachant2013classification` for tangent space classification.

    Examples
    --------
    >>> import torch
    >>> X = torch.tensor([[1., 2.], [2., 3.]])
    >>> # With norm preservation (default)
    >>> v = sym_to_upper(X)  # [1., 2*sqrt(2), 3.]
    >>> # Without norm preservation
    >>> v_raw = sym_to_upper(X, preserve_norm=False)  # [1., 2., 3.]
    """
    assert X.ndim >= 2
    assert X.shape[-1] == X.shape[-2]
    res = dispatch_spectral("sym_to_upper", X, preserve_norm=preserve_norm, upper=upper)
    if res is not NotImplemented:
        return res
    ndim = X.shape[-1]

    if upper:
        ixs = torch.triu_indices(ndim, ndim, offset=0, device=X.device)
    else:
        ixs = torch.tril_indices(ndim, ndim, offset=0, device=X.device)

    x_vec = X[..., ixs[0], ixs[1]]

    if preserve_norm:
        # Fill the weights on-device and round sqrt(2) to the input dtype.
        multipliers = torch.ones_like(ixs[0], dtype=X.dtype)
        multipliers.masked_fill_(ixs[0] != ixs[1], sqrt(2))
        x_vec = x_vec * multipliers

    return x_vec


def vec_to_sym(x_vec, preserve_norm=True, upper=True):
    r"""Reconstructs symmetric matrices from vectorization.

    This function is the inverse of :func:`sym_to_upper`. It reconstructs
    symmetric matrices from their vectorized triangular representation.

    When ``preserve_norm=True``, the inverse :math:`1/\sqrt{2}` scaling is applied
    to off-diagonal elements to recover the original matrix values from a
    norm-preserving vectorization.

    When ``preserve_norm=False``, no scaling is applied (inverse of raw ``vech``).

    Parameters
    ----------
    x_vec : torch.Tensor
        Vectorized triangular matrices with shape `(..., n(n+1)/2)`.
    preserve_norm : bool, default=True
        If True, applies inverse sqrt(2) scaling to off-diagonal elements.
        If False, uses raw values without scaling.
    upper : bool, default=True
        If True, reconstructs from upper triangular representation.
        If False, reconstructs from lower triangular representation.

    Returns
    -------
    torch.Tensor
        Symmetric matrices with shape `(..., n, n)`.

    See Also
    --------
    :func:`sym_to_upper` : Forward operation, vectorizes symmetric matrices.
    :class:`~spd_learn.modules.ExpEig` : Maps tangent vectors back to SPD manifold.

    Examples
    --------
    >>> import torch
    >>> from spd_learn.functional import sym_to_upper, vec_to_sym
    >>> X = torch.tensor([[1., 2.], [2., 3.]])
    >>> v = sym_to_upper(X)
    >>> X_reconstructed = vec_to_sym(v)
    >>> torch.allclose(X, X_reconstructed)
    True
    """
    ndim = (sqrt(1 + 8 * x_vec.shape[-1]) - 1) / 2
    assert ndim == int(ndim)
    res = dispatch_spectral(
        "vec_to_sym", x_vec, preserve_norm=preserve_norm, upper=upper
    )
    if res is not NotImplemented:
        return res
    ndim = int(ndim)

    if upper:
        ixs = torch.triu_indices(ndim, ndim, offset=0, device=x_vec.device)
    else:
        ixs = torch.tril_indices(ndim, ndim, offset=0, device=x_vec.device)

    if upper:
        off_ixs = torch.triu_indices(ndim, ndim, offset=1, device=x_vec.device)
    else:
        off_ixs = torch.tril_indices(ndim, ndim, offset=-1, device=x_vec.device)

    X = torch.empty(
        (*x_vec.shape[:-1], ndim, ndim), device=x_vec.device, dtype=x_vec.dtype
    )
    X[..., ixs[0], ixs[1]] = x_vec

    if preserve_norm:
        # divide off-diagonal elements to undo norm-preserving scaling
        X[..., off_ixs[0], off_ixs[1]] /= sqrt(2)

    # Mirror to make symmetric
    X[..., off_ixs[1], off_ixs[0]] = X[..., off_ixs[0], off_ixs[1]]
    return X


def clamp_complex(x: torch.Tensor, min_mag: float) -> torch.Tensor:
    """Clamp the magnitude of a complex tensor `x` so that `|x[i]| >= min_mag`.

    `min_mag` can be a Python float or a real-valued `torch.Tensor`.

    Parameters
    ----------
    x : torch.Tensor
        Complex tensor.
    min_mag : float
        Minimum magnitude.

    Returns
    -------
    torch.Tensor
        Clamped complex tensor.
    """
    mag = x.abs()
    if isinstance(min_mag, torch.Tensor):
        if min_mag.is_complex():
            min_mag = min_mag.real
        min_mag = min_mag.to(mag.dtype)
    else:
        min_mag = float(min_mag)
    mag_clamped = mag.clamp(min=min_mag)
    safe_mag = mag.clamp(min=1e-12)
    return x * (mag_clamped / safe_mag)


def orthogonal_polar_factor(W: torch.Tensor) -> torch.Tensor:
    r"""Compute the orthogonal polar factor of a matrix.

    Projects a matrix onto the Stiefel manifold :math:`\text{St}(n, k)` via
    polar decomposition. The orthogonal polar factor is:

    .. math::

        W_{\perp} = W (W^\top W)^{-1/2}

    For a full-rank :math:`W`, this is the unique matrix with orthonormal
    columns that is closest to :math:`W` in Frobenius norm.

    Parameters
    ----------
    W : torch.Tensor
        Input matrix with shape `(..., n, k)` where `n >= k`.

    Returns
    -------
    torch.Tensor
        Orthogonal polar factor with shape `(..., n, k)` satisfying
        :math:`W_{\perp}^\top W_{\perp} = I_k`.

    Notes
    -----
    The factor is computed by :class:`matrix_polar` as :math:`U V^\top`, from
    the thin singular value decomposition :math:`W = U \Sigma V^\top`. Forming
    :math:`W^\top W` would square the condition number of :math:`W`.

    If :math:`W` is rank deficient, the factor is not unique: the result still
    has orthonormal columns, and undefined gradient terms are set to zero.
    Second derivatives need a full-rank :math:`W` with clearly distinct singular
    values, and eager mode: :func:`torch.compile` can drop them without an error.

    Examples
    --------
    >>> import torch
    >>> from spd_learn.functional import orthogonal_polar_factor
    >>> W = torch.randn(8, 4)
    >>> W_orth = orthogonal_polar_factor(W)
    >>> # Verify orthonormality
    >>> torch.allclose(W_orth.T @ W_orth, torch.eye(4), atol=1e-5)
    True

    See Also
    --------
    :class:`~spd_learn.functional.matrix_polar` : Operator behind this function.
    :func:`~spd_learn.init.stiefel_` : In-place Stiefel initialization.
    """
    return matrix_polar.apply(W)
