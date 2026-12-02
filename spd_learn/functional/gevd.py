# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
r"""Generalized-eigendecomposition (GEVD) forward and backpropagation rules for AIRM.

Implements the unified GEVD framework for SPD manifold operations under the
Affine-Invariant Riemannian Metric (AIRM), following
:cite:p:`congedo2026newlook` and ``ChainRulesSPD.jl``
:cite:p:`congedo2026chainrulesspd`.

Given :math:`P \in \mathcal{S}_{++}^n` and symmetric :math:`Q \in \mathcal{S}^n`,
Cholesky reduction :math:`P = L L^\top`,
:math:`L^{-1} Q L^{-\top} = U \Lambda U^\top` yields
:math:`A = (L U)^\top` and :math:`B = L^{-\top} U = A^{-1}` satisfying
:math:`P = A^\top A` and :math:`Q = A^\top \Lambda A` without explicit matrix
inversion. All core AIRM maps reduce to two generalized spectral functions:

- :math:`\varphi(f, P, Q) = P f(P^{-1} Q) = A^\top f(\Lambda) A` (Proposition 2):
  geodesic, geometric mean, log map, and exp map.
- :math:`\psi(f, P, Q) = f(P^{-1} Q) = B f(\Lambda) A` (Proposition 3):
  parallel transport :math:`\Gamma_{P \to Q}(V) = \operatorname{sym}(E^\top V E)`
  with :math:`E = \psi(\sqrt{\cdot}, P, Q)`.
"""

from typing import Callable, Optional, Tuple, Union

import torch

from torch.autograd import Function

from .loewner import (
    loewner_exp,
    loewner_generic,
    loewner_log,
    loewner_power,
    loewner_sqrt,
)
from .numerical import get_epsilon
from .utils import ensure_sym


def _gevd(
    P: torch.Tensor,
    Q: torch.Tensor,
    *,
    precond: bool = False,
    compute_B: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Generalized eigendecomposition ``Q B = P B Λ`` with ``P = A^T A``, ``B = A^{-1}``."""
    P_sym = ensure_sym(P)
    Q_sym = ensure_sym(Q)

    if precond:
        # Jacobi diagonal congruence preconditioning (Appendix E.2)
        diag_floor = get_epsilon(P_sym.dtype, "eigval_sqrt")
        d_inv = P_sym.diagonal(dim1=-2, dim2=-1).clamp_min(diag_floor).sqrt()
        d = d_inv.reciprocal()
        P_work = P_sym * d.unsqueeze(-1) * d.unsqueeze(-2)
        Q_work = Q_sym * d.unsqueeze(-1) * d.unsqueeze(-2)
    else:
        P_work, Q_work = P_sym, Q_sym

    L = torch.linalg.cholesky(P_work)
    X = torch.linalg.solve_triangular(L, Q_work, upper=False)
    C = ensure_sym(torch.linalg.solve_triangular(L.mT, X, upper=True, left=False))
    lam, U = torch.linalg.eigh(C)

    A = (L @ U).mT
    if precond:
        A = A * d_inv.unsqueeze(-2)

    B = None
    if compute_B:
        B = torch.linalg.solve_triangular(L.mT, U, upper=True)
        if precond:
            B = d.unsqueeze(-1) * B

    return lam, A, B


def _gevd_eigvals(
    P: torch.Tensor, Q: torch.Tensor, *, precond: bool = False
) -> torch.Tensor:
    """Compute generalized eigenvalues of ``(Q, P)`` without eigenvectors."""
    P_sym = ensure_sym(P)
    Q_sym = ensure_sym(Q)
    if precond:
        diag_floor = get_epsilon(P_sym.dtype, "eigval_sqrt")
        d = P_sym.diagonal(dim1=-2, dim2=-1).clamp_min(diag_floor).rsqrt()
        P_work = P_sym * d.unsqueeze(-1) * d.unsqueeze(-2)
        Q_work = Q_sym * d.unsqueeze(-1) * d.unsqueeze(-2)
    else:
        P_work, Q_work = P_sym, Q_sym
    L = torch.linalg.cholesky(P_work)
    X = torch.linalg.solve_triangular(L, Q_work, upper=False)
    C = ensure_sym(torch.linalg.solve_triangular(L.mT, X, upper=True, left=False))
    return torch.linalg.eigvalsh(C)


def _phi_reconstruct(A: torch.Tensor, f_lam: torch.Tensor) -> torch.Tensor:
    return ensure_sym(A.mT @ (f_lam.to(dtype=A.dtype).unsqueeze(-1) * A))


def _psi_reconstruct(
    B: torch.Tensor, f_lam: torch.Tensor, A: torch.Tensor
) -> torch.Tensor:
    return (B * f_lam.to(dtype=B.dtype).unsqueeze(-2)) @ A


def _gevd_phi_backward(
    grad_output: torch.Tensor,
    lam: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    f_lam: torch.Tensor,
    K: torch.Tensor,
    needs_grad_P: bool,
    needs_grad_Q: bool,
    P_shape: torch.Size,
    Q_shape: torch.Size,
    Z: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    """Pullback for ``φ(f, P, Q) = A^T f(Λ) A`` (Proposition 2)."""
    J = ensure_sym(A @ grad_output.to(A.dtype) @ A.mT)
    grad_Q = (
        ensure_sym(B @ (K * J) @ B.mT).sum_to_size(Q_shape) if needs_grad_Q else None
    )
    grad_P = None
    if needs_grad_P:
        if Z is None:
            Z = 0.5 * (
                (f_lam.unsqueeze(-1) + f_lam.unsqueeze(-2))
                - (lam.unsqueeze(-1) + lam.unsqueeze(-2)) * K
            )
        grad_P = ensure_sym(B @ (Z * J) @ B.mT).sum_to_size(P_shape)
    return grad_P, grad_Q, J


def _gevd_psi_backward(
    grad_output: torch.Tensor,
    lam: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    f_lam: torch.Tensor,
    K: torch.Tensor,
    needs_grad_P: bool,
    needs_grad_Q: bool,
    P_shape: torch.Size,
    Q_shape: torch.Size,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Pullback for ``ψ(f, P, Q) = B f(Λ) A`` (Proposition 3)."""
    J = A @ grad_output.to(A.dtype).mT @ B
    H = K * ensure_sym(J)
    grad_Q = ensure_sym(B @ H @ B.mT).sum_to_size(Q_shape) if needs_grad_Q else None
    grad_P = None
    if needs_grad_P:
        W = 0.25 * (J - J.mT) * (
            f_lam.unsqueeze(-2) - f_lam.unsqueeze(-1)
        ) - 0.5 * H * (lam.unsqueeze(-1) + lam.unsqueeze(-2))
        grad_P = ensure_sym(B @ W @ B.mT).sum_to_size(P_shape)
    return grad_P, grad_Q


# --- Specialized clamped scalar kernels shared by AIRM wrappers ---


def _log_clamped(lam: torch.Tensor) -> torch.Tensor:
    return lam.clamp(min=get_epsilon(lam.dtype, "eigval_log")).log()


def _loewner_log_clamped(lam: torch.Tensor) -> torch.Tensor:
    return loewner_log(lam, threshold=get_epsilon(lam.dtype, "eigval_log"))


def _sqrt_clamped(lam: torch.Tensor) -> torch.Tensor:
    return lam.clamp(min=get_epsilon(lam.dtype, "eigval_sqrt")).sqrt()


def _loewner_sqrt_clamped(lam: torch.Tensor) -> torch.Tensor:
    return loewner_sqrt(lam, threshold=get_epsilon(lam.dtype, "eigval_sqrt"))


def _sqrt_Z_clamped(
    lam: torch.Tensor, f_lam: torch.Tensor, K: torch.Tensor
) -> torch.Tensor:
    """Cancellation-free ``Z_ij = sqrt(λ_i λ_j) K_ij`` where unclamped."""
    threshold = get_epsilon(lam.dtype, "eigval_sqrt")
    Z_exact = (f_lam.unsqueeze(-1) * f_lam.unsqueeze(-2)) * K
    lo = torch.minimum(lam.unsqueeze(-1), lam.unsqueeze(-2))
    Z_general = 0.5 * (
        (f_lam.unsqueeze(-1) + f_lam.unsqueeze(-2))
        - (lam.unsqueeze(-1) + lam.unsqueeze(-2)) * K
    )
    return torch.where(lo > threshold, Z_exact, Z_general)


# --- Unified autograd Functions ---


def _needs_grad(ctx, *indices: int) -> bool:
    """Check ``ctx.needs_input_grad`` safely (PyTorch 2.3 Dynamo cannot trace it)."""
    if torch.compiler.is_compiling():
        return True
    return any(ctx.needs_input_grad[i] for i in indices)


class _GEVDPhi(Function):
    """Unified GEVD forward/backward for ``φ(f, P, Q) = A^T f(Λ) A``."""

    @staticmethod
    def forward(
        ctx,
        P: torch.Tensor,
        Q: torch.Tensor,
        fn: Callable[[torch.Tensor], torch.Tensor],
        deriv: Optional[Callable[[torch.Tensor], torch.Tensor]],
        loewner_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
        z_fn: Optional[
            Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
        ],
        precond: bool,
    ):
        P_shape, Q_shape = P.shape, Q.shape
        P_b, Q_b = torch.broadcast_tensors(P, Q)
        needs_grad = _needs_grad(ctx, 0, 1)
        lam, A, B = _gevd(P_b, Q_b, precond=precond, compute_B=needs_grad)

        f_lam = fn(lam)
        Y = _phi_reconstruct(A, f_lam)

        if needs_grad:
            assert B is not None
            ctx.save_for_backward(lam, A, B, f_lam)
            ctx.P_shape = P_shape
            ctx.Q_shape = Q_shape
            ctx.deriv = deriv
            ctx.loewner_fn = loewner_fn
            ctx.z_fn = z_fn
        return Y

    @staticmethod
    def backward(ctx, grad_output):
        lam, A, B, f_lam = ctx.saved_tensors
        K = (
            ctx.loewner_fn(lam)
            if ctx.loewner_fn is not None
            else loewner_generic(lam, f_lam, ctx.deriv(lam))
        )
        Z = (
            ctx.z_fn(lam, f_lam, K)
            if (ctx.z_fn is not None and ctx.needs_input_grad[0])
            else None
        )
        grad_P, grad_Q, _ = _gevd_phi_backward(
            grad_output,
            lam,
            A,
            B,
            f_lam,
            K,
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.P_shape,
            ctx.Q_shape,
            Z=Z,
        )
        return grad_P, grad_Q, None, None, None, None, None


class _GEVDGeodesic(Function):
    """GEVD forward/backward for ``φ(λ -> λ^t, P, Q)`` with optional learnable ``t``."""

    @staticmethod
    def forward(
        ctx,
        P: torch.Tensor,
        Q: torch.Tensor,
        t: Union[float, torch.Tensor],
        precond: bool = False,
    ):
        P_shape, Q_shape = P.shape, Q.shape
        P_b, Q_b = torch.broadcast_tensors(P, Q)

        t_is_tensor = isinstance(t, torch.Tensor)
        t_orig_shape = t.shape if isinstance(t, torch.Tensor) else ()
        t_tensor = torch.as_tensor(t, dtype=P_b.dtype, device=P_b.device)
        t_exp = t_tensor.unsqueeze(-1) if t_tensor.ndim > 0 else t_tensor

        needs_PQ = _needs_grad(ctx, 0, 1)
        needs_any = needs_PQ or _needs_grad(ctx, 2)
        lam, A, B = _gevd(P_b, Q_b, precond=precond, compute_B=needs_PQ)

        threshold = get_epsilon(lam.dtype, "eigval_power")
        f_lam = lam.clamp(min=threshold).pow(t_exp)
        Y = _phi_reconstruct(A, f_lam)

        if needs_any:
            B_saved = (
                B if B is not None else torch.empty(0, dtype=A.dtype, device=A.device)
            )
            ctx.save_for_backward(lam, A, B_saved, f_lam, t_exp)
            ctx.P_shape = P_shape
            ctx.Q_shape = Q_shape
            ctx.t_orig_shape = t_orig_shape
            ctx.t_is_tensor = t_is_tensor
            ctx.threshold = threshold
        return Y

    @staticmethod
    def backward(ctx, grad_output):
        lam, A, B, f_lam, t_exp = ctx.saved_tensors
        needs_P, needs_Q, needs_t = ctx.needs_input_grad[:3]

        if needs_P or needs_Q:
            K = loewner_power(lam, t_exp, threshold=ctx.threshold)
            grad_P, grad_Q, J = _gevd_phi_backward(
                grad_output,
                lam,
                A,
                B,
                f_lam,
                K,
                needs_P,
                needs_Q,
                ctx.P_shape,
                ctx.Q_shape,
            )
        else:
            grad_P, grad_Q = None, None
            J = ensure_sym(A @ grad_output.to(A.dtype) @ A.mT)

        grad_t = None
        if needs_t and ctx.t_is_tensor:
            diag_J = J.diagonal(dim1=-2, dim2=-1)
            log_lam = lam.clamp(min=ctx.threshold).log()
            term = torch.where(lam > ctx.threshold, f_lam * log_lam, 0.0)
            grad_t = (diag_J * term).sum(dim=-1).sum_to_size(ctx.t_orig_shape)

        return grad_P, grad_Q, grad_t, None


class _GEVDPsi(Function):
    """GEVD forward/backward for ``ψ(f, P, Q) = B f(Λ) A``."""

    @staticmethod
    def forward(
        ctx,
        P: torch.Tensor,
        Q: torch.Tensor,
        fn: Callable[[torch.Tensor], torch.Tensor],
        deriv: Optional[Callable[[torch.Tensor], torch.Tensor]],
        loewner_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
        precond: bool,
    ):
        P_shape, Q_shape = P.shape, Q.shape
        P_b, Q_b = torch.broadcast_tensors(P, Q)
        lam, A, B = _gevd(P_b, Q_b, precond=precond, compute_B=True)
        assert B is not None

        f_lam = fn(lam)
        Y = _psi_reconstruct(B, f_lam, A)

        if _needs_grad(ctx, 0, 1):
            ctx.save_for_backward(lam, A, B, f_lam)
            ctx.P_shape = P_shape
            ctx.Q_shape = Q_shape
            ctx.deriv = deriv
            ctx.loewner_fn = loewner_fn
        return Y

    @staticmethod
    def backward(ctx, grad_output):
        lam, A, B, f_lam = ctx.saved_tensors
        K = (
            ctx.loewner_fn(lam)
            if ctx.loewner_fn is not None
            else loewner_generic(lam, f_lam, ctx.deriv(lam))
        )
        grad_P, grad_Q = _gevd_psi_backward(
            grad_output,
            lam,
            A,
            B,
            f_lam,
            K,
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            ctx.P_shape,
            ctx.Q_shape,
        )
        return grad_P, grad_Q, None, None, None, None


class _GEVDParallelTransport(Function):
    """Fused GEVD forward/backward for AIRM parallel transport via ``ψ(sqrt, P, Q)``."""

    @staticmethod
    def forward(
        ctx,
        V: torch.Tensor,
        P: torch.Tensor,
        Q: torch.Tensor,
        precond: bool = False,
    ):
        V_shape, P_shape, Q_shape = V.shape, P.shape, Q.shape
        # Broadcast P, Q only with each other so batched V reuses one GEVD.
        P_b, Q_b = torch.broadcast_tensors(P, Q)
        lam, A, B = _gevd(P_b, Q_b, precond=precond, compute_B=True)
        assert B is not None

        threshold = get_epsilon(lam.dtype, "eigval_sqrt")
        f_lam = lam.clamp(min=threshold).sqrt()
        E = _psi_reconstruct(B, f_lam, A)
        # sym(E^T V E) == E^T sym(V) E, so V does not need a separate sym copy in forward.
        Y = ensure_sym(E.mT @ V @ E)

        if _needs_grad(ctx, 0, 1, 2):
            ctx.save_for_backward(lam, A, B, f_lam, E, V)
            ctx.V_shape = V_shape
            ctx.P_shape = P_shape
            ctx.Q_shape = Q_shape
            ctx.threshold = threshold
        return Y

    @staticmethod
    def backward(ctx, grad_output):
        lam, A, B, f_lam, E, V = ctx.saved_tensors
        needs_V, needs_P, needs_Q = ctx.needs_input_grad[:3]
        grad_out = grad_output.to(E.dtype)

        grad_V = (
            ensure_sym(E @ grad_out @ E.mT).sum_to_size(ctx.V_shape)
            if needs_V
            else None
        )
        grad_P = grad_Q = None
        if needs_P or needs_Q:
            E_bar = (ensure_sym(V) @ E @ (grad_out + grad_out.mT)).sum_to_size(E.shape)
            K = loewner_sqrt(lam, threshold=ctx.threshold)
            grad_P, grad_Q = _gevd_psi_backward(
                E_bar,
                lam,
                A,
                B,
                f_lam,
                K,
                needs_P,
                needs_Q,
                ctx.P_shape,
                ctx.Q_shape,
            )

        return grad_V, grad_P, grad_Q, None


# --- Public API and internal AIRM entry points ---


def gevd_phi(
    P: torch.Tensor,
    Q: torch.Tensor,
    fn: Callable[[torch.Tensor], torch.Tensor],
    deriv: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    *,
    loewner_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    precond: bool = False,
) -> torch.Tensor:
    r"""Generalized spectral function :math:`\varphi(f, P, Q) = P f(P^{-1} Q) = A^\top f(\Lambda) A`.

    Uses a single GEVD and Proposition 2 backpropagation from
    :cite:p:`congedo2026newlook` and ``ChainRulesSPD.jl``
    :cite:p:`congedo2026chainrulesspd`.

    Parameters
    ----------
    P : torch.Tensor
        SPD matrix of shape ``(..., n, n)``.
    Q : torch.Tensor
        Symmetric matrix broadcastable with ``P``.
    fn : callable
        Scalar function applied to generalized eigenvalues.
    deriv : callable, optional
        Derivative of ``fn`` (required for backward unless ``loewner_fn`` is set).
    loewner_fn : callable, optional
        Custom Loewner matrix builder ``loewner_fn(lam) -> K``.
    precond : bool, default=False
        Apply Jacobi diagonal congruence preconditioning (Appendix E.2).

    Returns
    -------
    torch.Tensor
        Symmetric matrix :math:`\varphi(f, P, Q)`.
    """
    if deriv is None and loewner_fn is None and (P.requires_grad or Q.requires_grad):
        raise ValueError(
            "gevd_phi requires either `deriv` or `loewner_fn` when inputs require gradients."
        )
    return _GEVDPhi.apply(P, Q, fn, deriv, loewner_fn, None, precond)


def gevd_psi(
    P: torch.Tensor,
    Q: torch.Tensor,
    fn: Callable[[torch.Tensor], torch.Tensor],
    deriv: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    *,
    loewner_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    precond: bool = False,
) -> torch.Tensor:
    r"""Auxiliary generalized spectral function :math:`\psi(f, P, Q) = f(P^{-1} Q) = B f(\Lambda) A`.

    Uses a single GEVD and Proposition 3 backpropagation from
    :cite:p:`congedo2026newlook` and ``ChainRulesSPD.jl``
    :cite:p:`congedo2026chainrulesspd`.

    Parameters
    ----------
    P : torch.Tensor
        SPD matrix of shape ``(..., n, n)``.
    Q : torch.Tensor
        Symmetric matrix broadcastable with ``P``.
    fn : callable
        Scalar function applied to generalized eigenvalues.
    deriv : callable, optional
        Derivative of ``fn`` (required for backward unless ``loewner_fn`` is set).
    loewner_fn : callable, optional
        Custom Loewner matrix builder ``loewner_fn(lam) -> K``.
    precond : bool, default=False
        Apply Jacobi diagonal congruence preconditioning (Appendix E.2).

    Returns
    -------
    torch.Tensor
        Matrix :math:`\psi(f, P, Q)` (in general non-symmetric).
    """
    if deriv is None and loewner_fn is None and (P.requires_grad or Q.requires_grad):
        raise ValueError(
            "gevd_psi requires either `deriv` or `loewner_fn` when inputs require gradients."
        )
    return _GEVDPsi.apply(P, Q, fn, deriv, loewner_fn, precond)


def gevd_log_map(
    P: torch.Tensor, Q: torch.Tensor, *, precond: bool = False
) -> torch.Tensor:
    """AIRM logarithmic map :math:`\\operatorname{Log}_P(Q) = \\varphi(\\log, P, Q)`."""
    return _GEVDPhi.apply(P, Q, _log_clamped, None, _loewner_log_clamped, None, precond)


def gevd_exp_map(
    P: torch.Tensor, V: torch.Tensor, *, precond: bool = False
) -> torch.Tensor:
    """AIRM exponential map :math:`\\operatorname{Exp}_P(V) = \\varphi(\\exp, P, V)`."""
    return _GEVDPhi.apply(P, V, torch.exp, None, loewner_exp, None, precond)


def gevd_geomean(
    P: torch.Tensor, Q: torch.Tensor, *, precond: bool = False
) -> torch.Tensor:
    """AIRM geometric mean :math:`P \\# Q = \\varphi(\\sqrt{\\cdot}, P, Q)`."""
    return _GEVDPhi.apply(
        P, Q, _sqrt_clamped, None, _loewner_sqrt_clamped, _sqrt_Z_clamped, precond
    )


def gevd_geodesic(
    P: torch.Tensor,
    Q: torch.Tensor,
    t: Union[float, torch.Tensor],
    *,
    precond: bool = False,
) -> torch.Tensor:
    """AIRM geodesic :math:`P \\#_t Q = \\varphi(\\lambda \\mapsto \\lambda^t, P, Q)`."""
    if not isinstance(t, torch.Tensor) and t == 0.5:
        return gevd_geomean(P, Q, precond=precond)
    return _GEVDGeodesic.apply(P, Q, t, precond)


class _GEVDAirmDistance(Function):
    """GEVD forward/backward for AIRM distance ``δ(P, Q) = ||log(Λ)||_2`` (Remark 1, Eq. 16)."""

    @staticmethod
    def forward(ctx, P: torch.Tensor, Q: torch.Tensor, precond: bool = False):
        P_shape, Q_shape = P.shape, Q.shape
        P_b, Q_b = torch.broadcast_tensors(P, Q)
        needs_grad = _needs_grad(ctx, 0, 1)
        if needs_grad:
            lam, _, B = _gevd(P_b, Q_b, precond=precond, compute_B=True)
            assert B is not None
        else:
            lam = _gevd_eigvals(P_b, Q_b, precond=precond)

        threshold = get_epsilon(lam.dtype, "eigval_log")
        lam_c = lam.clamp(min=threshold)
        log_lam = lam_c.log()
        dist = log_lam.square().sum(dim=-1).sqrt()

        if needs_grad:
            ctx.save_for_backward(lam, B, log_lam, dist)
            ctx.P_shape = P_shape
            ctx.Q_shape = Q_shape
            ctx.threshold = threshold
        return dist

    @staticmethod
    def backward(ctx, grad_output):
        lam, B, log_lam, dist = ctx.saved_tensors
        needs_P, needs_Q = ctx.needs_input_grad[:2]
        grad_out = grad_output.to(B.dtype)
        safe_dist = torch.where(dist > 0, dist, 1.0)
        scale = torch.where(dist > 0, grad_out / safe_dist, 0.0).unsqueeze(-1)
        w = torch.where(lam > ctx.threshold, log_lam, 0.0)

        grad_P = None
        if needs_P:
            coeff_P = -(scale * w).unsqueeze(-2)
            grad_P = ensure_sym((B * coeff_P) @ B.mT).sum_to_size(ctx.P_shape)

        grad_Q = None
        if needs_Q:
            coeff_Q = (scale * w / lam.clamp(min=ctx.threshold)).unsqueeze(-2)
            grad_Q = ensure_sym((B * coeff_Q) @ B.mT).sum_to_size(ctx.Q_shape)

        return grad_P, grad_Q, None


def gevd_airm_distance(
    P: torch.Tensor, Q: torch.Tensor, *, precond: bool = False
) -> torch.Tensor:
    """AIRM geodesic distance :math:`\\delta(P, Q) = \\|\\log(\\Lambda)\\|_2` (Remark 1)."""
    return _GEVDAirmDistance.apply(P, Q, precond)


def gevd_parallel_transport(
    V: torch.Tensor,
    P: torch.Tensor,
    Q: torch.Tensor,
    *,
    precond: bool = False,
) -> torch.Tensor:
    """AIRM parallel transport :math:`\\Gamma_{P \\to Q}(V)` via :math:`\\psi(\\sqrt{\\cdot}, P, Q)`."""
    return _GEVDParallelTransport.apply(V, P, Q, precond)


__all__ = [
    "gevd_airm_distance",
    "gevd_exp_map",
    "gevd_geodesic",
    "gevd_geomean",
    "gevd_log_map",
    "gevd_parallel_transport",
    "gevd_phi",
    "gevd_psi",
]
