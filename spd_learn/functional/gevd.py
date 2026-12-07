# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
r"""Generalized-eigendecomposition (GEVD) forward and backpropagation rules for AIRM.

Implements the unified GEVD framework for SPD manifold operations under the
Affine-Invariant Riemannian Metric (AIRM), following
:cite:p:`congedo2026newlook` and ``ChainRulesSPD.jl``
:cite:p:`congedo2026chainrulesspd`.

Given strictly SPD :math:`P \in \mathcal{S}_{++}^n` and symmetric
:math:`Q \in \mathcal{S}^n`, Cholesky reduction :math:`P = L L^\top`,
:math:`L^{-1} Q L^{-\top} = U \Lambda U^\top` yields
:math:`A = (L U)^\top` and :math:`B = L^{-\top} U = A^{-1}` satisfying
:math:`P = A^\top A` and :math:`Q = A^\top \Lambda A` without explicit matrix
inversion. All core AIRM maps reduce to two generalized spectral functions:

- :math:`\varphi(f, P, Q) = P f(P^{-1} Q) = A^\top f(\Lambda) A`
  (Proposition 1; pullback: Proposition 2): geodesic, geometric mean, log map,
  and exp map.
- :math:`\psi(f, P, Q) = f(P^{-1} Q) = B f(\Lambda) A`
  (Corollary 1; pullback: Proposition 3): parallel transport
  :math:`\Gamma_{P \to Q}(V) = \operatorname{sym}(E^\top V E)` with
  :math:`E = \psi(\sqrt{\cdot}, P, Q)`.
"""

from contextlib import nullcontext
from typing import Callable, Optional, Tuple, Union

import torch

from torch.autograd import Function

from .backend import eigh, eigvalsh
from .loewner import (
    loewner_exp,
    loewner_generic,
    loewner_log,
    loewner_power,
    loewner_sqrt,
)
from .numerical import get_epsilon, safe_clamp_eigenvalues
from .utils import ensure_sym


_AUTOCAST_DEVICES = {"cpu", "cuda"}
try:
    with torch.autocast(device_type="mps", enabled=False):
        pass
    _AUTOCAST_DEVICES.add("mps")
except RuntimeError:
    pass


def _no_autocast(device: torch.device):
    """Disable autocast around GEVD matmuls so ``lam``, ``A``, ``B`` share one dtype."""
    if device.type in _AUTOCAST_DEVICES:
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _validate_matrix_pair(P: torch.Tensor, Q: torch.Tensor) -> None:
    if (
        P.ndim < 2
        or Q.ndim < 2
        or P.shape[-2] != P.shape[-1]
        or Q.shape[-2] != Q.shape[-1]
        or P.shape[-1] != Q.shape[-1]
    ):
        raise ValueError(
            "Expected square matrices with matching last dimensions, "
            f"got P.shape={tuple(P.shape)} and Q.shape={tuple(Q.shape)}."
        )


def _cholesky_reduce(
    P: torch.Tensor, Q: torch.Tensor, *, precond: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Reduce ``(P, Q)`` to ``C = L^{-1} Q L^{-T}`` with optional Jacobi scaling.

    Factors ``P`` before broadcasting against ``Q`` so a shared base point pays
    only a single Cholesky factorization.
    """
    _validate_matrix_pair(P, Q)
    P_sym, Q_sym = ensure_sym(P), ensure_sym(Q)
    d = d_inv = None
    if precond:
        # Jacobi diagonal congruence preconditioning (Appendix E.2)
        diag_floor = get_epsilon(P_sym.dtype, "eigval_sqrt")
        d_inv = P_sym.diagonal(dim1=-2, dim2=-1).clamp_min(diag_floor).sqrt()
        d = d_inv.reciprocal()
        P_sym = P_sym * d.unsqueeze(-1) * d.unsqueeze(-2)

    if (
        P_sym.is_cuda
        and not torch.compiler.is_compiling()
        and torch.cuda.is_current_stream_capturing()
    ):
        # A captured graph cannot copy Cholesky status to the host to raise an
        # exception. Invalidate only failed factors, including on later replays.
        L_p, info = torch.linalg.cholesky_ex(P_sym, check_errors=False)
        L_p = L_p.masked_fill((info != 0)[..., None, None], float("nan"))
    else:
        L_p = torch.linalg.cholesky(P_sym)
    batch_shape = torch.broadcast_shapes(P.shape[:-2], Q.shape[:-2])
    mat_shape = (*batch_shape, P.shape[-1], P.shape[-1])
    L = L_p.expand(mat_shape)
    Q_work = Q_sym.expand(mat_shape)
    if d is not None:
        assert d_inv is not None
        d = d.expand(*batch_shape, P.shape[-1])
        d_inv = d_inv.expand(*batch_shape, P.shape[-1])
        Q_work = Q_work * d.unsqueeze(-1) * d.unsqueeze(-2)

    X = torch.linalg.solve_triangular(L, Q_work, upper=False)
    C = ensure_sym(torch.linalg.solve_triangular(L.mT, X, upper=True, left=False))
    return L, C, d, d_inv


def _gevd(
    P: torch.Tensor,
    Q: torch.Tensor,
    *,
    precond: bool = False,
    compute_B: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Generalized eigendecomposition ``Q B = P B Λ`` with ``P = A^T A``, ``B = A^{-1}``."""
    L, C, d, d_inv = _cholesky_reduce(P, Q, precond=precond)
    lam, U = eigh(C)

    # Keep A = (L @ U)^T in the linalg work dtype even inside torch.autocast.
    with _no_autocast(L.device):
        A = (L @ U).mT
        if d_inv is not None:
            A = A * d_inv.unsqueeze(-2)

        B = None
        if compute_B:
            B = torch.linalg.solve_triangular(L.mT, U, upper=True)
            if d is not None:
                B = d.unsqueeze(-1) * B

    return lam, A, B


def _gevd_eigvals(
    P: torch.Tensor, Q: torch.Tensor, *, precond: bool = False
) -> torch.Tensor:
    """Compute generalized eigenvalues of ``(Q, P)`` without eigenvectors."""
    _, C, _, _ = _cholesky_reduce(P, Q, precond=precond)
    return eigvalsh(C)


def _phi_reconstruct(A: torch.Tensor, f_lam: torch.Tensor) -> torch.Tensor:
    with _no_autocast(A.device):
        return ensure_sym(A.mT @ (f_lam.to(dtype=A.dtype).unsqueeze(-1) * A))


def _psi_reconstruct(
    B: torch.Tensor, f_lam: torch.Tensor, A: torch.Tensor
) -> torch.Tensor:
    with _no_autocast(B.device):
        return (B * f_lam.to(dtype=B.dtype).unsqueeze(-2)) @ A


def _phi_Z_general(
    lam: torch.Tensor, f_lam: torch.Tensor, K: torch.Tensor
) -> torch.Tensor:
    """General Proposition 2 ``Z_ij = 0.5 * ((f_i + f_j) - (λ_i + λ_j) K_ij)``."""
    return 0.5 * (
        (f_lam.unsqueeze(-1) + f_lam.unsqueeze(-2))
        - (lam.unsqueeze(-1) + lam.unsqueeze(-2)) * K
    )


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
    with _no_autocast(A.device):
        J = ensure_sym(A @ grad_output.to(A.dtype) @ A.mT)
        grad_Q = (
            ensure_sym(B @ (K * J) @ B.mT).sum_to_size(Q_shape)
            if needs_grad_Q
            else None
        )
        grad_P = None
        if needs_grad_P:
            Z_eff = _phi_Z_general(lam, f_lam, K) if Z is None else Z
            grad_P = ensure_sym(B @ (Z_eff * J) @ B.mT).sum_to_size(P_shape)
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
    with _no_autocast(A.device):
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
    return safe_clamp_eigenvalues(lam, "eigval_log").log()


def _loewner_log_clamped(lam: torch.Tensor) -> torch.Tensor:
    return loewner_log(lam, threshold="eigval_log")


def _sqrt_clamped(lam: torch.Tensor) -> torch.Tensor:
    return safe_clamp_eigenvalues(lam, "eigval_sqrt").sqrt()


def _loewner_sqrt_clamped(lam: torch.Tensor) -> torch.Tensor:
    return loewner_sqrt(lam, threshold="eigval_sqrt")


def _sqrt_Z_clamped(
    lam: torch.Tensor, f_lam: torch.Tensor, K: torch.Tensor
) -> torch.Tensor:
    """Cancellation-free ``Z_ij = sqrt(λ_i λ_j) K_ij`` where unclamped."""
    threshold = get_epsilon(lam.dtype, "eigval_sqrt")
    Z_exact = (f_lam.unsqueeze(-1) * f_lam.unsqueeze(-2)) * K
    lo = torch.minimum(lam.unsqueeze(-1), lam.unsqueeze(-2))
    return torch.where(lo > threshold, Z_exact, _phi_Z_general(lam, f_lam, K))


def _power_Z_clamped(
    lam: torch.Tensor,
    f_lam: torch.Tensor,
    K: torch.Tensor,
    t_exp: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Cancellation-free ``Z_ij = -λ_i λ_j K_{t-1,ij}`` where unclamped.

    Avoids catastrophic cancellation in ``_phi_Z_general`` near ``t = 1`` and
    matches ``_sqrt_Z_clamped`` at ``t = 0.5``.
    """
    K_tm1 = loewner_power(lam, t_exp - 1.0, threshold=threshold)
    Z_exact = -(lam.unsqueeze(-1) * lam.unsqueeze(-2)) * K_tm1
    lo = torch.minimum(lam.unsqueeze(-1), lam.unsqueeze(-2))
    return torch.where(lo > threshold, Z_exact, _phi_Z_general(lam, f_lam, K))


# --- Unified autograd Functions ---


def _needs_grad(ctx, *indices: int) -> bool:
    """Check ``ctx.needs_input_grad`` safely (PyTorch 2.3 Dynamo cannot trace it)."""
    if torch.compiler.is_compiling():
        return True
    return any(ctx.needs_input_grad[i] for i in indices)


def _eval_loewner(ctx, lam: torch.Tensor, f_lam: torch.Tensor) -> torch.Tensor:
    if ctx.loewner_fn is not None:
        return ctx.loewner_fn(lam)
    return loewner_generic(lam, f_lam, ctx.deriv(lam))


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
        needs_grad = _needs_grad(ctx, 0, 1)
        lam, A, B = _gevd(P, Q, precond=precond, compute_B=needs_grad)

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
        K = _eval_loewner(ctx, lam, f_lam)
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
        needs_PQ = _needs_grad(ctx, 0, 1)
        needs_any = needs_PQ or _needs_grad(ctx, 2)
        lam, A, B = _gevd(P, Q, precond=precond, compute_B=needs_PQ)

        if isinstance(t, torch.Tensor):
            t_orig_shape = t.shape
            t_tensor = t.to(lam)
        else:
            # Fill on device so a scalar momentum needs no host transfer during capture.
            t_orig_shape = ()
            t_tensor = lam.new_full((), t)
        t_exp = t_tensor.unsqueeze(-1) if t_tensor.ndim > 0 else t_tensor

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
            ctx.t_is_tensor = isinstance(t, torch.Tensor)
            ctx.threshold = threshold
        return Y

    @staticmethod
    def backward(ctx, grad_output):
        lam, A, B, f_lam, t_exp = ctx.saved_tensors
        needs_P, needs_Q, needs_t = ctx.needs_input_grad[:3]

        if needs_P or needs_Q:
            K = loewner_power(lam, t_exp, threshold=ctx.threshold)
            Z = (
                _power_Z_clamped(lam, f_lam, K, t_exp, ctx.threshold)
                if needs_P
                else None
            )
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
                Z=Z,
            )
        else:
            grad_P, grad_Q = None, None
            with _no_autocast(A.device):
                J = ensure_sym(A @ grad_output.to(A.dtype) @ A.mT)

        grad_t = None
        if needs_t and ctx.t_is_tensor:
            diag_J = J.diagonal(dim1=-2, dim2=-1)
            # Match matrix_power: subgradient 0 at clamped eigenvalues.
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
        lam, A, B = _gevd(P, Q, precond=precond, compute_B=True)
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
        K = _eval_loewner(ctx, lam, f_lam)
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
        _validate_matrix_pair(P, V)
        V_shape, P_shape, Q_shape = V.shape, P.shape, Q.shape
        # Factor/solve (P, Q) independently of V so batched V reuses one GEVD.
        lam, A, B = _gevd(P, Q, precond=precond, compute_B=True)
        assert B is not None

        threshold = get_epsilon(lam.dtype, "eigval_sqrt")
        f_lam = lam.clamp(min=threshold).sqrt()
        E = _psi_reconstruct(B, f_lam, A)
        # sym(E^T V E) == E^T sym(V) E, so V does not need a separate sym copy in forward.
        with _no_autocast(E.device):
            Y = ensure_sym(E.mT @ V.to(E.dtype) @ E)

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
        with _no_autocast(E.device):
            grad_out = grad_output.to(E.dtype)
            grad_V = (
                ensure_sym(E @ grad_out @ E.mT).sum_to_size(ctx.V_shape)
                if needs_V
                else None
            )
            grad_P = grad_Q = None
            if needs_P or needs_Q:
                E_bar = (
                    ensure_sym(V.to(E.dtype)) @ E @ (grad_out + grad_out.mT)
                ).sum_to_size(E.shape)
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


class _GEVDAirmDistance(Function):
    """GEVD forward/backward for AIRM distance ``δ(P, Q) = ||log(Λ)||_2`` (Remark 1, Eq. 16)."""

    @staticmethod
    def forward(ctx, P: torch.Tensor, Q: torch.Tensor, precond: bool = False):
        P_shape, Q_shape = P.shape, Q.shape
        needs_grad = _needs_grad(ctx, 0, 1)
        if needs_grad:
            lam, _, B = _gevd(P, Q, precond=precond, compute_B=True)
            assert B is not None
        else:
            lam = _gevd_eigvals(P, Q, precond=precond)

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
        with _no_autocast(B.device):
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
        Strictly SPD matrix of shape ``(..., n, n)``.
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
    if (
        deriv is None
        and loewner_fn is None
        and torch.is_grad_enabled()
        and (P.requires_grad or Q.requires_grad)
    ):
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
        Strictly SPD matrix of shape ``(..., n, n)``.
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
    if (
        deriv is None
        and loewner_fn is None
        and torch.is_grad_enabled()
        and (P.requires_grad or Q.requires_grad)
    ):
        raise ValueError(
            "gevd_psi requires either `deriv` or `loewner_fn` when inputs require gradients."
        )
    return _GEVDPsi.apply(P, Q, fn, deriv, loewner_fn, precond)


def _gevd_log_map(
    P: torch.Tensor, Q: torch.Tensor, *, precond: bool = False
) -> torch.Tensor:
    return _GEVDPhi.apply(P, Q, _log_clamped, None, _loewner_log_clamped, None, precond)


def _gevd_exp_map(
    P: torch.Tensor, V: torch.Tensor, *, precond: bool = False
) -> torch.Tensor:
    return _GEVDPhi.apply(P, V, torch.exp, None, loewner_exp, None, precond)


def _gevd_geomean(
    P: torch.Tensor, Q: torch.Tensor, *, precond: bool = False
) -> torch.Tensor:
    return _GEVDPhi.apply(
        P, Q, _sqrt_clamped, None, _loewner_sqrt_clamped, _sqrt_Z_clamped, precond
    )


def _gevd_geodesic(
    P: torch.Tensor,
    Q: torch.Tensor,
    t: Union[float, torch.Tensor],
    *,
    precond: bool = False,
) -> torch.Tensor:
    return _GEVDGeodesic.apply(P, Q, t, precond)


def _gevd_airm_distance(
    P: torch.Tensor, Q: torch.Tensor, *, precond: bool = False
) -> torch.Tensor:
    return _GEVDAirmDistance.apply(P, Q, precond)


def _gevd_parallel_transport(
    V: torch.Tensor,
    P: torch.Tensor,
    Q: torch.Tensor,
    *,
    precond: bool = False,
) -> torch.Tensor:
    return _GEVDParallelTransport.apply(V, P, Q, precond)


__all__ = [
    "gevd_phi",
    "gevd_psi",
]
