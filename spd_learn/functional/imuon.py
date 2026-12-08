# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Intrinsic Muon directions on the affine-invariant SPD manifold."""

import torch

from .backend import eigh
from .gevd import _no_autocast, _validate_matrix_pair
from .utils import ensure_sym


@torch.no_grad()
def imuon_direction(
    X: torch.Tensor, egrad: torch.Tensor, *, norm: str = "spectral"
) -> torch.Tensor:
    r"""Compute the unit-radius iMuon direction at an SPD matrix.

    This is the maximizer in Algorithm 1 and Appendix F.4 of
    :cite:p:`li2026imuon`. With :math:`H=X^{1/2}(\nabla f)X^{1/2}`,
    the spectral direction is :math:`X^{1/2}\operatorname{sign}(H)X^{1/2}`.
    Take a descent step with ``exp_map_airm(X, direction, t=-lr)``.

    Parameters
    ----------
    X : torch.Tensor
        Real, strictly positive definite matrices of shape ``(..., n, n)``.
    egrad : torch.Tensor
        Euclidean gradient with respect to the entries of ``X``, with
        broadcastable batch dimensions. Only its symmetric part contributes.
    norm : {"spectral", "frobenius", "nuclear"}
        Norm that bounds the tangent step after whitening. Frobenius gives
        the normalized natural gradient. Nuclear selects one eigenvector
        with largest absolute eigenvalue.

    Returns
    -------
    torch.Tensor
        Symmetric tangent directions with the broadcast batch shape.
        A zero gradient gives a zero direction. The optimizer calculation
        runs without autograd history.

    Notes
    -----
    For :math:`X=LL^\top`, the Cholesky frame :math:`L^\top(\nabla f)L`
    differs from :math:`H` by an orthogonal change of basis. The spectral
    sign treats eigenvalues within ``n * eps * max(abs(eigenvalues))`` of
    zero as numerical zeros. At a tie the nuclear maximizer is nonunique.
    """
    if norm not in ("spectral", "frobenius", "nuclear"):
        raise ValueError(f"Unknown iMuon norm: {norm!r}")
    _validate_matrix_pair(X, egrad)
    if X.is_complex() or egrad.is_complex():
        raise ValueError("iMuon requires real SPD matrices and real gradients")

    with _no_autocast(X.device):
        L = torch.linalg.cholesky(ensure_sym(X))
        H = ensure_sym(L.mT @ ensure_sym(egrad) @ L)
        if norm == "frobenius":
            # Rescale first so squaring a very small or large gradient is safe.
            peak = H.abs().amax(dim=(-2, -1), keepdim=True)
            H = H / torch.where(peak == 0, 1.0, peak)
            Z = H / torch.linalg.matrix_norm(H, keepdim=True).clamp_min(1)
        else:
            values, vectors = eigh(H)
            if norm == "nuclear":
                index = values.abs().argmax(dim=-1, keepdim=True)
                column = index.unsqueeze(-2).expand_as(vectors[..., :1])
                q = L @ vectors.gather(-1, column)
                return values.gather(-1, index).sign().unsqueeze(-1) * (q @ q.mT)
            cutoff = values.abs().amax(dim=-1, keepdim=True) * (
                values.size(-1) * torch.finfo(values.dtype).eps
            )
            signs = torch.where(values.abs() > cutoff, values.sign(), 0.0)
            Z = (vectors * signs.unsqueeze(-2)) @ vectors.mT
        return ensure_sym(L @ Z @ L.mT)
