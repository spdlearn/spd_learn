# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
r"""Geometry-aware similarity of representations via pullback SPD metrics.

Implements Metric Similarity Analysis (MSA) and its spectral-ratio SPD
distance from :cite:p:`caycogajic2026geometry`. For a map
:math:`\varphi` from an :math:`m`-dimensional input manifold to a
hidden layer, the pullback metric in local coordinates is the SPD
matrix :math:`G(p) = J(p)^\top J(p)`, where :math:`J` is the Jacobian
of :math:`\varphi`. MSA compares two maps by averaging a distance
between their pullback metrics over the manifold. The default distance
is the paper's spectral ratio; any SPD distance implemented in
:mod:`spd_learn.functional` (AIRM, log-Euclidean, ...) can be used
instead, as suggested in Section 2 of the paper.

These are analysis tools, not differentiable layers: they are meant to
compare trained representations, typically in ``float64`` and under
``torch.no_grad()``.
"""

from typing import Callable, Optional, Union

import torch

from .gevd import _gevd_eigvals
from .metrics.affine_invariant import airm_distance
from .metrics.log_euclidean import log_euclidean_distance
from .utils import ensure_sym


def _generalized_eigvals(
    G: torch.Tensor, Gp: torch.Tensor, precond: bool
) -> torch.Tensor:
    """Generalized eigenvalues of ``G v = lambda Gp v``, clamped to be positive."""
    lam = _gevd_eigvals(ensure_sym(Gp), ensure_sym(G), precond=precond)
    floor = torch.finfo(lam.dtype).tiny if lam.is_floating_point() else 1e-300
    return lam.clamp_min(floor)


def spectral_ratio_distance(
    G: torch.Tensor, Gp: torch.Tensor, *, precond: bool = False
) -> torch.Tensor:
    r"""Spectral-ratio distance between SPD matrices (Definition 2.1).

    With generalized eigenvalues
    :math:`\lambda_1 \ge \dots \ge \lambda_m > 0` of
    :math:`G v = \lambda G' v`,

    .. math::

        d_{\mathrm{SR}}(G, G') = 1 - \sqrt{\lambda_m / \lambda_1} \in [0, 1].

    The distance is a bounded monotone reparametrization of the Hilbert
    projective metric, :math:`d_{\mathrm{SR}} = 1 - e^{-d_H/2}`. It is a
    pseudodistance on the SPD cone, invariant under rescaling
    :math:`G \mapsto sG` (:math:`s > 0`) and under congruence
    :math:`G \mapsto X^\top G X`, hence under changes of local
    coordinates. Only the two extreme generalized eigenvalues enter;
    in dimension :math:`m = 1` it is identically zero.

    Parameters
    ----------
    G, Gp : torch.Tensor
        SPD matrices with shape ``(..., m, m)``, broadcastable. ``Gp``
        must be strictly positive definite (it is Cholesky-factored).
    precond : bool, default=False
        Jacobi diagonal preconditioning of the GEVD reduction.

    Returns
    -------
    torch.Tensor
        Distances with shape ``(...)`` in :math:`[0, 1]`.

    See Also
    --------
    spectral_ratio_similarity, hilbert_distance, airm_distance,
    msa_distance

    References
    ----------
    See :cite:p:`caycogajic2026geometry` for more details.
    """
    lam = _generalized_eigvals(G, Gp, precond)
    ratio = lam.amin(dim=-1) / lam.amax(dim=-1)
    return 1.0 - ratio.clamp_min(0.0).sqrt()


def spectral_ratio_similarity(
    G: torch.Tensor, Gp: torch.Tensor, *, precond: bool = False
) -> torch.Tensor:
    r"""Spectral-ratio similarity :math:`1 - d_{\mathrm{SR}}(G, G') \in [0, 1]`."""
    return 1.0 - spectral_ratio_distance(G, Gp, precond=precond)


def hilbert_distance(
    G: torch.Tensor, Gp: torch.Tensor, *, precond: bool = False
) -> torch.Tensor:
    r"""Hilbert projective distance :math:`\log(\lambda_1 / \lambda_m) \ge 0`.

    Unbounded counterpart of :func:`spectral_ratio_distance`, built from
    the same generalized eigenvalues.
    """
    lam = _generalized_eigvals(G, Gp, precond)
    return (lam.amax(dim=-1) / lam.amin(dim=-1)).log()


_SPD_DISTANCES = {
    "spectral_ratio": spectral_ratio_distance,
    "hilbert": hilbert_distance,
    "airm": airm_distance,
    "log_euclidean": log_euclidean_distance,
}


def pullback_metric(
    fn: Callable[[torch.Tensor], torch.Tensor],
    points: torch.Tensor,
    *,
    jitter: float = 0.0,
) -> torch.Tensor:
    r"""Pullback metrics :math:`G(p) = J(p)^\top J(p)` at a set of points.

    Parameters
    ----------
    fn : callable
        Map from a single point ``(m,)`` to a representation ``(n,)``.
        For a batched ``nn.Module`` use a wrapper such as
        ``lambda p: model(p.unsqueeze(0)).squeeze(0)``.
    points : torch.Tensor
        Sample points with shape ``(N, m)``.
    jitter : float, default=0.0
        Added as ``jitter * I`` to each metric. Use a small positive
        value when the Jacobian can lose rank (dead units, ``m > n``),
        which would otherwise give a merely positive-semidefinite
        metric.

    Returns
    -------
    torch.Tensor
        Symmetric matrices with shape ``(N, m, m)``.
    """
    jac = torch.vmap(torch.func.jacrev(fn))(points)
    G = ensure_sym(jac.mT @ jac)
    if jitter:
        eye = torch.eye(G.shape[-1], dtype=G.dtype, device=G.device)
        G = G + jitter * eye
    return G


def _weighted_mean(
    values: torch.Tensor, weights: Optional[torch.Tensor]
) -> torch.Tensor:
    if weights is None:
        return values.mean()
    w = weights.to(dtype=values.dtype, device=values.device)
    return (w * values).sum() / w.sum()


def msa_distance(
    G1: torch.Tensor,
    G2: torch.Tensor,
    *,
    weights: Optional[torch.Tensor] = None,
    distance: Union[
        str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ] = "spectral_ratio",
) -> torch.Tensor:
    r"""MSA distance between two pullback-metric fields (Definition 2.3).

    Averages a pointwise SPD distance over samples, the Monte Carlo /
    cubature estimate of
    :math:`\frac{1}{\mathrm{Vol}_g(\mathcal{M})} \int d(G^1(p), G^2(p))`.

    Parameters
    ----------
    G1, G2 : torch.Tensor
        Metric fields with shape ``(N, m, m)`` at matched points.
    weights : torch.Tensor, optional
        Cubature weights with shape ``(N,)``; uniform if omitted.
    distance : str or callable, default="spectral_ratio"
        One of ``"spectral_ratio"``, ``"hilbert"``, ``"airm"``,
        ``"log_euclidean"``, or a callable ``(G, Gp) -> (...)``.
    """
    fn = _SPD_DISTANCES[distance] if isinstance(distance, str) else distance
    return _weighted_mean(fn(G1, G2), weights)


def msa_similarity(
    G1: torch.Tensor,
    G2: torch.Tensor,
    *,
    weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""MSA similarity :math:`1 - d_{\mathrm{MSA}}` with the spectral ratio."""
    return 1.0 - msa_distance(G1, G2, weights=weights, distance="spectral_ratio")


def metric_similarity_analysis(
    fn1: Callable[[torch.Tensor], torch.Tensor],
    fn2: Callable[[torch.Tensor], torch.Tensor],
    points: torch.Tensor,
    *,
    weights: Optional[torch.Tensor] = None,
    distance: Union[
        str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ] = "spectral_ratio",
    jitter: float = 0.0,
) -> torch.Tensor:
    r"""MSA distance between the representations of two maps.

    Convenience composition of :func:`pullback_metric` and
    :func:`msa_distance` (Algorithms 1–2 of the paper). The two maps
    may have different output dimensions; only their pullback metrics
    on the shared input points are compared.
    """
    G1 = pullback_metric(fn1, points, jitter=jitter)
    G2 = pullback_metric(fn2, points, jitter=jitter)
    return msa_distance(G1, G2, weights=weights, distance=distance)


__all__ = [
    "hilbert_distance",
    "metric_similarity_analysis",
    "msa_distance",
    "msa_similarity",
    "pullback_metric",
    "spectral_ratio_distance",
    "spectral_ratio_similarity",
]
