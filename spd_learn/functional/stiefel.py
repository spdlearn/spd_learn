# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
"""Updates of matrices with orthonormal columns, by matrix products only."""

import torch

from .utils import ensure_sym


def stiefel_tangent_projection(
    W: torch.Tensor, direction: torch.Tensor
) -> torch.Tensor:
    r"""Project a direction onto the tangent space of the Stiefel manifold.

    For a direction :math:`D` at a matrix :math:`W` with orthonormal columns:

    .. math::

        P_W(D) = D - W \operatorname{sym}(W^\top D),
        \quad \operatorname{sym}(A) = \tfrac{1}{2}(A + A^\top)

    Applied to a Euclidean gradient, it gives the Riemannian gradient for the
    Euclidean metric. Landing methods also apply it where the columns are only
    nearly orthonormal; it is then no longer a projection.

    Parameters
    ----------
    W : torch.Tensor
        Real matrices with orthonormal columns, shape `(..., n, k)` with
        `n >= k`.
    direction : torch.Tensor
        Euclidean gradients or steps, shape `(..., n, k)`.

    Returns
    -------
    torch.Tensor
        Tangent directions at `W`, shape `(..., n, k)`.

    See Also
    --------
    :func:`stiefel_landing` : Move back to orthonormal columns.
    :func:`~spd_learn.functional.spd_egrad2rgrad` : Riemannian gradient on SPD matrices.
    """
    return direction - W @ ensure_sym(W.mT @ direction)


def stiefel_landing(W: torch.Tensor, step_size: float) -> torch.Tensor:
    r"""Move a matrix toward orthonormal columns, without a decomposition.

    This is one gradient step on :math:`\frac{1}{4}\|W^\top W - I\|_F^2`, the
    landing term of :cite:t:`ablin2022landing`:

    .. math::

        \phi(W) = W - \eta \, W (W^\top W - I)

    It is one part of the retraction-free optimizers PLADOS
    :cite:p:`li2027plados`, with :math:`\eta = 1/3`, and ProLand
    :cite:p:`zhou2027proland`, not either optimizer.

    Parameters
    ----------
    W : torch.Tensor
        Real matrices with full column rank, shape `(..., n, k)` with `n >= k`.
    step_size : float
        Step size :math:`\eta`, between 0 and 1.

    Returns
    -------
    torch.Tensor
        Updated matrices, shape `(..., n, k)`. A matrix with orthonormal columns
        does not move.

    Notes
    -----
    Repeated calls converge to :func:`orthogonal_polar_factor` of `W` when all its
    singular values are below :math:`\sqrt{1 + 1/\eta}`, which is 2 for
    :math:`\eta = 1/3`. Above this limit they can reach another matrix with
    orthonormal columns, and above :math:`\sqrt{1 + 2/\eta}` they diverge.

    See Also
    --------
    :func:`stiefel_tangent_projection` : Riemannian gradient for the update.
    :func:`orthogonal_polar_factor` : Closest matrix with orthonormal columns.

    Examples
    --------
    One update of a :class:`~spd_learn.modules.BiMap` weight:

    >>> import torch
    >>> import spd_learn.functional as spd
    >>> from spd_learn.modules import BiMap
    >>> layer = BiMap(8, 4, parametrized=False, init_method="stiefel")
    >>> layer(torch.linspace(0.1, 1, 8).diag()).square().sum().backward()
    >>> weight = layer.weight
    >>> with torch.no_grad():
    ...     gradient = spd.stiefel_tangent_projection(weight, weight.grad)
    ...     landed = spd.stiefel_landing(weight, step_size=1 / 3)
    ...     _ = weight.copy_(landed - 0.01 * gradient)
    """
    identity = torch.eye(W.shape[-1], dtype=W.dtype, device=W.device)
    return W - step_size * (W @ (W.mT @ W - identity))
