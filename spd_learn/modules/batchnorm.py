# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause
import math

from typing import Optional

import torch

from torch import nn
from torch.nn.utils.parametrize import is_parametrized, register_parametrization

from ..functional import (
    airm_geodesic,
    ensure_sym,
    matrix_inv_sqrt,
    matrix_log,
    matrix_power,
    matrix_sqrt,
    mean_euclid,
    mean_harmonic,
    mean_poweuclid,
)
from ..functional.backend import use_kernel_forward_from_hub
from ..functional.batchnorm import (
    frechet_mean,
    spd_centering,
    spd_rebiasing,
    tangent_space_variance,
)
from ..functional.metrics import (
    bures_wasserstein_geodesic,
    bures_wasserstein_mean,
    cholesky_exp,
    cholesky_log,
)
from ..functional.numerical import numerical_config
from .manifold import PositiveDefiniteScalar, SymmetricPositiveDefinite


@use_kernel_forward_from_hub("SPDBatchNormMean")
class SPDBatchNormMean(nn.Module):
    r"""Riemannian Batch Normalization for SPD Matrices (Mean-only).

    This class implements the Riemannian Batch Normalization (RBN) layer for
    the Symmetric Positive Definite (SPD) manifold
    :cite:p:`brooks2019riemannian`.

    .. math::

       \tilde{P}_i = \mathcal{G}^{-\frac{1}{2}} P_i \mathcal{G}^{-\frac{1}{2}}

    where :math:`\mathcal{G}` is the Fréchet mean of the batch.

    Parameters
    ----------
    num_features : int
        The size of the SPD matrices (number of features).
    momentum : float, default=0.1
        Momentum factor for updating the running mean.
    rebias : bool, default=True
        If `True`, the layer rebases the data.
    n_iter : int, default=1
        Number of Karcher flow iterations to estimate the batch mean.

    Examples
    --------
    >>> import torch
    >>> from spd_learn.modules import SPDBatchNormMean
    >>> bn = SPDBatchNormMean(num_features=4, momentum=0.1)
    >>> X = torch.randn(8, 4, 4)
    >>> X = X @ X.mT + 0.1 * torch.eye(4)  # Make SPD
    >>> Y = bn(X)
    >>> Y.shape
    torch.Size([8, 4, 4])

    .. plot::
        :include-source:

        import torch
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.patches import Ellipse
        from spd_learn.modules import SPDBatchNormMean

        def spd_to_ellipse(spd_matrix, center=(0, 0), scale=1.0):
            eigvals, eigvecs = np.linalg.eigh(spd_matrix)
            width = 2 * np.sqrt(eigvals[1]) * scale
            height = 2 * np.sqrt(eigvals[0]) * scale
            angle = np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))
            return Ellipse(center, width, height, angle=angle)

        # Create batch of 2x2 SPD matrices
        torch.manual_seed(42)
        np.random.seed(42)
        batch_size = 6

        spd_batch = []
        for i in range(batch_size):
            scale = np.random.uniform(0.5, 2.0)
            angle = np.random.uniform(0, np.pi)
            R = np.array([[np.cos(angle), -np.sin(angle)],
                          [np.sin(angle), np.cos(angle)]])
            D = np.diag([scale, scale * np.random.uniform(0.3, 1.0)])
            S = R @ D @ D @ R.T
            spd_batch.append(S)

        X = torch.tensor(np.array(spd_batch), dtype=torch.float32)

        # Apply SPDBatchNormMean
        bn = SPDBatchNormMean(num_features=2, momentum=0.1, rebias=False)
        bn.train()
        Y = bn(X)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        colors = plt.cm.tab10(np.linspace(0, 1, batch_size))

        # Before normalization
        ax1 = axes[0]
        for i, S in enumerate(X.numpy()):
            ellipse = spd_to_ellipse(S, scale=0.5)
            ellipse.set_facecolor(colors[i])
            ellipse.set_alpha(0.6)
            ellipse.set_edgecolor('black')
            ax1.add_patch(ellipse)
        ax1.set_xlim(-3, 3)
        ax1.set_ylim(-3, 3)
        ax1.set_aspect('equal')
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0, color='k', linewidth=0.5)
        ax1.axvline(x=0, color='k', linewidth=0.5)
        ax1.set_title('Before SPDBatchNormMean', fontweight='bold')

        # After normalization
        ax2 = axes[1]
        for i, S in enumerate(Y.detach().numpy()):
            ellipse = spd_to_ellipse(S, scale=0.5)
            ellipse.set_facecolor(colors[i])
            ellipse.set_alpha(0.6)
            ellipse.set_edgecolor('black')
            ax2.add_patch(ellipse)
        identity = Ellipse((0, 0), 1, 1, facecolor='none',
                           edgecolor='red', linewidth=2, linestyle='--')
        ax2.add_patch(identity)
        ax2.set_xlim(-3, 3)
        ax2.set_ylim(-3, 3)
        ax2.set_aspect('equal')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0, color='k', linewidth=0.5)
        ax2.axvline(x=0, color='k', linewidth=0.5)
        ax2.set_title('After SPDBatchNormMean', fontweight='bold')

        plt.suptitle('SPDBatchNormMean: Riemannian Centering', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.show()
    """

    running_mean: torch.Tensor

    def __init__(
        self,
        num_features,
        momentum=0.1,
        rebias=True,
        n_iter=1,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.num_features = num_features
        self.momentum = momentum
        self.rebias = rebias
        self.n_iter = n_iter

        self.register_buffer(
            "running_mean",
            torch.empty(1, num_features, num_features, device=device, dtype=dtype),
        )

        self.bias = (
            nn.Parameter(
                torch.empty(1, num_features, num_features, device=device, dtype=dtype),
            )
            if rebias
            else None
        )

        self.reset_parameters()

        if self.bias is not None:
            register_parametrization(self, "bias", SymmetricPositiveDefinite())

    def reset_running_stats(self) -> None:
        self.running_mean.zero_()
        self.running_mean.diagonal(dim1=-2, dim2=-1).fill_(1.0)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.reset_running_stats()
        if self.bias is not None:
            # Initialize bias to identity matrix (will become zeros in tangent space)
            identity = torch.eye(
                self.num_features,
                device=self.running_mean.device,
                dtype=self.running_mean.dtype,
            ).unsqueeze(0)

            if is_parametrized(self, "bias"):
                self.bias = identity
            else:
                self.bias.copy_(identity)

    def _compute_batch_mean(self, input):
        X_flat = input.reshape(-1, self.num_features, self.num_features)
        return ensure_sym(frechet_mean(X_flat, max_iter=self.n_iter))

    def _update_running_mean(self, mean):
        new_mean = airm_geodesic(self.running_mean, mean, self.momentum)
        self.running_mean.copy_(new_mean.detach())

    def forward(self, input):
        """Forward pass of the Riemannian Batch Normalization layer.

        Parameters
        ----------
        input : torch.Tensor
            Input tensor of shape `(batch_size, ..., n, n)`, where each
            `n x n` slice is an SPD matrix and all leading dimensions share
            normalization statistics.

        Returns
        -------
        torch.Tensor
            Normalized tensor of the same shape as the input.

        """
        input = ensure_sym(input)
        if self.training:
            mean = self._compute_batch_mean(input)
            with torch.no_grad():
                self._update_running_mean(mean.detach())
        else:
            mean = ensure_sym(self.running_mean)

        mean_invsqrt = matrix_inv_sqrt.apply(mean)
        output = ensure_sym(spd_centering(input, mean_invsqrt))

        if self.bias is not None:
            bias_sqrt = matrix_sqrt.apply(ensure_sym(self.bias))
            output = ensure_sym(spd_rebiasing(output, bias_sqrt))

        return output


@use_kernel_forward_from_hub("SPDBatchNormMeanVar")
class SPDBatchNormMeanVar(nn.Module):
    r"""SPD Batch Normalization (Mean and Variance).

    This class implements the SPD Batch Normalization (SPDBN) layer for the
    Symmetric Positive Definite (SPD) manifold :cite:p:`kobler2022spd`.

    The normalization performs Riemannian centering via parallel transport under
    the affine-invariant Riemannian metric. Given a batch of SPD matrices
    :math:`\{P_i\}_{i=1}^N` with batch Fréchet mean :math:`\mathcal{G}`, samples
    are centered through:

    .. math::

        \tilde{P}_i = \Gamma_{\mathcal{G} \to I}(P_i) = \mathcal{G}^{-\frac{1}{2}} P_i \mathcal{G}^{-\frac{1}{2}}

    where :math:`\Gamma_{\mathcal{G} \to I}` represents parallel transport from
    :math:`\mathcal{G}` to the identity matrix :math:`I`. This is followed by
    dispersion normalization and an optional learnable re-biasing via a congruence
    transformation with learnable SPD matrix :math:`G`:

    .. math::

        \hat{P}_i = \Gamma_{I \to G}(\tilde{P}_i) = G^{\frac{1}{2}} \tilde{P}_i G^{\frac{1}{2}}

    This acts as a manifold-consistent analogue of Euclidean batch normalization,
    absorbing global covariance shifts and improving conditioning for subsequent
    tangent-space operations. The momentum-based estimator updates the running
    mean in a single pass, reducing the need for repeated Karcher iterations.
    Implementation follows Kobler et al.'s SPDMBN/SPDBN: Fréchet mean/variance
    on SPD and dispersion normalization with momentum running statistics.

    Parameters
    ----------
    num_features : int
        The size of the SPD matrices (number of features).
    momentum : float, default=0.1
        Momentum factor for updating the running mean.
    affine : bool, default=True
        If `True`, this module has learnable affine parameters.
    n_iter : int, default=1
        Number of Karcher flow iterations to estimate the batch mean.
    bias_requires_grad : bool, default=True
        If `True`, the bias parameter requires a gradient.
    weight_requires_grad : bool, default=True
        If `True`, the weight parameter requires a gradient.
    eps : float, optional
        A value added to the denominator for numerical stability.
        If None, uses the value from the unified numerical configuration.
        Default: None.

    See Also
    --------
    :class:`SPDBatchNormMean` : Mean-only Riemannian batch normalization from Brooks et al.
    :class:`BiMap` : Bilinear mapping layer often used before batch normalization.
    :class:`ReEig` : Eigenvalue rectification for numerical stability.
    :class:`LogEig` : Projects normalized SPD matrices to tangent space.
    :func:`~spd_learn.functional.log_euclidean_mean` : Computes the Log-Euclidean mean of SPD matrices.
    :func:`~spd_learn.functional.parallel_transport_airm` : Parallel transport under AIRM.

    Examples
    --------
    >>> import torch
    >>> from spd_learn.modules import SPDBatchNormMeanVar
    >>> bn = SPDBatchNormMeanVar(num_features=4, momentum=0.1)
    >>> X = torch.randn(8, 4, 4)
    >>> X = X @ X.mT + 0.1 * torch.eye(4)  # Make SPD
    >>> Y = bn(X)
    >>> Y.shape
    torch.Size([8, 4, 4])

    .. plot::
        :include-source:

        import torch
        import numpy as np
        import matplotlib.pyplot as plt
        from matplotlib.patches import Ellipse
        from spd_learn.modules import SPDBatchNormMeanVar

        def spd_to_ellipse(spd_matrix, center=(0, 0), scale=1.0):
            eigvals, eigvecs = np.linalg.eigh(spd_matrix)
            width = 2 * np.sqrt(eigvals[1]) * scale
            height = 2 * np.sqrt(eigvals[0]) * scale
            angle = np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))
            return Ellipse(center, width, height, angle=angle)

        # Create batch of 2x2 SPD matrices with different means
        torch.manual_seed(42)
        np.random.seed(42)
        batch_size = 6

        # Generate scattered SPD matrices
        spd_batch = []
        for i in range(batch_size):
            scale = np.random.uniform(0.5, 2.0)
            angle = np.random.uniform(0, np.pi)
            R = np.array([[np.cos(angle), -np.sin(angle)],
                          [np.sin(angle), np.cos(angle)]])
            D = np.diag([scale, scale * np.random.uniform(0.3, 1.0)])
            S = R @ D @ D @ R.T
            spd_batch.append(S)

        X = torch.tensor(np.array(spd_batch), dtype=torch.float32)

        # Apply SPDBatchNormMeanVar
        bn = SPDBatchNormMeanVar(num_features=2, momentum=0.1, affine=False)
        bn.train()
        Y = bn(X)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Before normalization
        ax1 = axes[0]
        colors = plt.cm.tab10(np.linspace(0, 1, batch_size))
        for i, S in enumerate(X.numpy()):
            ellipse = spd_to_ellipse(S, scale=0.5)
            ellipse.set_facecolor(colors[i])
            ellipse.set_alpha(0.6)
            ellipse.set_edgecolor('black')
            ax1.add_patch(ellipse)
        ax1.set_xlim(-3, 3)
        ax1.set_ylim(-3, 3)
        ax1.set_aspect('equal')
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0, color='k', linewidth=0.5)
        ax1.axvline(x=0, color='k', linewidth=0.5)
        ax1.set_title('Before SPDBatchNormMeanVar\n(Scattered)', fontweight='bold')

        # After normalization
        ax2 = axes[1]
        for i, S in enumerate(Y.detach().numpy()):
            ellipse = spd_to_ellipse(S, scale=0.5)
            ellipse.set_facecolor(colors[i])
            ellipse.set_alpha(0.6)
            ellipse.set_edgecolor('black')
            ax2.add_patch(ellipse)
        # Draw identity reference
        identity = Ellipse((0, 0), 1, 1, facecolor='none',
                           edgecolor='red', linewidth=2, linestyle='--')
        ax2.add_patch(identity)
        ax2.set_xlim(-3, 3)
        ax2.set_ylim(-3, 3)
        ax2.set_aspect('equal')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=0, color='k', linewidth=0.5)
        ax2.axvline(x=0, color='k', linewidth=0.5)
        ax2.set_title('After SPDBatchNormMeanVar\n(Centered at Identity)', fontweight='bold')

        # Eigenvalue comparison
        ax3 = axes[2]
        eigvals_before = [np.linalg.eigvalsh(s) for s in X.numpy()]
        eigvals_after = [np.linalg.eigvalsh(s) for s in Y.detach().numpy()]

        x_pos = np.arange(batch_size)
        width = 0.35
        ax3.bar(x_pos - width/2,
                [np.prod(e) for e in eigvals_before],
                width, label='Before (det)', color='#3498db', alpha=0.8)
        ax3.bar(x_pos + width/2,
                [np.prod(e) for e in eigvals_after],
                width, label='After (det)', color='#e74c3c', alpha=0.8)
        ax3.axhline(y=1.0, color='green', linestyle='--', linewidth=2, label='Identity det=1')
        ax3.set_xlabel('Sample index')
        ax3.set_ylabel('Determinant')
        ax3.set_title('Determinant Normalization', fontweight='bold')
        ax3.legend(fontsize=9)
        ax3.grid(True, alpha=0.3)

        plt.suptitle('SPDBatchNormMeanVar: Riemannian Batch Normalization', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.show()
    """

    running_mean: torch.Tensor
    running_var: torch.Tensor

    def __init__(
        self,
        num_features,
        momentum=0.1,
        affine=True,
        n_iter=1,
        bias_requires_grad=True,
        weight_requires_grad=True,
        eps=None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.num_features = num_features
        self.momentum = momentum
        self.affine = affine
        self.n_iter = n_iter
        self.bias_requires_grad = bias_requires_grad
        self.weight_requires_grad = weight_requires_grad
        # Use unified numerical config if eps not specified
        self.eps = eps if eps is not None else numerical_config.batchnorm_var_eps

        if device is None:
            device = torch.device("cpu")

        self.register_buffer(
            "running_mean",
            torch.empty(1, num_features, num_features, dtype=dtype, device=device),
        )
        self.register_buffer("running_var", torch.empty((), dtype=dtype, device=device))

        if self.affine:
            self.bias = nn.Parameter(
                torch.empty(1, num_features, num_features, dtype=dtype, device=device),
                requires_grad=bias_requires_grad,
            )
            # the weight is a scalar in log space
            self.weight = nn.Parameter(
                torch.empty((), dtype=dtype, device=device),
                requires_grad=weight_requires_grad,
            )
            self.reset_parameters()
            self.parametrize()
        else:
            self.register_buffer("bias", None)
            self.register_buffer("weight", None)
            self.reset_parameters()

    def reset_running_stats(self) -> None:
        self.running_mean.zero_()
        self.running_mean.diagonal(dim1=-2, dim2=-1).fill_(1.0)
        self.running_var.fill_(1.0)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.reset_running_stats()
        if self.affine:
            # Initialize bias to identity matrix (will become zeros in tangent space)
            identity = torch.eye(
                self.num_features,
                device=self.running_mean.device,
                dtype=self.running_mean.dtype,
            ).unsqueeze(0)

            if is_parametrized(self, "bias"):
                self.bias = identity
            else:
                self.bias.copy_(identity)

            # Initialize weight to 1.0 (will become 0 in log space)
            weight = self.running_var.new_ones(())
            if is_parametrized(self, "weight"):
                self.weight = weight
            else:
                self.weight.copy_(weight)

    def parametrize(self):
        register_parametrization(
            module=self,
            tensor_name="weight",
            parametrization=PositiveDefiniteScalar(),
        )
        register_parametrization(
            module=self,
            tensor_name="bias",
            parametrization=SymmetricPositiveDefinite(),
        )

    def forward(self, input):
        """Forward pass of the SPD Batch Normalization layer.

        Parameters
        ----------
        input : torch.Tensor
            Input tensor of shape `(batch_size, ..., n, n)`, where each
            `n x n` slice is an SPD matrix and all leading dimensions share
            normalization statistics.

        Returns
        -------
        torch.Tensor
            Normalized tensor of the same shape as the input.

        """
        input = ensure_sym(input)
        if self.training:
            input_flat = input.reshape(-1, self.num_features, self.num_features)
            batch_mean = ensure_sym(frechet_mean(input_flat, max_iter=self.n_iter))

            if input_flat.shape[0] > 1:
                # Scalar dispersion: mean squared Frobenius norm of log at the mean (a single scalar, not variance matrix)
                mean_inv_sqrt = matrix_inv_sqrt.apply(batch_mean)
                centered = ensure_sym(spd_centering(input_flat, mean_inv_sqrt))
                # Kobler et al. (Eq. 6): P2 L166-175
                tangent = matrix_log.apply(centered)
                # At the Fréchet mean, the tangent mean is zero (use zeros explicitly)
                tangent_ref = torch.zeros_like(tangent[:1])
                batch_var = tangent_space_variance(tangent, tangent_ref)
            else:
                # ponytail: one matrix has no dispersion, so reuse running_var. Centred
                # at itself, it becomes the identity for any input: use batch_size > 1
                batch_var = self.running_var.clone()

            norm_mean = batch_mean
            norm_var = batch_var
        else:
            norm_mean = ensure_sym(self.running_mean)
            norm_var = self.running_var

        # Kobler et al. (Eq. 10): P3 L241-250 — transport to identity (centering)
        mean_inv_sqrt = matrix_inv_sqrt.apply(norm_mean)
        output = ensure_sym(spd_centering(input, mean_inv_sqrt))

        # Kobler et al. (Eq. 10): P3 L241-250 — dispersion normalization (matrix power)
        output = ensure_sym(
            matrix_power.apply(
                output,
                (self.weight if self.weight is not None else 1.0)
                / (norm_var + self.eps).sqrt(),
            )
        )

        # Kobler et al. (Eq. 10): P3 L241-250 — re-bias via congruence at learnable mean
        if self.bias is not None:
            bias_sqrt = matrix_sqrt.apply(ensure_sym(self.bias))
            output = ensure_sym(spd_rebiasing(output, bias_sqrt))

        if self.training:
            with torch.no_grad():
                run_mean = airm_geodesic(
                    self.running_mean, batch_mean.detach(), self.momentum
                )
                self.running_mean.copy_(run_mean.detach())
                if input_flat.shape[0] > 1:
                    self.running_var.lerp_(
                        batch_var.detach().to(dtype=self.running_var.dtype),
                        self.momentum,
                    )

        return output


class BatchReNorm(nn.Module):
    """Batch Re-Normalization.

    This class implements Batch Re-Normalization, which is a variant of
    batch normalization that can be used in recurrent neural networks or as a
    Euclidean baseline for comparison with Riemannian batch normalization methods.

    Parameters
    ----------
    num_features : int
        The number of features in the input.
    momentum : float, default=0.9
        The momentum for the running mean and variance.
    rebias : bool, default=True
        If `True`, the layer has a learnable bias parameter.
    renorm : bool, default=False
        If `True`, the layer uses re-normalization.
    """

    running_mean: torch.Tensor

    def __init__(
        self,
        num_features,
        momentum=0.9,
        rebias=True,
        renorm=False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.num_features = num_features
        self.momentum = momentum
        self.rebias = rebias
        self.renorm = renorm

        self.register_buffer(
            "running_mean",
            torch.empty(num_features, device=device, dtype=dtype),
        )

        if self.rebias:
            self.bias = torch.nn.Parameter(
                torch.empty(num_features, device=device, dtype=dtype),
            )
        else:
            self.register_buffer("bias", None)
        self.reset_parameters()

    def reset_running_stats(self) -> None:
        self.running_mean.zero_()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.reset_running_stats()
        if self.rebias:
            self.bias.zero_()

    def forward(self, input):
        """Forward pass of the Batch Re-Normalization layer.

        Parameters
        ----------
        input : torch.Tensor
            Input tensor of shape `(batch_size, ..., d)`, where `d` is the
            number of features.

        Returns
        -------
        torch.Tensor
            Normalized tensor of the same shape as the input.
        """
        if self.training:
            dims = tuple(range(input.ndim - 1))
            mean = input.mean(dim=dims)
            with torch.no_grad():
                self.running_mean.lerp_(
                    mean.detach().to(dtype=self.running_mean.dtype), self.momentum
                )
        else:
            mean = self.running_mean

        if self.renorm:
            output = input - self.running_mean
        else:
            output = input - mean

        if self.bias is not None:
            output = output + self.bias

        return output


class SPDBatchNormHarmonic(SPDBatchNormMean):
    r"""Harmonic-Arithmetic Riemannian Batch Normalization for SPD Matrices.

    Implements the ARMAGNAC parametric batch normalization layer for
    Symmetric Positive Definite (SPD) manifolds
    :cite:p:`gallet2026armagnac,gallet2026batch`.

    Instead of iterative Karcher flow under the AIRM (as in
    :class:`SPDBatchNormMean`), ARMAGNAC replaces the Riemannian batch mean
    with a closed-form parametric geodesic interpolation between the batch
    harmonic mean and the batch arithmetic mean:

    .. math::

        \mathcal{M}_\alpha = \mathcal{H} \#_\alpha \mathcal{A}
        = \mathcal{H}^{1/2} \left(\mathcal{H}^{-1/2} \mathcal{A} \mathcal{H}^{-1/2}\right)^\alpha \mathcal{H}^{1/2}

    where :math:`\mathcal{A}` is the arithmetic mean across the batch and
    :math:`\mathcal{H}` is the harmonic mean:

    .. math::

        \mathcal{A} = \frac{1}{N} \sum_{i=1}^N X_i, \quad
        \mathcal{H} = \left( \frac{1}{N} \sum_{i=1}^N (X_i + \epsilon I)^{-1} \right)^{-1}

    Parameters
    ----------
    num_features : int
        The size of the SPD matrices (number of features).
    momentum : float, default=0.1
        Momentum factor for updating the running mean.
    alpha : float, default=0.5
        Initial value for the harmonic-arithmetic interpolation parameter
        :math:`\alpha \in (0, 1)`.
    learnable_alpha : bool, default=True
        If `True`, :math:`\alpha` is optimized via backpropagation.
    rebias : bool, default=True
        If `True`, re-biases the centered data with a learnable SPD matrix.
    eps : float, default=1e-5
        Small regularization constant added to matrices before inversion.
    device : Optional[torch.device], default=None
        Device on which to allocate parameters and buffers.
    dtype : Optional[torch.dtype], default=None
        Data type of parameters and buffers.
    """

    def __init__(
        self,
        num_features: int,
        momentum: float = 0.1,
        alpha: float = 0.5,
        learnable_alpha: bool = True,
        rebias: bool = True,
        eps: float = 1e-5,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        super().__init__(
            num_features=num_features,
            momentum=momentum,
            rebias=rebias,
            device=device,
            dtype=dtype,
        )
        self.initial_alpha = alpha
        self.learnable_alpha = learnable_alpha
        self.eps = eps

        logit_init = torch.tensor(
            math.log(alpha / (1.0 - alpha)), device=device, dtype=dtype
        )
        if learnable_alpha:
            self.alpha_logit = nn.Parameter(logit_init)
        else:
            self.register_buffer("alpha_logit", logit_init)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        super().reset_parameters()
        if hasattr(self, "alpha_logit"):
            self.alpha_logit.fill_(
                math.log(self.initial_alpha / (1.0 - self.initial_alpha))
            )

    def _compute_batch_mean(self, input: torch.Tensor) -> torch.Tensor:
        X_flat = ensure_sym(input.reshape(-1, self.num_features, self.num_features))
        eye = torch.eye(self.num_features, device=input.device, dtype=input.dtype)
        A = ensure_sym(mean_euclid(X_flat).unsqueeze(0))
        H = ensure_sym(mean_harmonic(X_flat + self.eps * eye).unsqueeze(0))
        return airm_geodesic(H, A, torch.sigmoid(self.alpha_logit))


class SPDBatchNormBW(SPDBatchNormMean):
    r"""Bures-Wasserstein Riemannian Batch Normalization for SPD Matrices.

    Implements Generalized Bures-Wasserstein Batch Normalization (GBWBN)
    :cite:p:`zhou2025gbwbn`.

    Parameters
    ----------
    num_features : int
        The size of the SPD matrices (number of features).
    momentum : float, default=0.1
        Momentum factor for updating the running mean.
    theta : float, default=1.0
        Power deformation parameter :math:`\theta > 0`.
    n_iter : int, default=3
        Number of fixed-point iterations for Bures-Wasserstein barycenter.
    rebias : bool, default=True
        If `True`, re-biases the centered data with a learnable SPD matrix.
    device : Optional[torch.device], default=None
        Device on which to allocate parameters and buffers.
    dtype : Optional[torch.dtype], default=None
        Data type of parameters and buffers.
    """

    def __init__(
        self,
        num_features: int,
        momentum: float = 0.1,
        theta: float = 1.0,
        n_iter: int = 3,
        rebias: bool = True,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__(
            num_features=num_features,
            momentum=momentum,
            rebias=rebias,
            n_iter=n_iter,
            device=device,
            dtype=dtype,
        )
        self.theta = theta

    def _compute_batch_mean(self, input: torch.Tensor) -> torch.Tensor:
        X_flat = ensure_sym(input.reshape(-1, self.num_features, self.num_features))
        if self.n_iter == 1:
            return ensure_sym(mean_poweuclid(X_flat, 0.5).unsqueeze(0))
        batch_mean = bures_wasserstein_mean(X_flat, max_iter=self.n_iter)
        return ensure_sym(batch_mean.reshape(1, self.num_features, self.num_features))

    def _update_running_mean(self, mean: torch.Tensor) -> None:
        new_mean = bures_wasserstein_geodesic(self.running_mean, mean, self.momentum)
        self.running_mean.copy_(new_mean.detach())

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass of Bures-Wasserstein Riemannian Batch Normalization."""
        input = ensure_sym(input)
        if self.theta != 1.0:
            input = ensure_sym(matrix_power.apply(input, self.theta))
        output = super().forward(input)
        if self.theta != 1.0:
            output = ensure_sym(matrix_power.apply(output, 1.0 / self.theta))
        return output


class SPDBatchNormCholesky(nn.Module):
    r"""Log-Cholesky Riemannian Batch Normalization for SPD Matrices.

    Implements Cholesky Batch Normalization (CBN) :cite:p:`zhou2025cbn`.

    Parameters
    ----------
    num_features : int
        The size of the SPD matrices (number of features).
    momentum : float, default=0.1
        Momentum factor for moving average of running mean and variance.
    rebias : bool, default=True
        If `True`, applies learnable affine scale and bias in Log-Cholesky space.
    eps : float, default=1e-6
        Numerical stability epsilon.
    device : Optional[torch.device], default=None
        Device on which to allocate parameters and buffers.
    dtype : Optional[torch.dtype], default=None
        Data type of parameters and buffers.
    """

    running_mean: torch.Tensor
    running_var: torch.Tensor

    def __init__(
        self,
        num_features: int,
        momentum: float = 0.1,
        rebias: bool = True,
        eps: float = 1e-6,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.num_features = num_features
        self.momentum = momentum
        self.rebias = rebias
        self.eps = eps

        self.register_buffer(
            "running_mean",
            torch.zeros(1, num_features, num_features, device=device, dtype=dtype),
        )
        self.register_buffer(
            "running_var",
            torch.ones(1, num_features, num_features, device=device, dtype=dtype),
        )

        if rebias:
            self.weight = nn.Parameter(
                torch.ones(1, num_features, num_features, device=device, dtype=dtype)
            )
            self.bias = nn.Parameter(
                torch.zeros(1, num_features, num_features, device=device, dtype=dtype)
            )
        else:
            self.register_buffer("weight", None)
            self.register_buffer("bias", None)

        self.reset_parameters()

    def reset_running_stats(self) -> None:
        self.running_mean.zero_()
        self.running_var.fill_(1.0)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.reset_running_stats()
        if self.weight is not None:
            self.weight.fill_(1.0)
        if self.bias is not None:
            self.bias.zero_()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass of Log-Cholesky Riemannian Batch Normalization."""
        eye = torch.eye(self.num_features, device=input.device, dtype=input.dtype)
        Z = cholesky_log.apply(ensure_sym(input) + self.eps * eye)

        if self.training:
            dims = tuple(range(Z.ndim - 2))
            mu_Z = Z.mean(dim=dims).reshape(1, self.num_features, self.num_features)
            with torch.no_grad():
                self.running_mean.lerp_(
                    mu_Z.detach().to(dtype=self.running_mean.dtype), self.momentum
                )
            if Z[..., 0, 0].numel() > 1:
                var_Z = (
                    Z.var(dim=dims, unbiased=False).reshape(
                        1, self.num_features, self.num_features
                    )
                    + self.eps
                )
                with torch.no_grad():
                    self.running_var.lerp_(
                        var_Z.detach().to(dtype=self.running_var.dtype), self.momentum
                    )
                norm_mean, norm_var = mu_Z, var_Z
            else:
                norm_mean, norm_var = mu_Z, self.running_var + self.eps
        else:
            norm_mean, norm_var = (
                self.running_mean,
                self.running_var.clamp(min=self.eps),
            )

        Z_hat = (Z - norm_mean) / torch.sqrt(norm_var)
        if self.weight is not None:
            Z_hat = Z_hat * self.weight
        if self.bias is not None:
            Z_hat = Z_hat + self.bias

        Z_tril = torch.tril(Z_hat)
        diag_Z = torch.diagonal(Z_tril, dim1=-2, dim2=-1).clamp(min=-20.0, max=20.0)
        Z_tril = Z_tril.tril(-1) + torch.diag_embed(diag_Z)
        return ensure_sym(cholesky_exp.apply(Z_tril))
