# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-gevd-loewner:

A New Look at the Riemannian Manifold of Positive Definite Matrices
===================================================================

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **TRANSACTIONS ON MACHINE LEARNING RESEARCH · 12/2026**

   **Marco Congedo** :sup:`1` · **Rajendra Bhatia** :sup:`2` · **Florent Bouchard** :sup:`3`

   | :sup:`1` GIPSA-lab, University Grenoble-Alpes, CNRS, Grenoble-INP (Grenoble, France)
   | :sup:`2` Department of Mathematics, Ashoka University (Sonipat, India)
   | :sup:`3` L2S, University Paris-Saclay, CNRS, CentraleSupélec (Gif-sur-Yvette, France)

   Paper: `OpenReview (txJmrkxLxk) <https://openreview.net/forum?id=txJmrkxLxk>`_ ·
   Julia reference: `ChainRulesSPD.jl <https://github.com/Marco-Congedo/ChainRulesSPD.jl>`_ (MIT) ·
   PyTorch API: :mod:`spd_learn.functional` (:func:`~spd_learn.functional.gevd_phi`,
   :func:`~spd_learn.functional.gevd_psi`, :func:`~spd_learn.functional.loewner_log`)

.. meta::
   :description: Work through the generalized eigenvalue decomposition and gradient formulas from Congedo, Bhatia and Bouchard's paper in SPD Learn.

.. grid:: 1 1 3 3
   :gutter: 3

   .. grid-item-card:: 1 GEVD
      :text-align: center

      One generalized eigenvalue decomposition replaces 2 symmetric eigendecompositions across all AIRM maps.

   .. grid-item-card:: 2 Pullbacks
      :text-align: center

      Two closed-form reverse-mode rules (:math:`\varphi` and :math:`\psi`) differentiate every core AIRM map.

   .. grid-item-card:: 0 Cutoffs
      :text-align: center

      Cancellation-free Loewner formulas hold :math:`\approx 10^{-16}` accuracy down to :math:`\delta = 10^{-15}`.

Riemannian neural networks operate on Symmetric Positive Definite (SPD)
covariance matrices under the Affine-Invariant Riemannian Metric (AIRM), whose
congruence invariance protects neuroimaging and brain-computer interface (BCI)
pipelines against linear sensor mixing.

Standard implementations treat each two-matrix AIRM operation separately. They
pay for two dense symmetric eigendecompositions (EVDs) per layer (and three
Loewner matrices in backpropagation) and lose precision whenever eigenvalues
cluster. Standard two-step SPD Batch Normalization is also often treated as
Riemannian parallel transport, even though the two maps differ in general.

Here, we walk through how :cite:t:`congedo2026newlook` (and its Julia
reference ``ChainRulesSPD.jl`` :cite:p:`congedo2026chainrulesspd`) addresses
these issues in :mod:`spd_learn`. We start by defining the five core AIRM
operations and checking that a single Cholesky-reduced generalized eigenvalue
decomposition (GEVD) preserves every symmetry of the metric. We then compare
standard SPD Batch Normalization against direct parallel transport, unpack the
two closed-form reverse-mode pullbacks, audit numerical stability under
clustered eigenvalues and multi-scale channels, and benchmark runtime in pure
PyTorch alongside our experimental companion package
`spd-ops <https://github.com/spdlearn/spd-ops>`_.
"""

import time

from contextlib import nullcontext, suppress
from decimal import Decimal, getcontext

import matplotlib.pyplot as plt
import numpy as np
import torch

from gevd_tutorial_utils import (
    enable_style,
    interactive_bn_transport_widget,
    interactive_geodesic_widget,
    interactive_invariance_widget,
    plot_grouped_bars,
    plot_series_comparison,
    style_axes,
)
from pyriemann.datasets import make_matrices

from spd_learn.functional import (
    NumericalContext,
    airm_distance,
    airm_geodesic,
    airm_geometric_mean,
    exp_map_airm,
    gevd_phi,
    gevd_psi,
    loewner_exp,
    loewner_log,
    loewner_power,
    loewner_sqrt,
    log_map_airm,
    matrix_exp,
    matrix_log,
    matrix_power,
    matrix_sqrt_inv,
    parallel_transport_airm,
)


spd_ops = None
with suppress(ImportError):
    import spd_ops
HAS_SPD_OPS = spd_ops is not None

enable_style()
_ = torch.manual_seed(42)


######################################################################
# 1. Core AIRM operations preserve congruence and inversion symmetries
# --------------------------------------------------------------------
#
# Before replacing classical matrix formulas, we need to state what they
# compute and which geometric symmetries must hold. For SPD matrices
# :math:`P, Q, S \in \spd`, a symmetric tangent vector :math:`\xi \in \syms`,
# and :math:`t \in [0, 1]`, five operations build the core AIRM layers in
# :mod:`spd_learn.functional`:
#
# .. list-table:: Core AIRM operations and their invariances (cf. Section 2, Table 1 of :cite:t:`congedo2026newlook`)
#    :header-rows: 1
#    :widths: 18 46 18 18
#
#    * - Operation
#      - Classical formula
#      - Congruence
#      - Inversion
#    * - Distance
#      - :math:`\delta_R(P, Q) = \|\log(P^{-1/2} Q P^{-1/2})\|_F`
#      - Invariant
#      - Invariant
#    * - Geodesic
#      - :math:`P \#_t Q = P^{1/2}(P^{-1/2} Q P^{-1/2})^t P^{1/2}`
#      - Equivariant
#      - Self-dual
#    * - Log map
#      - :math:`\Log{P}(Q) = P^{1/2}\log(P^{-1/2} Q P^{-1/2}) P^{1/2}`
#      - Equivariant
#      - No
#    * - Exp map
#      - :math:`\Exp{P}(\xi) = P^{1/2}\exp(P^{-1/2} \xi P^{-1/2}) P^{1/2}`
#      - Equivariant
#      - No
#    * - Parallel transport
#      - :math:`P_{P \to Q}(S) = (P^{-1}Q)^{\top/2} S (P^{-1}Q)^{1/2}`
#      - Equivariant
#      - Self-dual
#
# Under congruence (:math:`M \mapsto X^\top M X` for any invertible linear
# mixing :math:`X \in \mathrm{GL}(n)`), AIRM distance stays unchanged while
# the other four maps transform equivariantly:
# :math:`f(X^\top P X, X^\top Q X) = X^\top f(P, Q) X`. Under matrix
# inversion (:math:`M \mapsto M^{-1}`), distance is unchanged and geodesics
# and parallel transport are self-dual
# (:math:`P^{-1} \#_t Q^{-1} = (P \#_t Q)^{-1}` and
# :math:`P_{P^{-1} \to Q^{-1}}(S^{-1}) = P_{P \to Q}(S)^{-1}`), whereas
# :func:`~spd_learn.functional.log_map_airm` and
# :func:`~spd_learn.functional.exp_map_airm` are not.
#
# Computing these textbook formulas directly is expensive. Every expression of
# the form :math:`P^{1/2} f(P^{-1/2} Q P^{-1/2}) P^{1/2}` pays for two dense
# symmetric EVDs: one for :math:`P^{\pm 1/2}` and one for the inner matrix.
# Parallel transport pays the same two-EVD price: because :math:`P^{-1} Q` is
# generally non-symmetric, its square root cannot be differentiated with
# standard symmetric eigendecomposition, so implementations expand
# :math:`(P^{-1}Q)^{1/2} = Q^{-1/2}(Q^{-1/2} P Q^{-1/2})^{-1/2} Q^{1/2}`
# (Eq. 9, Table 2 of :cite:t:`congedo2026newlook`). In backpropagation, the EVD
# path also builds three Loewner matrices (:math:`P^{1/2}`, :math:`P^{-1/2}`,
# and :math:`f`) versus one in the GEVD path.
#
# Below, we check both columns of the table on random :math:`6 \times 6` SPD
# matrices using :func:`~spd_learn.functional.airm_distance`,
# :func:`~spd_learn.functional.airm_geodesic`,
# :func:`~spd_learn.functional.log_map_airm`,
# :func:`~spd_learn.functional.exp_map_airm`, and
# :func:`~spd_learn.functional.parallel_transport_airm`, and explore the 2D
# geometry interactively.

P = torch.from_numpy(
    make_matrices(1, 6, "spd", rs=10, evals_low=1.0, evals_high=15.0)[0]
)
Q = torch.from_numpy(
    make_matrices(1, 6, "spd", rs=11, evals_low=1.0, evals_high=15.0)[0]
)
S = torch.from_numpy(
    make_matrices(1, 6, "spd", rs=12, evals_low=1.0, evals_high=12.0)[0]
)
xi = torch.from_numpy(
    make_matrices(1, 6, "sym", rs=13, evals_low=0.1, evals_high=0.5)[0]
)
X = torch.from_numpy(make_matrices(1, 6, "inv", rs=99)[0])
X_inv = torch.linalg.inv(X)
t_val = 0.35

# 1a. Congruence invariance: transform inputs by X^T (.) X, undo on output by X^{-T} (.) X^{-1}
Px, Qx, Sx, xix = X.mT @ P @ X, X.mT @ Q @ X, X.mT @ S @ X, X.mT @ xi @ X

congruence_checks = [
    ("Distance delta_R(P, Q)", airm_distance(P, Q), airm_distance(Px, Qx)),
    (
        "Geodesic P #_t Q",
        airm_geodesic(P, Q, t_val),
        X_inv.mT @ airm_geodesic(Px, Qx, t_val) @ X_inv,
    ),
    ("Log map Log_P(Q)", log_map_airm(P, Q), X_inv.mT @ log_map_airm(Px, Qx) @ X_inv),
    (
        "Exp map Exp_P(xi)",
        exp_map_airm(P, xi),
        X_inv.mT @ exp_map_airm(Px, xix) @ X_inv,
    ),
    (
        "Parallel transport",
        parallel_transport_airm(S, P, Q),
        X_inv.mT @ parallel_transport_airm(Sx, Px, Qx) @ X_inv,
    ),
]
for label, original, transformed in congruence_checks:
    err = (original - transformed).abs().max().item()
    print(f"  Congruence   | {label:22s}: max diff = {err:.2e}")

# 1b. Inversion invariance (self-duality): invert inputs and compare against inverted outputs
P_inv, Q_inv, S_inv = torch.linalg.inv(P), torch.linalg.inv(Q), torch.linalg.inv(S)

inversion_checks = [
    ("Distance delta_R(P, Q)", airm_distance(P, Q), airm_distance(P_inv, Q_inv)),
    (
        "Geodesic P #_t Q",
        airm_geodesic(P, Q, t_val),
        torch.linalg.inv(airm_geodesic(P_inv, Q_inv, t_val)),
    ),
    (
        "Parallel transport",
        parallel_transport_airm(S, P, Q),
        torch.linalg.inv(parallel_transport_airm(S_inv, P_inv, Q_inv)),
    ),
]
for label, original, dual in inversion_checks:
    err = (original - dual).abs().max().item()
    print(f"  Self-duality | {label:22s}: max diff = {err:.2e}")

interactive_invariance_widget()


######################################################################
# 2. One generalized eigenvalue decomposition unifies all two-matrix AIRM maps
# ----------------------------------------------------------------------------
#
# An ordinary symmetric eigenvalue decomposition (EVD) diagonalizes a single
# matrix via :math:`Q u_k = \lambda_k u_k`. By contrast, the **generalized
# eigenvalue decomposition (GEVD)** of a pair :math:`(P \in \spd, Q \in \syms)`
# solves :math:`Q b_k = \lambda_k P b_k` (equivalently
# :math:`P^{-1} Q b_k = \lambda_k b_k`).
#
# Stacking the generalized eigenvectors into a non-singular matrix :math:`B`
# diagonalizes :math:`P` and :math:`Q` at the same time (Section 3.1 of
# :cite:t:`congedo2026newlook`):
#
# .. math::
#
#    B^\top P B = I, \qquad B^\top Q B = \Lambda, \qquad
#    A := B^{-1} = B^\top P.
#
# In practice, factoring :math:`P = L L^\top` with Cholesky and running one
# symmetric EVD on :math:`C = L^{-1} Q L^{-\top} = U \Lambda U^\top` gives
# :math:`A = (L U)^\top` and :math:`B = L^{-\top} U` using triangular solves
# alone, with no dense matrix inverse. Because :math:`P = A^\top A` and
# :math:`Q = A^\top \Lambda A` share the same basis :math:`A`, all five maps
# from Section 1 reduce to three formulas:
#
# 1. **Spectral divergences (Remark 1)**:
#    :math:`\delta_R^2(P, Q) = \sum_k \log^2(\lambda_k)`, Jeffrey divergence
#    :math:`\tfrac{1}{2}\sum_k (\lambda_k + \lambda_k^{-1} - 2)`, and Stein
#    divergence :math:`\sum_k (\log\tfrac{1+\lambda_k}{2} - \tfrac{1}{2}\log\lambda_k)`
#    all depend only on :math:`\Lambda`.
# 2. **Symmetric congruence maps (Proposition 1)**:
#
#    .. math::
#
#       \varphi(f, P, Q) = P f(P^{-1} Q) = A^\top f(\Lambda) A
#
#    gives geodesics (:math:`\lambda^t`), geometric means
#    (:math:`\sqrt{\lambda}`), :math:`\Log{P}` (:math:`\log\lambda`), and
#    :math:`\Exp{P}` (:math:`e^\lambda`).
# 3. **Transport maps (Corollary 1)**:
#
#    .. math::
#
#       \psi(f, P, Q) = f(P^{-1} Q) = B f(\Lambda) A
#
#    yields the non-symmetric transport matrix
#    :math:`T = \psi(\sqrt{\cdot}, P, Q)` in one step, so
#    :math:`P_{P \to Q}(S) = T^\top S T`.
#
# Along an entire geodesic :math:`\gamma(t) = A^\top \Lambda^t A`, the basis
# :math:`A` never moves; only the scalar eigenvalues :math:`\lambda_k^t` scale
# from :math:`1` to :math:`\lambda_k`. The same :math:`\varphi` map also yields
# the geodesic between the arithmetic mean
# :math:`P \nabla Q = \tfrac{1}{2}(P + Q)` and the harmonic mean
# :math:`P ! Q = 2(P^{-1} + Q^{-1})^{-1}` (Corollary D.5). Drag :math:`t` below
# to watch both paths evolve inside the fixed basis :math:`A`.

L_chol = torch.linalg.cholesky(P)
C_red = torch.linalg.solve_triangular(
    L_chol.mT,
    torch.linalg.solve_triangular(L_chol, Q, upper=False),
    upper=True,
    left=False,
)
lam, U_red = torch.linalg.eigh(0.5 * (C_red + C_red.mT))
A = (L_chol @ U_red).mT
B = torch.linalg.solve_triangular(L_chol.mT, U_red, upper=True)

print(
    f"GEVD residuals: ||A^T A - P|| = {(A.mT @ A - P).norm().item():.1e}, "
    f"||B A - I|| = {(B @ A - torch.eye(6, dtype=torch.float64)).norm().item():.1e}"
)
print(
    f"Divergences from Lambda only: "
    f"AIRM^2={lam.log().square().sum().item():.3f}, "
    f"Jeffrey={0.5 * (lam + 1.0 / lam - 2.0).sum().item():.3f}, "
    f"Stein={(torch.log(0.5 * (1.0 + lam)) - 0.5 * torch.log(lam)).sum().item():.3f}"
)

P2 = torch.tensor([[2.6, 0.8], [0.8, 0.65]], dtype=torch.float64)
Q2 = torch.tensor([[0.7, -0.55], [-0.55, 2.5]], dtype=torch.float64)
interactive_geodesic_widget(P2, Q2)


######################################################################
# 3. Standard SPD BatchNorm departs from parallel transport when :math:`G` and :math:`\Gamma` do not commute
# ----------------------------------------------------------------------------------------------------------
#
# Standard SPD Batch Normalization shifts each sample :math:`Q_k` from the
# batch geometric mean :math:`G` to a learned SPD bias :math:`\Gamma` in two
# steps (recentering to the identity, then biasing):
#
# .. math::
#
#    C_k^{\text{std}} = \Gamma^{1/2}\bigl(G^{-1/2} Q_k G^{-1/2}\bigr)\Gamma^{1/2}.
#
# Direct parallel transport along the geodesic from :math:`G` to :math:`\Gamma`
# instead applies the single congruence
# :math:`P_{G \to \Gamma}(Q_k) = (G^{-1}\Gamma)^{\top/2} Q_k (G^{-1}\Gamma)^{1/2}`
# (Section 2.3 of :cite:t:`congedo2026newlook`).
#
# These two maps coincide only when :math:`G` and :math:`\Gamma` commute. When
# they do not commute, they differ by the orthogonal coordinate rotation
# :math:`H = G^{1/2}(G^{-1}\Gamma)^{1/2}\Gamma^{-1/2}` (Lemma D.3). Sweeping
# the angle between :math:`G` and :math:`\Gamma` below shows exact agreement at
# :math:`0^\circ` and :math:`90^\circ` and a relative Frobenius discrepancy
# above 50% at :math:`45^\circ`. On the hyperspectral SPDNet benchmarks in
# :cite:t:`congedo2026newlook` (``Rices90`` and ``HyperLeaf``, Table 7), direct
# parallel-transport BatchNorm converged with lower cross-seed variance and
# comparable F1 (within one standard deviation, using hyperparameters originally
# tuned for standard BatchNorm).
#
# The joint diagonalizer :math:`(A, B, \Lambda)` also yields four compact
# identities from Appendix D that we check below: geometric-mean whitening
# :math:`Z = B\Lambda^{-1/4}` (:math:`Z^\top (P \# Q) Z = I`), orthogonality of
# :math:`H = P^{1/2} T Q^{-1/2}`, the transport relation
# :math:`T = (P \# Q)^{-1} Q`, and the inversion-free dual geodesic
# :math:`(P \#_t Q)^{-1} = B \Lambda^{-t} B^\top`, plus the differentiable
# arithmetic–harmonic geodesic via :func:`~spd_learn.functional.gevd_phi`.

P_sqrt, _ = matrix_sqrt_inv.apply(P)
_, Q_inv_sqrt = matrix_sqrt_inv.apply(Q)
G_mean = airm_geometric_mean(P, Q)
Z_white = B * lam.pow(-0.25).unsqueeze(-2)
T_pt = (B * lam.sqrt().unsqueeze(-2)) @ A
H_orth = P_sqrt @ T_pt @ Q_inv_sqrt
eye6 = torch.eye(6, dtype=torch.float64)


def arith_harm_geodesic(p, q, t=0.35):
    """Differentiable (P nabla Q) #_t (P ! Q) via gevd_phi (Corollary D.5)."""
    c = 2.0 ** (2.0 * t - 1.0)
    return gevd_phi(
        p,
        q,
        fn=lambda x: c * (1.0 + x).pow(1.0 - 2.0 * t) * x.pow(t),
        deriv=lambda x: (
            c
            * (1.0 + x).pow(1.0 - 2.0 * t)
            * x.pow(t)
            * (t / x + (1.0 - 2.0 * t) / (1.0 + x))
        ),
    )


appendix_d_checks = [
    ("Cor. D.1 whitening", Z_white.mT @ G_mean @ Z_white - eye6),
    ("Lemma D.3 H orthogonal", H_orth.mT @ H_orth - eye6),
    ("Cor. D.3 T = (P#Q)^-1 Q", T_pt - torch.linalg.solve(G_mean, Q)),
    (
        "Cor. D.6 dual geodesic",
        torch.linalg.inv(airm_geodesic(P, Q, t_val))
        - (B * lam.pow(-t_val).unsqueeze(-2)) @ B.mT,
    ),
    (
        "Cor. D.5 arith-harm geo",
        airm_geodesic(0.5 * (P + Q), 2.0 * torch.linalg.inv(P_inv + Q_inv), t_val)
        - arith_harm_geodesic(P, Q, t_val),
    ),
]
for label, diff in appendix_d_checks:
    print(f"  {label:24s}: max diff = {diff.abs().max().item():.2e}")

interactive_bn_transport_widget()


######################################################################
# 4. Two closed-form pullbacks differentiate every core AIRM map
# --------------------------------------------------------------
#
# In reverse-mode autograd, a layer receives an upstream gradient
# :math:`\bar{Y} = \partial \mathcal{L} / \partial Y` and must return
# :math:`(\bar{P}, \bar{Q})`. Because the forward pass already saved
# :math:`(\Lambda, A, B)`, every GEVD backward pass follows the same three
# steps without running a second eigensolver:
#
# 1. Project :math:`\bar{Y}` into the saved joint eigenbasis.
# 2. Multiply elementwise by a scalar slope matrix built from :math:`\Lambda`.
# 3. Map back to input coordinates with :math:`B (\cdot) B^\top`.
#
# The scalar slope matrix is the **Loewner divided-difference matrix**
# :math:`K`, whose entries measure the finite slope of :math:`f` between each
# pair of eigenvalues (and the ordinary derivative on the diagonal):
#
# .. math::
#
#    K_{ij} = \begin{cases}
#      \dfrac{f(\lambda_i) - f(\lambda_j)}{\lambda_i - \lambda_j}, & i \neq j, \\[6pt]
#      f'(\lambda_i), & i = j.
#    \end{cases}
#
# Section 3.3 of :cite:t:`congedo2026newlook` shows that all six core AIRM
# operations share just three backward rules:
#
# .. list-table:: Closed-form reverse-mode pullbacks from saved forward factors :math:`(\Lambda, A, B)`
#    :header-rows: 1
#    :widths: 22 24 54
#
#    * - Forward map
#      - Projected gradient
#      - Input pullbacks :math:`(\bar{Q}, \bar{P})`
#    * - :math:`\delta_R^2(P, Q)` (Eq. 16)
#      - Scalar (no :math:`K` needed)
#      - :math:`\bar{Q} = 2 B \operatorname{diag}(\log(\Lambda)/\Lambda) B^\top`, :math:`\bar{P} = -2 B \operatorname{diag}(\log\Lambda) B^\top`
#    * - :math:`\varphi(f, P, Q)` (Prop. 2)
#      - :math:`J = \operatorname{sym}(A \bar{Y} A^\top)`
#      - :math:`\bar{Q} = B(K \odot J)B^\top`, :math:`\bar{P} = B(Z \odot J)B^\top`
#    * - :math:`\psi(f, P, Q)` (Prop. 3)
#      - :math:`G_\psi = A \bar{Y}^\top B`
#      - :math:`\bar{Q} = B(K \odot \operatorname{sym}(G_\psi))B^\top`, :math:`\bar{P} = B \operatorname{sym}(\operatorname{skew}(G_\psi) f(\Lambda) - (K \odot \operatorname{sym}(G_\psi))\Lambda) B^\top`
#
# In Proposition 2, :math:`Z_{ij} = \tfrac{1}{2}\bigl((f_i + f_j) - (\lambda_i + \lambda_j) K_{ij}\bigr)`
# (simplifying to :math:`\sqrt{\lambda_i \lambda_j}\, K_{ij}` for the geometric
# mean). Notice how Proposition 3 splits :math:`G_\psi` into its symmetric part
# (driving :math:`\bar{Q}` through :math:`K`) and skew-symmetric part
# (contributing to :math:`\bar{P}` because :math:`\psi` is non-symmetric).
# Checking every built-in AIRM operation, along with custom layers defined via
# :func:`~spd_learn.functional.gevd_phi` and
# :func:`~spd_learn.functional.gevd_psi`, against finite differences confirms
# exact gradients in ``float64``.

P_g = torch.from_numpy(
    make_matrices(2, 4, "spd", rs=20, evals_low=1.0, evals_high=8.0)
).requires_grad_(True)
Q_g = torch.from_numpy(
    make_matrices(2, 4, "spd", rs=21, evals_low=1.0, evals_high=8.0)
).requires_grad_(True)
V_g = torch.from_numpy(
    make_matrices(2, 4, "sym", rs=22, evals_low=0.1, evals_high=0.4)
).requires_grad_(True)
t_g = torch.tensor(0.35, dtype=torch.float64, requires_grad=True)

for name, fn, args in [
    ("airm_distance (Eq. 16)", airm_distance, (P_g, Q_g)),
    ("log_map_airm (Prop. 2, log)", log_map_airm, (P_g, Q_g)),
    ("exp_map_airm (Prop. 2, exp)", exp_map_airm, (P_g, V_g)),
    ("airm_geometric_mean (Prop. 2, sqrt)", airm_geometric_mean, (P_g, Q_g)),
    ("airm_geodesic (Prop. 2, learnable t)", airm_geodesic, (P_g, Q_g, t_g)),
    ("parallel_transport_airm (Prop. 3)", parallel_transport_airm, (V_g, P_g, Q_g)),
    ("Arith-harmonic geodesic (gevd_phi)", arith_harm_geodesic, (P_g, Q_g)),
    (
        "Custom cube-root (gevd_psi)",
        lambda p, q: gevd_psi(
            p, q, fn=lambda x: x.pow(1 / 3), deriv=lambda x: (1 / 3) * x.pow(-2 / 3)
        ),
        (P_g, Q_g),
    ),
]:
    passed = torch.autograd.gradcheck(fn, args, eps=1e-6, atol=1e-4, rtol=1e-3)
    print(f"  gradcheck {name:38s}: {'PASS' if passed else 'FAIL'}")


######################################################################
# 5. Cancellation-free Loewner matrices and Cholesky reduction preserve float64 precision
# ---------------------------------------------------------------------------------------
#
# Even exact pullbacks lose accuracy in floating-point arithmetic under two
# common conditions analyzed in Appendix E of :cite:t:`congedo2026newlook`.
#
# First, when two eigenvalues nearly coincide
# (:math:`\delta = |\lambda_i - \lambda_j|/\lambda_i \to 0`), direct
# subtraction in :math:`(f(\lambda_i) - f(\lambda_j))/(\lambda_i - \lambda_j)`
# suffers catastrophic cancellation and loses up to 15 digits in ``float64``
# (Fig. 1A). Rewriting each quotient with ``expm1``, ``log1p``, or
# rationalization (for example,
# :math:`(\sqrt{\lambda_i} - \sqrt{\lambda_j})/(\lambda_i - \lambda_j) = 1/(\sqrt{\lambda_i} + \sqrt{\lambda_j})`)
# keeps relative error near :math:`\varepsilon_{\mathrm{fp64}}` without a
# cutoff threshold. GEVD operations in :mod:`spd_learn.functional` use these
# formulas natively; standard EVD operations keep their default thresholded
# behavior and opt in via :class:`~spd_learn.functional.NumericalContext`
# (``loewner_cancellation_free=True``).
#
# Second, when sensor channels span wide amplitude scales, :math:`P` becomes
# ill-conditioned. Writing
# :math:`\kappa_2(M) = \lambda_{\max}(M) / \lambda_{\min}(M)` for the usual
# 2-norm condition number, we rescale well-conditioned pairs by diagonal
# channel gains :math:`W` (:math:`P \mapsto W P W`, :math:`Q \mapsto W Q W`) and
# sweep :math:`\kappa_2(W^2)` from :math:`10^2` to :math:`10^{16}`. The
# condition number of the rescaled matrix follows it:
# :math:`\kappa_2(W P W)` stays within a factor :math:`\kappa_2(P) \le 5` of
# :math:`\kappa_2(W^2)`. The classical two-EVD path loses precision linearly
# with this condition number (Fig. 1B). Cholesky-reduced GEVD, with or without
# Jacobi diagonal preconditioning (``precond=True``, normalizing :math:`P` by
# :math:`D = \operatorname{diag}(P)^{-1/2}`), holds machine precision across
# the whole range.

I4 = torch.eye(4, dtype=torch.float64)
with NumericalContext(loewner_cancellation_free=True):
    evd_ok = torch.autograd.gradcheck(
        lambda x: matrix_log.apply(0.5 * (x + x.mT)),
        (P_g[0].detach().requires_grad_(True),),
    )
gevd_deg_ok = torch.autograd.gradcheck(
    log_map_airm, (I4.clone().requires_grad_(True), (2.0 * I4).requires_grad_(True))
)
print(
    f"Opt-in matrix_log gradcheck: {'PASS' if evd_ok else 'FAIL'} | "
    f"degenerate log_map_airm (Q = 2I): {'PASS' if gevd_deg_ok else 'FAIL'}"
)

# Panel A: 50-digit Decimal cancellation audit across delta in [1e-1, 1e-15]
getcontext().prec = 50
deltas = np.logspace(-1, -15, 29)
loewner_specs = [
    (
        "exp",
        loewner_exp,
        lambda a, b: (a.exp() - b.exp()) / (a - b),
        lambda x, y: (x.exp() - y.exp()) / (x - y),
        "o",
    ),
    (
        "log",
        loewner_log,
        lambda a, b: (a.log() - b.log()) / (a - b),
        lambda x, y: (x.ln() - y.ln()) / (x - y),
        "s",
    ),
    (
        "sqrt",
        loewner_sqrt,
        lambda a, b: (a.sqrt() - b.sqrt()) / (a - b),
        lambda x, y: (x.sqrt() - y.sqrt()) / (x - y),
        "^",
    ),
    (
        "pow (0.37)",
        lambda s: loewner_power(s, 0.37),
        lambda a, b: (a.pow(0.37) - b.pow(0.37)) / (a - b),
        lambda x, y: (
            ((Decimal("0.37") * x.ln()).exp() - (Decimal("0.37") * y.ln()).exp())
            / (x - y)
        ),
        "D",
    ),
]

cancel_series = []
for idx, (name, stable_fn, naive_fn, dec_fn, mk) in enumerate(loewner_specs):
    n_err, s_err = [], []
    for d in deltas:
        xt = torch.tensor(2.5, dtype=torch.float64)
        yt = torch.tensor(2.5 * (1.0 + d), dtype=torch.float64)
        ref = float(
            dec_fn(Decimal.from_float(xt.item()), Decimal.from_float(yt.item()))
        )
        s_err.append(
            max(
                abs(stable_fn(torch.stack([xt, yt]))[0, 1].item() - ref) / abs(ref),
                1e-17,
            )
        )
        n_err.append(max(abs(naive_fn(xt, yt).item() - ref) / abs(ref), 1e-17))
    cancel_series.append(
        {
            "y": n_err,
            "color_idx": idx,
            "ls": "--",
            "lw": 1.3,
            "marker": mk,
            "markevery": 6,
            "fillstyle": "none",
            "alpha": 0.72,
            "label": f"{name} (naive)",
        }
    )
    cancel_series.append(
        {
            "y": s_err,
            "color_idx": idx,
            "ls": "-",
            "lw": 2.0,
            "marker": mk,
            "markevery": 6,
            "label": f"{name} (E.1)",
        }
    )

# Panel B: 5-seed heteroscedastic channel-scaling audit, gains W with cond(W^2) in [1e2, 1e16]
conds = np.logspace(2, 16, 8)
evd_e, raw_e, pre_e = np.zeros((5, 8)), np.zeros((5, 8)), np.zeros((5, 8))
for s_idx, sd in enumerate((70, 72, 74, 76, 78)):
    bp = torch.from_numpy(
        make_matrices(1, 12, "spd", rs=sd, evals_low=1.0, evals_high=5.0)[0]
    )
    bq = torch.from_numpy(
        make_matrices(1, 12, "spd", rs=sd + 1, evals_low=1.0, evals_high=5.0)[0]
    )
    d_true = airm_distance(bp, bq).item()
    for c_idx, c in enumerate(conds):
        D_s = torch.diag(
            torch.logspace(0.0, np.log10(c) / 2.0, 12, dtype=torch.float64)
        )
        Ps, Qs = D_s @ bp @ D_s, D_s @ bq @ D_s
        _, pis = matrix_sqrt_inv.apply(Ps)
        evd_e[s_idx, c_idx] = max(
            abs(matrix_log.apply(pis @ Qs @ pis).norm().item() - d_true) / d_true, 1e-16
        )
        raw_e[s_idx, c_idx] = max(
            abs(airm_distance(Ps, Qs, precond=False).item() - d_true) / d_true,
            1e-16,
        )
        pre_e[s_idx, c_idx] = max(
            abs(airm_distance(Ps, Qs, precond=True).item() - d_true) / d_true,
            1e-16,
        )

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0))
plot_series_comparison(
    deltas,
    cancel_series,
    xlabel=r"Relative gap $\delta = |\lambda_i - \lambda_j| / \lambda_i$",
    ylabel="Relative error (vs 50-digit ref.)",
    panel_title="Loewner cancellation",
    logx=True,
    logy=True,
    invert_x=True,
    hlines=[(np.finfo(np.float64).eps, r"$\varepsilon_{\mathrm{fp64}}$")],
    legend_ncol=2,
    ax=ax1,
)
plot_series_comparison(
    conds,
    [
        {
            "y": np.median(evd_e, 0),
            "low": np.percentile(evd_e, 25, 0),
            "high": np.percentile(evd_e, 75, 0),
            "baseline": True,
            "marker": "^",
            "label": "Classical EVD",
        },
        {
            "y": np.median(raw_e, 0),
            "low": np.percentile(raw_e, 25, 0),
            "high": np.percentile(raw_e, 75, 0),
            "marker": "o",
            "label": "Unified GEVD",
        },
        {
            "y": np.median(pre_e, 0),
            "low": np.percentile(pre_e, 25, 0),
            "high": np.percentile(pre_e, 75, 0),
            "marker": "s",
            "label": "GEVD + Jacobi",
        },
    ],
    xlabel=r"Condition number of channel gains $\kappa_2(W^2)$",
    ylabel="Relative error in AIRM distance",
    panel_title="Channel scaling",
    logx=True,
    logy=True,
    hlines=[(np.finfo(np.float64).eps, r"$\varepsilon_{\mathrm{fp64}}$")],
    ax=ax2,
)
style_axes((ax1, ax2), panel_letters=("A", "B"), grid_axis="y")
fig.tight_layout(w_pad=2.8)
plt.show()

######################################################################
# **Figure 1. Numerical stability under clustered eigenvalues and multi-scale
# channels.** A. Relative error of Loewner divided differences against 50-digit
# reference arithmetic as the relative eigenvalue gap :math:`\delta` shrinks
# from :math:`10^{-1}` to :math:`10^{-15}` (dashed: naive subtraction; solid:
# cancellation-free formulas). B. Relative error in AIRM distance on
# :math:`12 \times 12` SPD matrices rescaled by diagonal channel gains
# :math:`W` with 2-norm condition number up to
# :math:`\kappa_2(W^2) = 10^{16}` (lines: median across :math:`n = 5` random seeds;
# shaded bands: interquartile range; horizontal dashed line: ``float64``
# machine epsilon).
#
# 6. Removing extra eigendecompositions cuts forward-backward runtime nearly in half
# ----------------------------------------------------------------------------------
#
# We now benchmark forward-plus-backward CPU latency on batches of 16
# ``float32`` matrices, comparing classical two-EVD formulas against pure
# PyTorch unified GEVD: first across four core maps at
# :math:`32 \times 32` (Fig. 2A), then for the logarithmic map and parallel
# transport as the matrix size grows from :math:`8 \times 8` to
# :math:`128 \times 128` (Fig. 2B). Latency in both paths grows roughly
# linearly with batch size, so we hold the batch fixed and vary the matrix
# size.
#
# For extra speed gains beyond pure PyTorch, we have also experimentally
# implemented `spd-ops <https://github.com/spdlearn/spd-ops>`_, a separate
# package providing fused C++/OpenMP (CPU), Metal (Apple Silicon), and Triton
# (CUDA/ROCm) pullbacks while keeping :mod:`spd_learn` pure PyTorch. It can be
# installed from source with:
#
# .. code-block:: bash
#
#    pip install -e git+https://github.com/spdlearn/spd-ops.git#egg=spd-ops
#
# Scoping ``with spd_ops.enabled():`` around the training loop activates these
# experimental kernels (Fig. 2).


def make_bench_specs(n):
    """Return ``(name, EVD fn, GEVD fn, inputs)`` for a batch of 16 n x n matrices."""
    P_b, Q_b = (
        torch.from_numpy(
            make_matrices(16, n, "spd", rs=rs, evals_low=1.0, evals_high=20.0)
        ).float()
        for rs in (80, 81)
    )
    V_b = torch.from_numpy(
        make_matrices(16, n, "sym", rs=82, evals_low=0.1, evals_high=0.4)
    ).float()
    return [
        (
            "log_map",
            lambda p, q: (lambda ps, pis: ps @ matrix_log.apply(pis @ q @ pis) @ ps)(
                *matrix_sqrt_inv.apply(p)
            ),
            log_map_airm,
            (P_b, Q_b),
        ),
        (
            "exp_map",
            lambda p, v: (lambda ps, pis: ps @ matrix_exp.apply(pis @ v @ pis) @ ps)(
                *matrix_sqrt_inv.apply(p)
            ),
            exp_map_airm,
            (P_b, V_b),
        ),
        (
            "geodesic",
            lambda p, q: (
                lambda ps, pis: ps @ matrix_power.apply(pis @ q @ pis, 0.35) @ ps
            )(*matrix_sqrt_inv.apply(p)),
            lambda p, q: airm_geodesic(p, q, 0.35),
            (P_b, Q_b),
        ),
        (
            "transport",
            lambda p, q: (
                lambda qs, qis: (lambda e: e.mT @ V_b @ e)(
                    qis @ matrix_power.apply(qis @ p @ qis, -0.5) @ qs
                )
            )(*matrix_sqrt_inv.apply(q)),
            lambda p, q: parallel_transport_airm(V_b, p, q),
            (P_b, Q_b),
        ),
    ]


def time_ms(fn, inputs, use_ops=False):
    """Return ``(median, q25, q75)`` forward+backward latency in ms (4 warmups, 11 timed)."""
    times = []
    with spd_ops.enabled() if use_ops else nullcontext():
        for step_idx in range(15):
            xs = [t.detach().clone().requires_grad_(True) for t in inputs]
            t0 = time.perf_counter()
            fn(*xs).sum().backward()
            if step_idx >= 4:
                times.append((time.perf_counter() - t0) * 1e3)
    return tuple(float(v) for v in np.percentile(times, [50, 25, 75]))


# Panel A: four core maps at 16 x 32 x 32
op_names, evd_ms, gevd_ms, ops_ms = [], [], [], []
for name, fn_evd, fn_gevd, inputs in make_bench_specs(32):
    op_names.append(name)
    evd_ms.append(time_ms(fn_evd, inputs))
    gevd_ms.append(time_ms(fn_gevd, inputs))
    if HAS_SPD_OPS:
        ops_ms.append(time_ms(fn_gevd, inputs, use_ops=True))

groups = [
    {"label": "Classical EVD", "iqr": evd_ms, "baseline": True},
    {"label": "Unified GEVD (PyTorch)", "iqr": gevd_ms},
]
if HAS_SPD_OPS:
    groups.append({"label": "Unified GEVD + spd-ops (exp.)", "iqr": ops_ms})

# Panel B: speedup over the EVD baseline versus matrix size, same hue per
# implementation as panel A, one line style per map
sizes = np.array([8, 16, 32, 64, 128])
impls = [("PyTorch", False)] + ([("+ spd-ops", True)] if HAS_SPD_OPS else [])
size_ops = {"log_map": ("o", "-"), "transport": ("s", "--")}
gains = {(op, impl): [] for op in size_ops for impl, _ in impls}
for n in sizes:
    for name, fn_evd, fn_gevd, inputs in make_bench_specs(int(n)):
        if name not in size_ops:
            continue
        e_med, e_lo, e_hi = time_ms(fn_evd, inputs)
        for impl, use_ops in impls:
            g_med, g_lo, g_hi = time_ms(fn_gevd, inputs, use_ops=use_ops)
            gains[name, impl].append((e_med / g_med, e_lo / g_hi, e_hi / g_lo))

size_series = [
    {
        "y": [g[0] for g in gains[op, impl]],
        "low": [g[1] for g in gains[op, impl]],
        "high": [g[2] for g in gains[op, impl]],
        "color_idx": impl_idx,
        "marker": size_ops[op][0],
        "ls": size_ops[op][1],
        "label": f"{op} ({impl})",
    }
    for impl_idx, (impl, _) in enumerate(impls)
    for op in size_ops
]

top_series = ops_ms if HAS_SPD_OPS else gevd_ms
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0))
plot_grouped_bars(
    op_names,
    groups,
    ylabel="Forward + backward latency (ms)",
    panel_title="Latency at 16 × 32 × 32",
    speedups=[f"{e[0] / g[0]:.2f}x" for e, g in zip(evd_ms, top_series)],
    ax=ax1,
)
# One legend column fits the half-width panel
ax1.legend(loc="upper left", frameon=False, fontsize=8.2)
plot_series_comparison(
    sizes,
    size_series,
    xlabel=r"Matrix size $n$ (batch of 16, $n \times n$)",
    ylabel="Speedup over classical EVD (×)",
    panel_title="Speedup vs. matrix size",
    logx=True,
    hlines=[(1.0, "Classical EVD")],
    legend_loc="upper left",
    legend_ncol=2,
    ax=ax2,
)
ax2.set_ylim(top=1.0 + 1.25 * (ax2.get_ylim()[1] - 1.0))  # headroom for the legend
ax2.set_xscale("log", base=2)
ax2.set_xticks(sizes, labels=[str(n) for n in sizes])
style_axes((ax1, ax2), panel_letters=("A", "B"), grid_axis="y")
fig.tight_layout(w_pad=2.8)
plt.show()


######################################################################
# **Figure 2. Forward-plus-backward CPU latency and its scaling with matrix
# size.** A. Median runtime over :math:`n = 11` timed iterations (after 4
# warmup runs) for batches of :math:`16 \times 32 \times 32` ``float32``
# matrices across four core AIRM operations; error bars indicate the
# interquartile range, and labels above the rightmost bars report the speedup
# relative to the classical EVD baseline. B. Speedup over the classical EVD
# baseline (ratio of median latencies; horizontal dashed line: parity) for the
# logarithmic map and parallel transport as the matrix size grows from
# :math:`8 \times 8` to :math:`128 \times 128` at a fixed batch of 16. Shaded
# bands span the ratios of opposite latency quartiles (EVD lower over GEVD
# upper, and EVD upper over GEVD lower), a conservative range rather than an
# interquartile range of the ratio.
#
# Summary and Practical Limits
# ----------------------------
#
# This walkthrough reproduces the core results of :cite:t:`congedo2026newlook`
# in :mod:`spd_learn`:
#
# - One Cholesky-reduced GEVD unifies distance, geodesics, logarithmic and
#   exponential maps, and parallel transport while preserving congruence
#   invariance and self-duality.
# - Standard two-step SPD Batch Normalization departs from direct parallel
#   transport whenever batch mean :math:`G` and bias :math:`\Gamma` do not
#   commute, and Propositions 2 and 3 differentiate every core map in closed
#   form without a second eigensolver.
# - Under clustered eigenvalues and wide channel scaling, cancellation-free
#   Loewner formulas and Cholesky reduction keep ``float64`` error near machine
#   epsilon while cutting batched forward-backward CPU latency nearly in half
#   (Fig. 1 and Fig. 2).
#
# Keep four practical limits in mind when using these operations:
#
# - Unlike :math:`\sqrt{\cdot}`, :math:`\log`, and :math:`(\cdot)^t` (which
#   scale polynomially in :math:`1/\lambda_{\min}`),
#   :func:`~spd_learn.functional.exp_map_airm` grows as :math:`e^{s_{\max}}`
#   and overflows past :math:`s_{\max} > 88.7` (``float32``) or :math:`709.8`
#   (``float64``) under both EVD and GEVD.
# - Standard EVD operations keep their default thresholded Loewner behavior
#   unless :class:`~spd_learn.functional.NumericalContext` is opened with
#   ``loewner_cancellation_free=True``.
# - On single unbatched small matrices (such as :math:`8 \times 8` on CPU),
#   PyTorch op-dispatch overhead can make pure-PyTorch GEVD slightly slower
#   than the EVD path; batching inputs or installing the experimental
#   `spd-ops <https://github.com/spdlearn/spd-ops>`_ kernels recovers the
#   speedup.
# - Evaluating direct parallel-transport BatchNorm with its own hyperparameter
#   tuning, including on EEG and other neuroimaging benchmarks, remains open
#   work.
#
# .. seealso::
#
#    - :ref:`spd-concepts-tutorial` -- Introduction to SPD matrices and AIRM geometry
#    - :ref:`tutorial-numerical-precision` -- Choosing float32 vs float64 and stability thresholds
#    - :ref:`numerical_stability` -- Numerical stability reference guide
#    - `spd-ops <https://github.com/spdlearn/spd-ops>`_ -- Experimental C++/Metal/Triton kernels
#
# To run the downloaded example or notebook, place
# :download:`gevd_tutorial_utils.py <../../../../../examples/paper_reproductions/gevd_tutorial_utils.py>`
# in the same directory.
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
#
