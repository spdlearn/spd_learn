# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-gevd-loewner:

A New Look at the SPD Manifold: Joint Diagonalization and Unified Backpropagation
=================================================================================

In *"A new look at the Riemannian manifold of positive definite matrices"*
(:cite:t:`congedo2026newlook`, accompanied by the Julia reference package
``ChainRulesSPD.jl`` :cite:p:`congedo2026chainrulesspd`), Congedo, Bhatia, and
Bouchard show that the entire toolkit of two-matrix operations on the
Affine-Invariant Riemannian Metric (AIRM) manifold :math:`\spd`—the geodesic,
geometric mean, logarithmic map, exponential map, parallel transport, and
:math:`\alpha\beta`-logdet divergences—collapses onto a **single Generalized
Eigendecomposition (GEVD)** and **two master functions** :math:`\varphi` and
:math:`\psi`.

Why does this matter for Riemannian Neural Networks (RieNNs)?

- **Conceptual unity**: Instead of deriving separate algorithms and ad-hoc
  eigendecomposition (EVD) workarounds for each manifold map, all primal
  operations share one joint diagonalizer :math:`(B, \Lambda)` and require
  **only two backpropagation rules** (Propositions 2 and 3).
- **Direct parallel transport**: Classical PyTorch implementations avoid
  computing the non-symmetric square root :math:`(P^{-1} Q)^{1/2}` directly
  because autograd lacks a real Schur pullback, falling back to a three-EVD
  workaround (Eq. 9 of :cite:p:`congedo2026newlook`). The :math:`\psi` function
  computes and differentiates :math:`(P^{-1} Q)^{1/2}` directly with one GEVD.
- **Numerical reliability**: Appendix E.1 replaces thresholded finite
  differences in the Loewner (Daleckii-Krein) matrix with **exact, cutoff-free,
  bitwise-symmetric formulas** that eliminate catastrophic cancellation when
  eigenvalues cluster, while Appendix E.2 tightens conditioning via Jacobi
  congruence preconditioning.

``spd_learn`` adopts this complete framework in pure, portable PyTorch across
CPU, CUDA, Apple Silicon (MPS), and HPU. This tutorial walks through the paper
section by section with executable numerical verifications, visualizations, and
a brief look at optional fused kernels via
`spd-ops <https://github.com/spdlearn/spd-ops>`_.

.. contents:: This tutorial covers:
   :local:
   :depth: 2

1. **Symmetries of the SPD Manifold (Table 1)** — Congruence and inversion
   invariance, and why classical multi-EVD paths are costly.
2. **Joint Diagonalization and the Master Functions** (:math:`\varphi` and
   :math:`\psi`, §3.1–§3.2) — Proposition 1, Corollary 1, Remark 1, geodesic
   visualization, and direct parallel transport for RieNN Batch Normalization
   (§2.3, §4.3).
3. **Only Two Backpropagation Rules (Propositions 2 & 3, §3.3)** — Exact
   pullbacks verified with ``torch.autograd.gradcheck``.
4. **Ancillary Identities from Appendix D (D.1–D.7)** — Geometric-mean
   whitening, orthogonal parallel-transport coordinates, :math:`\varphi`–:math:`\psi`
   duality, dual geodesics, and the arithmetic–harmonic geodesic via
   :func:`~spd_learn.functional.gevd_phi`.
5. **Cancellation-Free Loewner Matrices and Sensitivity (Appendices A & E.1)**
   — 50-digit arbitrary-precision audit and worst-case derivative growth
   (Table 8).
6. **Degenerate Spectra and Jacobi Preconditioning (Appendix E.2)** — Repeated
   eigenvalues and ill-conditioned covariances with ``precond=True``.
7. **Efficiency: EVD vs. GEVD (§4.2) and Optional spd-ops Acceleration** —
   Forward + backward latency benchmarks in PyTorch and with fused kernels.

**Estimated runtime**: < 15 seconds on CPU.
"""

######################################################################
# Setup and Helpers
# -----------------
#
# All experiments use synthetic SPD matrices so this tutorial runs offline on
# CPU, Apple Silicon (MPS), or CUDA without external data downloads. For the
# Loewner cancellation audit in Section 5, we compute 50-digit reference values
# using Python's built-in :mod:`decimal` module.

import time

from decimal import Decimal, getcontext

import matplotlib.pyplot as plt
import numpy as np
import torch

from spd_learn.functional import (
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
from spd_learn.functional.gevd import _gevd, gevd_airm_distance


# Optional companion accelerator package (pure-PyTorch fallback if absent)
try:
    import spd_ops

    HAS_SPD_OPS = True
except ImportError:
    spd_ops = None  # type: ignore[assignment]
    HAS_SPD_OPS = False

torch.manual_seed(42)
np.random.seed(42)

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#595959"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": False,
    }
)


def make_spd(*shape, cond=10.0, dtype=torch.float64, seed=0):
    """Generate random SPD matrices with prescribed condition number."""
    gen = torch.Generator().manual_seed(seed)
    n = shape[-1]
    A = torch.randn(*shape, generator=gen, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A)
    eigs = torch.logspace(0.0, np.log10(cond), n, dtype=torch.float64)
    M = (Q * eigs.unsqueeze(-2)) @ Q.mT
    return (0.5 * (M + M.mT)).to(dtype=dtype)


def make_sym(*shape, dtype=torch.float64, seed=1):
    """Generate random symmetric matrices."""
    gen = torch.Generator().manual_seed(seed)
    A = torch.randn(*shape, generator=gen, dtype=dtype)
    return 0.5 * (A + A.mT)


print(f"PyTorch: {torch.__version__} | optional spd-ops installed: {HAS_SPD_OPS}")


######################################################################
# 1. Symmetries of the SPD Manifold and the Classical EVD Bottleneck
# ------------------------------------------------------------------
#
# Section 2 of :cite:t:`congedo2026newlook` reviews the five core operations on
# :math:`(\spd, \text{AIRM})` and summarizes their defining geometric
# symmetries in **Table 1**:
#
# - **Congruence (affine) invariance** holds for **all five** operations under
#   any invertible linear transformation :math:`X \in \mathrm{GL}(n)` (e.g.,
#   spatial mixing of EEG channels):
#
#   .. math::
#
#      \delta_R(X^\top P X, X^\top Q X) = \delta_R(P, Q), \qquad
#      (X^\top P X) \#_t (X^\top Q X) = X^\top (P \#_t Q) X,
#
#   and analogously for :math:`\Exp{P}(\xi)`, :math:`\Log{P}(Q)`, and parallel
#   transport :math:`P_{P \to Q}(S)`.
# - **Inversion invariance (self-duality)** holds for the distance, geodesic,
#   and parallel transport (:math:`P^{-1} \#_t Q^{-1} = (P \#_t Q)^{-1}`), but
#   **not** for :math:`\Exp{P}` or :math:`\Log{P}`.
#
# Let us verify every row of Table 1 numerically in ``spd_learn``.

P = make_spd(6, 6, cond=15.0, seed=10)
Q = make_spd(6, 6, cond=15.0, seed=11)
S = make_spd(6, 6, cond=12.0, seed=12)
xi = make_sym(6, 6, seed=13) * 0.4

# Invertible congruence matrix X (well-conditioned random linear transform)
gen_x = torch.Generator().manual_seed(99)
X = torch.randn(6, 6, generator=gen_x, dtype=torch.float64)
X_inv = torch.linalg.inv(X)

# Congruence-transformed inputs
Px = X.mT @ P @ X
Qx = X.mT @ Q @ X
Sx = X.mT @ S @ X
xix = X.mT @ xi @ X

# Inverse inputs for self-duality checks
P_inv = torch.linalg.inv(P)
Q_inv = torch.linalg.inv(Q)
S_inv = torch.linalg.inv(S)

t_val = 0.35
cong_checks = [
    ("Distance delta_R(P, Q)", airm_distance(P, Q), airm_distance(Px, Qx)),
    (
        "Geodesic P #_t Q",
        airm_geodesic(P, Q, t_val),
        X_inv.mT @ airm_geodesic(Px, Qx, t_val) @ X_inv,
    ),
    (
        "Exp map Exp_P(xi)",
        exp_map_airm(P, xi),
        X_inv.mT @ exp_map_airm(Px, xix) @ X_inv,
    ),
    (
        "Log map Log_P(Q)",
        log_map_airm(P, Q),
        X_inv.mT @ log_map_airm(Px, Qx) @ X_inv,
    ),
    (
        "Parallel transport P_{P->Q}(S)",
        parallel_transport_airm(S, P, Q),
        X_inv.mT @ parallel_transport_airm(Sx, Px, Qx) @ X_inv,
    ),
]

print("Table 1 — Congruence invariance residuals (fp64):")
for label, lhs, rhs in cong_checks:
    err = (lhs - rhs).abs().max().item()
    assert err < 1e-11, f"Congruence invariance failed for {label}: {err}"
    print(f"  {label:32s}: max diff = {err:.2e}")

print("\nTable 1 — Inversion invariance (self-duality) checks (fp64):")
inv_dist = (airm_distance(P, Q) - airm_distance(P_inv, Q_inv)).abs().max().item()
inv_geo = (
    (airm_geodesic(P, Q, t_val) - torch.linalg.inv(airm_geodesic(P_inv, Q_inv, t_val)))
    .abs()
    .max()
    .item()
)
inv_pt = (
    (
        parallel_transport_airm(S, P, Q)
        - torch.linalg.inv(parallel_transport_airm(S_inv, P_inv, Q_inv))
    )
    .abs()
    .max()
    .item()
)
assert max(inv_dist, inv_geo, inv_pt) < 1e-11
print(f"  Distance  |d(P,Q) - d(P^-1, Q^-1)|           = {inv_dist:.2e}")
print(f"  Geodesic  |P#_t Q - (P^-1 #_t Q^-1)^-1|      = {inv_geo:.2e}")
print(f"  Transport |PT(S) - PT_inv(S^-1)^-1|          = {inv_pt:.2e}")
print(
    "  Log map   |Log_P(Q) - (Log_{P^-1}(Q^-1))^-1| = "
    f"{(log_map_airm(P, Q) - torch.linalg.inv(log_map_airm(P_inv, Q_inv))).abs().max().item():.2e}"
    "  (not inversion-invariant, as in Table 1)"
)


######################################################################
# 2. Joint Diagonalization and the Master Functions :math:`\varphi` and :math:`\psi`
# ----------------------------------------------------------------------------------
#
# Classical textbook implementations evaluate AIRM maps via two or three
# separate symmetric EVDs—for example :math:`\Log{P}(Q) =
# P^{1/2}\log(P^{-1/2} Q P^{-1/2}) P^{1/2}` (two EVDs) and the parallel
# transport workaround (Eq. 9 of :cite:p:`congedo2026newlook`):
#
# .. math::
#
#    (P^{-1} Q)^{1/2} = Q^{-1/2}\bigl(Q^{-1/2} P Q^{-1/2}\bigr)^{-1/2} Q^{1/2}.
#
# The unifying insight of Section 3 of :cite:t:`congedo2026newlook` is that
# **every** pair :math:`(P \in \spd, Q \in \syms)` admits a non-singular
# **joint diagonalizer** :math:`B` solving the generalized eigenproblem
# (Eqs. 11–15):
#
# .. math::
#
#    B^\top P B = I, \qquad B^\top Q B = \Lambda, \qquad
#    A := B^{-1} = B^\top P,
#
# so that :math:`P = A^\top A`, :math:`Q = A^\top \Lambda A`, and
# :math:`P^{-1} Q = B \Lambda A`. Via Cholesky reduction :math:`P = L L^\top`
# and one symmetric EVD :math:`L^{-1} Q L^{-\top} = U \Lambda U^\top`, we obtain
# :math:`A = (L U)^\top` and :math:`B = L^{-\top} U` **without explicit matrix
# inversion** (Corollaries D.7a/b).
#
# From this single decomposition, three results unify the entire manifold:
#
# - **Remark 1 (Eq. 16)**: All :math:`\alpha\beta`-logdet divergences and
#   distances—including AIRM :math:`\delta_R^2(P, Q) = \mathrm{tr}(\log^2\Lambda)`,
#   Jeffrey, Stein, and Burg—depend *only* on :math:`\Lambda`.
# - **Proposition 1 (Eqs. 19–23)**: Using Kubo & Ando's :math:`\varphi`
#   function :math:`\varphi(f, P, Q) := P f(P^{-1} Q) = A^\top f(\Lambda) A`,
#   the geodesic, geometric mean, :math:`\Log{P}`, and :math:`\Exp{P}` are all
#   one-line instances of :math:`\varphi`.
# - **Corollary 1 (Eqs. 24–25)**: The non-symmetric matrix function
#   :math:`\psi(f, P, Q) := f(P^{-1} Q) = B f(\Lambda) A` directly yields the
#   parallel transport congruence matrix :math:`T = \psi(\sqrt{\cdot}, P, Q) =
#   B \Lambda^{1/2} A`, giving :math:`P_{P \to Q}(S) = T^\top S T`.
#
# .. list-table:: Unification of AIRM operations in :cite:t:`congedo2026newlook`
#    :header-rows: 1
#    :widths: 24 22 26 28
#
#    * - AIRM Operation
#      - Scalar :math:`f(\lambda)`
#      - GEVD Formula
#      - ``spd_learn`` API
#    * - Distance :math:`\dairm{P}{Q}`
#      - :math:`\log(\lambda)`
#      - :math:`\|\log(\Lambda)\|_2` (Remark 1)
#      - :func:`~spd_learn.functional.airm_distance`
#    * - Geodesic :math:`P \#_t Q`
#      - :math:`\lambda^t`
#      - :math:`\varphi(\lambda^t, P, Q) = A^\top \Lambda^t A`
#      - :func:`~spd_learn.functional.airm_geodesic`
#    * - Geometric mean :math:`P \# Q`
#      - :math:`\sqrt{\lambda}`
#      - :math:`\varphi(\sqrt{\cdot}, P, Q) = A^\top \Lambda^{1/2} A`
#      - :func:`~spd_learn.functional.airm_geometric_mean`
#    * - Logarithmic map :math:`\Log{P}(Q)`
#      - :math:`\log(\lambda)`
#      - :math:`\varphi(\log, P, Q) = A^\top \log(\Lambda) A`
#      - :func:`~spd_learn.functional.log_map_airm`
#    * - Exponential map :math:`\Exp{P}(\xi)`
#      - :math:`\exp(\lambda)`
#      - :math:`\varphi(\exp, P, \xi) = A^\top \exp(\Lambda) A`
#      - :func:`~spd_learn.functional.exp_map_airm`
#    * - Parallel transport :math:`P_{P\to Q}(S)`
#      - :math:`\sqrt{\lambda}`
#      - :math:`T^\top S T,\; T = \psi(\sqrt{\cdot}, P, Q)`
#      - :func:`~spd_learn.functional.parallel_transport_airm`

lam, A, B = _gevd(P, Q, compute_B=True)
assert B is not None

print("Joint diagonalization identities (Eqs. 11–15, fp64):")
print(
    f"  ||B^T P B - I||_F       = {(B.mT @ P @ B - torch.eye(6, dtype=torch.float64)).norm().item():.2e}"
)
print(
    f"  ||B^T Q B - diag(lam)|| = {(B.mT @ Q @ B - torch.diag(lam)).norm().item():.2e}"
)
print(f"  ||A^T A - P||_F         = {(A.mT @ A - P).norm().item():.2e}")
print(
    f"  ||A^T diag(lam) A - Q|| = {(A.mT @ (lam.unsqueeze(-1) * A) - Q).norm().item():.2e}"
)
print(
    f"  ||B @ A - I||_F         = {(B @ A - torch.eye(6, dtype=torch.float64)).norm().item():.2e}"
)

# Remark 1: AIRM distance, Jeffrey divergence, and Stein divergence from Lambda alone
airm_d2_lam = lam.log().square().sum()
jeffrey_div = 0.5 * (lam + 1.0 / lam - 2.0).sum()
stein_div = (torch.log(0.5 * (1.0 + lam)) - 0.5 * torch.log(lam)).sum()
assert abs(airm_d2_lam.sqrt().item() - airm_distance(P, Q).item()) < 1e-13
print(
    f"\nRemark 1 divergences from single Lambda: "
    f"AIRM^2={airm_d2_lam.item():.4f}, Jeffrey={jeffrey_div.item():.4f}, "
    f"Stein={stein_div.item():.4f}"
)

# Exact parity between GEVD formulas and classical multi-EVD formulas (Table 2)
P_sqrt, P_inv_sqrt = matrix_sqrt_inv.apply(P)
Q_sqrt, Q_inv_sqrt = matrix_sqrt_inv.apply(Q)
log_evd = P_sqrt @ matrix_log.apply(P_inv_sqrt @ Q @ P_inv_sqrt) @ P_sqrt
geo_evd = P_sqrt @ matrix_power.apply(P_inv_sqrt @ Q @ P_inv_sqrt, 0.5) @ P_sqrt
# Classical Eq. (9) workaround for parallel transport: (P^-1 Q)^{1/2}
T_eq9 = Q_inv_sqrt @ matrix_power.apply(Q_inv_sqrt @ P @ Q_inv_sqrt, -0.5) @ Q_sqrt
pt_evd = 0.5 * (T_eq9.mT @ S @ T_eq9 + (T_eq9.mT @ S @ T_eq9).mT)

print("\nParity vs classical multi-EVD / Eq. (9) workaround:")
print(
    f"  log_map_airm max diff            = {(log_map_airm(P, Q) - log_evd).abs().max().item():.2e}"
)
print(
    f"  airm_geometric_mean max diff     = {(airm_geometric_mean(P, Q) - geo_evd).abs().max().item():.2e}"
)
print(
    f"  parallel_transport_airm max diff = {(parallel_transport_airm(S, P, Q) - pt_evd).abs().max().item():.2e}"
)
print(
    f"  Exp_P(Log_P(Q)) - Q max diff     = {(exp_map_airm(P, log_map_airm(P, Q)) - Q).abs().max().item():.2e}"
)

######################################################################
# Visualizing the Fixed Congruence Basis Along a Geodesic
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# In :math:`2 \times 2`, every SPD matrix corresponds to an ellipse
# :math:`\{x \in \reals^2 : x^\top M^{-1} x = 1\}`. Proposition 1 reveals that
# along the entire geodesic :math:`\gamma(t) = A^\top \Lambda^t A`, the
# congruence basis :math:`A` stays **completely fixed** while only the
# generalized eigenvalues evolve smoothly as :math:`\lambda_k^t`.

P2 = torch.tensor([[2.6, 0.8], [0.8, 0.65]], dtype=torch.float64)
Q2 = torch.tensor([[0.7, -0.55], [-0.55, 2.5]], dtype=torch.float64)
lam2, _, _ = _gevd(P2, Q2, compute_B=False)

ts = np.linspace(0.0, 1.0, 7)
theta = np.linspace(0.0, 2.0 * np.pi, 200)
circle = np.stack([np.cos(theta), np.sin(theta)], axis=0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)

cmap = plt.cm.viridis
for t_step in ts:
    M_t = airm_geodesic(P2, Q2, float(t_step)).numpy()
    evals, evecs = np.linalg.eigh(M_t)
    ell = evecs @ np.diag(np.sqrt(evals)) @ circle
    lw = 2.6 if t_step in (0.0, 0.5, 1.0) else 1.2
    ls = "--" if t_step == 0.5 else "-"
    lbl = (
        r"$P$ ($t=0$)"
        if t_step == 0.0
        else (
            r"$P \# Q = \varphi(\sqrt{\cdot},P,Q)$ ($t=0.5$)"
            if t_step == 0.5
            else (r"$Q$ ($t=1$)" if t_step == 1.0 else None)
        )
    )
    ax1.plot(ell[0], ell[1], color=cmap(t_step), lw=lw, ls=ls, label=lbl)

ax1.set_aspect("equal")
ax1.set_xlim(-1.85, 1.85)
ax1.set_ylim(-1.75, 2.45)
ax1.set_title(r"(a) AIRM Geodesic $\gamma(t) = A^\top \Lambda^t A$")
ax1.set_xlabel(r"$x_1$")
ax1.set_ylabel(r"$x_2$")
ax1.legend(loc="upper center", fontsize=8.5)

t_dense = np.linspace(0.0, 1.0, 100)
for idx, (col, lbl) in enumerate(
    [(C_BLUE, r"$\lambda_1^t$"), (C_ORANGE, r"$\lambda_2^t$")]
):
    vals = lam2[idx].item() ** t_dense
    ax2.plot(
        t_dense,
        vals,
        color=col,
        lw=2.2,
        label=f"{lbl} (at t=1: {lam2[idx].item():.2f})",
    )
ax2.axvline(0.5, color=C_GRAY, ls=":", lw=1.2, label="Geometric mean ($t=0.5$)")
ax2.set_xlabel(r"Geodesic parameter $t$")
ax2.set_ylabel(r"Generalized eigenvalue power $\lambda_k^t$")
ax2.set_title(r"(b) Spectral Evolution in Fixed Congruence Basis $A$")
ax2.legend(fontsize=8.5)
plt.show()

######################################################################
# Direct Parallel Transport in RieNN Batch Normalization (§2.3 & §4.3)
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Standard SPD Batch Normalization (Eq. 10 of :cite:p:`congedo2026newlook`)
# normalizes a batch element :math:`Q_k` with empirical Fréchet mean :math:`G`
# and learnable SPD bias :math:`\Gamma` by recentering to the identity and then
# biasing:
#
# .. math::
#
#    C_k^{\text{std}} = \Gamma^{1/2} \bigl(G^{-1/2} Q_k G^{-1/2}\bigr) \Gamma^{1/2}.
#
# :cite:t:`congedo2026newlook` (§2.3) points out an important geometric subtlety:
# :math:`C_k^{\text{std}}` coincides with true parallel transport
# :math:`P_{G \to \Gamma}(Q_k) = (G^{-1}\Gamma)^{\top/2} Q_k (G^{-1}\Gamma)^{1/2}`
# (Eq. 31, ``BNdpt`` in §4.3) **only when :math:`G` and :math:`\Gamma`
# commute**. With :math:`\psi(\sqrt{\cdot}, G, \Gamma)`, direct parallel
# transport requires only a single GEVD and no non-symmetric Schur pullback.

G_bn = make_spd(6, 6, cond=10.0, seed=40)
Gamma_bn = make_spd(6, 6, cond=10.0, seed=41)
Q_sample = make_spd(6, 6, cond=8.0, seed=42)

# Standard two-step recenter-then-bias (Eq. 10, t=1)
_, G_inv_sqrt = matrix_sqrt_inv.apply(G_bn)
Gamma_sqrt, _ = matrix_sqrt_inv.apply(Gamma_bn)
C_std = Gamma_sqrt @ (G_inv_sqrt @ Q_sample @ G_inv_sqrt) @ Gamma_sqrt
# Direct parallel transport via GEVD psi (Eq. 31, BNdpt)
C_dpt = parallel_transport_airm(Q_sample, G_bn, Gamma_bn)

# Commuting pair: same eigenvectors as G_bn
evals_G, evecs_G = torch.linalg.eigh(G_bn)
Gamma_comm = (evecs_G * (evals_G * 0.7 + 0.5).unsqueeze(-2)) @ evecs_G.mT
Gamma_comm_sqrt, _ = matrix_sqrt_inv.apply(Gamma_comm)
C_std_comm = Gamma_comm_sqrt @ (G_inv_sqrt @ Q_sample @ G_inv_sqrt) @ Gamma_comm_sqrt
C_dpt_comm = parallel_transport_airm(Q_sample, G_bn, Gamma_comm)

print("RieNN BatchNorm Eq. (10) vs Direct Parallel Transport Eq. (31):")
print(
    f"  Non-commuting (G, Gamma): ||C_std - C_dpt||_F = {(C_std - C_dpt).norm().item():.4f}  (distinct maps!)"
)
print(
    f"  Commuting     (G, Gamma): ||C_std - C_dpt||_F = {(C_std_comm - C_dpt_comm).norm().item():.2e}  (identical)"
)


######################################################################
# 3. Only Two Backpropagation Rules: Propositions 2 & 3 (§3.3)
# ------------------------------------------------------------
#
# Because every primal AIRM operation reduces to :math:`\varphi` or
# :math:`\psi`, reverse-mode differentiation needs **only two closed-form
# pullbacks** reusing the saved GEVD factors :math:`(\Lambda, A, B, f(\Lambda))`:
#
# - **Proposition 2** (pullback of :math:`Y = \varphi(f, P, Q) = A^\top f(\Lambda) A`):
#
#   .. math::
#
#      J = \operatorname{sym}(A \bar{Y} A^\top), \qquad
#      \bar{Q} = B (K \odot J) B^\top, \qquad
#      \bar{P} = B (Z \odot J) B^\top,
#
#   where :math:`K_{ij} = \frac{f(\lambda_i) - f(\lambda_j)}{\lambda_i - \lambda_j}`
#   is the Loewner matrix of :math:`f` at :math:`\Lambda`, and
#
#   .. math::
#
#      Z_{ij} = \tfrac{1}{2}\bigl((f(\lambda_i) + f(\lambda_j))
#               - (\lambda_i + \lambda_j) K_{ij}\bigr).
#
#   For the geometric mean :math:`f(\lambda) = \sqrt{\lambda}`, :math:`Z_{ij}`
#   simplifies algebraically to the cancellation-free identity
#   :math:`Z_{ij} = \sqrt{\lambda_i \lambda_j}\, K_{ij}` (avoiding subtraction
#   of nearly equal large numbers).
#
# - **Proposition 3** (pullback of :math:`Y = \psi(f, P, Q) = B f(\Lambda) A`,
#   used by :func:`~spd_learn.functional.parallel_transport_airm`):
#
#   .. math::
#
#      H = B^\top \bar{Y} A^\top \quad (\text{not necessarily symmetric}),
#
#   .. math::
#
#      \bar{Q} = \operatorname{sym}\!\bigl(B (K \odot H) B^\top\bigr), \qquad
#      \bar{P} = \operatorname{sym}\!\bigl(B (W \odot H) B^\top\bigr),
#
#   with :math:`W_{ij} = -\lambda_i K_{ij}` for :math:`i \neq j` and
#   :math:`W_{ii} = -\lambda_i f'(\lambda_i)`.
#
# - **Remark 1** (:math:`\delta_R^2(P, Q) = \sum_i \log^2(\lambda_i)`):
#   Since the distance depends only on :math:`\Lambda`, its gradients require
#   **no Loewner matrix at all**:
#
#   .. math::
#
#      \bar{Q} = 2 B \operatorname{diag}\!\bigl(\log(\Lambda)/\Lambda\bigr) B^\top,
#      \qquad
#      \bar{P} = -2 B \operatorname{diag}\!\bigl(\log(\Lambda)\bigr) B^\top.
#
# Let us validate every single analytical pullback with finite-difference
# ``torch.autograd.gradcheck`` in ``float64``.

P_g = make_spd(2, 4, 4, cond=8.0, seed=20).requires_grad_(True)
Q_g = make_spd(2, 4, 4, cond=8.0, seed=21).requires_grad_(True)
V_g = (make_sym(2, 4, 4, seed=22) * 0.3).requires_grad_(True)
t_g = torch.tensor(0.35, dtype=torch.float64, requires_grad=True)

gradchecks = [
    ("airm_distance (Remark 1)", lambda p, q: airm_distance(p, q), (P_g, Q_g)),
    ("log_map_airm (Prop. 2, log)", lambda p, q: log_map_airm(p, q), (P_g, Q_g)),
    ("exp_map_airm (Prop. 2, exp)", lambda p, v: exp_map_airm(p, v), (P_g, V_g)),
    (
        "airm_geometric_mean (Prop. 2, sqrt)",
        lambda p, q: airm_geometric_mean(p, q),
        (P_g, Q_g),
    ),
    (
        "airm_geodesic (Prop. 2, learnable t)",
        lambda p, q, t: airm_geodesic(p, q, t),
        (P_g, Q_g, t_g),
    ),
    (
        "parallel_transport_airm (Prop. 3)",
        lambda v, p, q: parallel_transport_airm(v, p, q),
        (V_g, P_g, Q_g),
    ),
]

for name, fn, args in gradchecks:
    ok = torch.autograd.gradcheck(fn, args, eps=1e-6, atol=1e-4, rtol=1e-3)
    assert ok, f"gradcheck failed for {name}"
    print(f"  gradcheck {name:40s}: PASS")


######################################################################
# 4. Ancillary Identities from Appendix D (Corollaries D.1–D.7)
# -------------------------------------------------------------
#
# Appendix D of :cite:t:`congedo2026newlook` collects compact new consequences
# of the GEVD perspective that simplify Riemannian algorithms and enable new
# RieNN layers. Let us verify each key result directly in PyTorch:
#
# - **Corollary D.1 (Eq. 37 — Geometric-mean whitening)**: Defining
#   :math:`Z := B \Lambda^{-1/4}` simultaneously whitens the geometric mean
#   without ever forming :math:`(P \# Q)^{-1/2}`:
#
#   .. math::
#
#      Z^\top P Z = \Lambda^{-1/2}, \qquad
#      Z^\top Q Z = \Lambda^{1/2}, \qquad
#      Z^\top (P \# Q) Z = I.
#
# - **Lemma D.3 & Corollary D.3 (Eqs. 43, 45 — Parallel transport geometry)**:
#   :math:`H = P^{1/2}(P^{-1}Q)^{1/2} Q^{-1/2}` is **orthogonal**
#   (:math:`H^\top H = I`, representing parallel transport in tangent-space
#   coordinates), and :math:`(P^{-1}Q)^{1/2} = (P \# Q)^{-1} Q`.
# - **Lemma D.4 (Eq. 46 — primal-dual relation)**: Letting
#   :math:`\tilde{f}(x) := f(1/x)`,
#
#   .. math::
#
#      \psi(f, P, Q) = P^{-1} \varphi(f, P, Q) = Q^{-1} \varphi(\tilde{f}, Q, P),
#
#   which immediately explains where the classical workaround Eq. (9) comes from
#   when :math:`f(x) = \sqrt{x}` and :math:`\tilde{f}(x) = x^{-1/2}`.
# - **Corollary D.6 (Eq. 49 — Inversion-free dual geodesic)**:
#   :math:`P^{-1} \#_t Q^{-1} = (P \#_t Q)^{-1} = B \Lambda^{-t} B^\top`.
# - **Corollary D.5 (Eq. 47 — Geodesic joining arithmetic and harmonic means)**:
#   Denoting the arithmetic mean :math:`P \nabla Q = \tfrac{1}{2}(P+Q)` and
#   harmonic mean :math:`P ! Q = 2(P^{-1}+Q^{-1})^{-1}`, the geodesic joining
#   them (used in learnable-mean SPD batch normalization) is *still* just a
#   single :math:`\varphi` map:
#
#   .. math::
#
#      (P \nabla Q) \#_t (P ! Q)
#      = \varphi\!\bigl(2^{2t-1}(1+\lambda)^{1-2t}\lambda^t,\; P, Q\bigr).

# Corollary D.1: Z = B Lambda^{-1/4}
Z_white = B * (lam.pow(-0.25)).unsqueeze(-2)
G_mean = airm_geometric_mean(P, Q)
err_d1_p = (Z_white.mT @ P @ Z_white - torch.diag(lam.pow(-0.5))).abs().max().item()
err_d1_q = (Z_white.mT @ Q @ Z_white - torch.diag(lam.pow(0.5))).abs().max().item()
err_d1_g = (
    (Z_white.mT @ G_mean @ Z_white - torch.eye(6, dtype=torch.float64))
    .abs()
    .max()
    .item()
)

# Lemma D.3 & Corollary D.3: H orthogonal, and (P^-1 Q)^{1/2} = (P # Q)^{-1} Q
T_pt = (B * lam.sqrt().unsqueeze(-2)) @ A
H_orth = P_sqrt @ T_pt @ Q_inv_sqrt
err_d3_orth = (
    (H_orth.mT @ H_orth - torch.eye(6, dtype=torch.float64)).abs().max().item()
)
err_d3_cor = (T_pt - torch.linalg.solve(G_mean, Q)).abs().max().item()

# Lemma D.4: psi(sqrt, P, Q) = P^-1 phi(sqrt, P, Q) = Q^-1 phi(inv_sqrt, Q, P)
phi_inv_sqrt_qp = gevd_phi(
    Q, P, fn=lambda x: x.rsqrt(), deriv=lambda x: -0.5 * x.pow(-1.5)
)
err_d4_a = (T_pt - torch.linalg.solve(P, G_mean)).abs().max().item()
err_d4_b = (T_pt - torch.linalg.solve(Q, phi_inv_sqrt_qp)).abs().max().item()

# Corollary D.6: (P #_t Q)^{-1} = B Lambda^{-t} B^T
dual_geo_exact = torch.linalg.inv(airm_geodesic(P, Q, t_val))
dual_geo_d6 = (B * lam.pow(-t_val).unsqueeze(-2)) @ B.mT
err_d6 = (dual_geo_exact - dual_geo_d6).abs().max().item()

assert (
    max(
        err_d1_p,
        err_d1_q,
        err_d1_g,
        err_d3_orth,
        err_d3_cor,
        err_d4_a,
        err_d4_b,
        err_d6,
    )
    < 1e-12
)
print("Appendix D identities verified (max abs diff, fp64):")
print(
    f"  Cor. D.1 whitening (P, Q, P#Q) = ({err_d1_p:.2e}, {err_d1_q:.2e}, {err_d1_g:.2e})"
)
print(f"  Lem. D.3 H^T H - I             = {err_d3_orth:.2e}")
print(f"  Cor. D.3 (P^-1 Q)^1/2-(P#Q)^-1Q= {err_d3_cor:.2e}")
print(f"  Lem. D.4 phi-psi duality       = ({err_d4_a:.2e}, {err_d4_b:.2e})")
print(f"  Cor. D.6 dual geodesic         = {err_d6:.2e}")

######################################################################
# Building Custom Differentiable Layers with :func:`~spd_learn.functional.gevd_phi` and :func:`~spd_learn.functional.gevd_psi`
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Because ``spd_learn`` exposes :func:`~spd_learn.functional.gevd_phi` and
# :func:`~spd_learn.functional.gevd_psi` publicly, any new scalar function
# :math:`f(\lambda)` and derivative :math:`f'(\lambda)` immediately gets
# exact Proposition 2/3 backpropagation (backed by
# :func:`~spd_learn.functional.loewner_generic`). Let us implement **Corollary
# D.5**—the differentiable arithmetic–harmonic geodesic—in five lines of
# PyTorch and verify both its forward accuracy and its gradients!


def arith_harm_geodesic(p, q, t=0.35):
    """Differentiable (P nabla Q) #_t (P ! Q) via Corollary D.5 and gevd_phi."""
    c = 2.0 ** (2.0 * t - 1.0)

    def fn(x):
        return c * (1.0 + x).pow(1.0 - 2.0 * t) * x.pow(t)

    def deriv(x):
        # d/dx [c (1+x)^{1-2t} x^t] = f(x) * (t/x + (1-2t)/(1+x))
        return fn(x) * (t / x + (1.0 - 2.0 * t) / (1.0 + x))

    return gevd_phi(p, q, fn=fn, deriv=deriv)


# Forward check against explicit (0.5*(P+Q)) #_t (2*(P^-1 + Q^-1)^-1)
P_arith = 0.5 * (P + Q)
P_harm = 2.0 * torch.linalg.inv(P_inv + Q_inv)
ah_ref = airm_geodesic(P_arith, P_harm, t_val)
ah_d5 = arith_harm_geodesic(P, Q, t_val)
err_d5 = (ah_ref - ah_d5).abs().max().item()
assert err_d5 < 1e-12

# Verify gradients of Corollary D.5 (gevd_phi) and a custom cube-root map (gevd_psi)
ok_d5 = torch.autograd.gradcheck(
    lambda p, q: arith_harm_geodesic(p, q, t=0.35),
    (P_g, Q_g),
    eps=1e-6,
    atol=1e-4,
    rtol=1e-3,
)
ok_psi = torch.autograd.gradcheck(
    lambda p, q: gevd_psi(
        p,
        q,
        fn=lambda x: x.pow(1.0 / 3.0),
        deriv=lambda x: (1.0 / 3.0) * x.pow(-2.0 / 3.0),
    ),
    (P_g, Q_g),
    eps=1e-6,
    atol=1e-4,
    rtol=1e-3,
)
assert ok_d5 and ok_psi
print(f"Cor. D.5 arithmetic-harmonic geodesic max diff = {err_d5:.2e} | gradcheck=PASS")
print("Custom gevd_psi(cbrt)                          | gradcheck=PASS")


######################################################################
# 5. Cancellation-Free Loewner Matrices and Sensitivity (Appendices A & E.1)
# --------------------------------------------------------------------------
#
# In spectral backpropagation, the off-diagonal entries of the Loewner matrix
# are divided differences:
#
# .. math::
#
#    K_{ij} = \frac{f(\lambda_i) - f(\lambda_j)}{\lambda_i - \lambda_j},
#    \qquad K_{ii} = f'(\lambda_i).
#
# As Appendix E.1 of :cite:t:`congedo2026newlook` highlights, standard
# implementations either subtract :math:`f(\lambda_i) - f(\lambda_j)` directly
# (losing up to 15 digits to **catastrophic cancellation** as
# :math:`\lambda_i \to \lambda_j`) or substitute :math:`f'(\lambda_i)` below an
# arbitrary threshold :math:`\tau` (breaking symmetry and creating a
# discontinuity at :math:`\tau`).
#
# Appendix E.1 derives **continuous, threshold-free, bitwise-symmetric**
# formulas (Eqs. 52–56) using ``expm1``, ``log1p``, and rationalized
# denominators:
#
# .. math::
#
#    K^{\sqrt{\cdot}}_{ij} = \frac{1}{\sqrt{\lambda_i} + \sqrt{\lambda_j}}, \qquad
#    K^{\exp}_{ij} = e^{\lambda_{\min}} \frac{\operatorname{expm1}(\Delta)}{\Delta},
#
# .. math::
#
#    K^{\log}_{ij} = \frac{\operatorname{log1p}(\Delta / \lambda_{\min})}{\Delta}, \qquad
#    K^{x^p}_{ij} = \lambda_{\min}^p \frac{\operatorname{expm1}\!\bigl(p\,\operatorname{log1p}(\Delta/\lambda_{\min})\bigr)}{\Delta},
#
# where :math:`\lambda_{\min} = \min(\lambda_i, \lambda_j)` and
# :math:`\Delta = |\lambda_i - \lambda_j|`. Let us audit ``spd_learn`` against
# 50-digit arbitrary-precision :mod:`decimal` arithmetic across
# :math:`\delta = |\lambda_i - \lambda_j| / \lambda_i \in [10^{-1}, 10^{-15}]`.

getcontext().prec = 50


def _decimal_loewner_ref(op_name, x_f, y_f, p=0.37):
    """50-digit arbitrary-precision Loewner ground truth."""
    x = Decimal.from_float(float(x_f))
    y = Decimal.from_float(float(y_f))
    diff = x - y
    if op_name == "exp":
        return float((x.exp() - y.exp()) / diff)
    if op_name == "log":
        return float((x.ln() - y.ln()) / diff)
    if op_name == "sqrt":
        return float((x.sqrt() - y.sqrt()) / diff)
    if op_name == "pow":
        pd = Decimal(str(p))
        return float(((pd * x.ln()).exp() - (pd * y.ln()).exp()) / diff)
    raise ValueError(op_name)


deltas = np.logspace(-1, -15, 29)
base_x = 2.5
p_exp = 0.37
ops_audit = [
    ("exp", loewner_exp, lambda a, b: (torch.exp(a) - torch.exp(b)) / (a - b), C_BLUE),
    (
        "log",
        loewner_log,
        lambda a, b: (torch.log(a) - torch.log(b)) / (a - b),
        C_ORANGE,
    ),
    (
        "sqrt",
        loewner_sqrt,
        lambda a, b: (torch.sqrt(a) - torch.sqrt(b)) / (a - b),
        C_GREEN,
    ),
    (
        f"pow (p={p_exp})",
        lambda lam_in: loewner_power(lam_in, p_exp),
        lambda a, b: (a.pow(p_exp) - b.pow(p_exp)) / (a - b),
        C_PURPLE,
    ),
]

naive_errs = {name: [] for name, _, _, _ in ops_audit}
stable_errs = {name: [] for name, _, _, _ in ops_audit}

for d in deltas:
    x_t = torch.tensor(base_x, dtype=torch.float64)
    y_t = torch.tensor(base_x * (1.0 + d), dtype=torch.float64)
    pair = torch.stack([x_t, y_t])
    for name, stable_fn, naive_fn, _ in ops_audit:
        key = "pow" if name.startswith("pow") else name
        ref = _decimal_loewner_ref(key, x_t.item(), y_t.item(), p=p_exp)
        k_stable = stable_fn(pair)[0, 1].item()
        k_naive = naive_fn(x_t, y_t).item()
        stable_errs[name].append(max(abs(k_stable - ref) / abs(ref), 1e-17))
        naive_errs[name].append(max(abs(k_naive - ref) / abs(ref), 1e-17))

print("Max relative error at delta = 1e-15 (fp64, vs 50-digit Decimal):")
for name, _, _, _ in ops_audit:
    print(
        f"  {name:14s}: naive = {naive_errs[name][-1]:.2e}  |  spd_learn = {stable_errs[name][-1]:.2e}"
    )

# Visualize cancellation sweep + clustered 22-channel EEG Loewner heatmap
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), constrained_layout=True)

for name, _, _, col in ops_audit:
    ax1.loglog(
        deltas,
        naive_errs[name],
        ls="--",
        lw=1.6,
        alpha=0.75,
        color=col,
        label=f"{name} (naive)",
    )
    ax1.loglog(
        deltas,
        stable_errs[name],
        ls="-",
        lw=2.2,
        color=col,
        label=f"{name} (spd_learn)",
    )

ax1.axhline(np.finfo(np.float64).eps, color=C_GRAY, ls=":", lw=1.2)
ax1.text(
    2e-15,
    np.finfo(np.float64).eps * 2.2,
    r"$\varepsilon_{\mathrm{fp64}} \approx 2.2\times 10^{-16}$",
    fontsize=8.5,
    color=C_GRAY,
)
ax1.invert_xaxis()
ax1.set_xlabel(
    r"Relative eigenvalue gap $\delta = |\lambda_i - \lambda_j| / \lambda_i$"
)
ax1.set_ylabel("Relative error vs 50-digit reference")
ax1.set_title("(a) Catastrophic Cancellation vs Appendix E.1 Formulas")
ax1.legend(ncol=2, fontsize=7.5, loc="upper left")

# Clustered 22-channel EEG-like spectrum (adjacent eigenvalues differ by 1e-13)
lam_eeg = torch.tensor(
    [0.08 * (1 + i * 1e-13) for i in range(6)]
    + [0.55 * (1 + i * 1e-13) for i in range(8)]
    + [3.2 * (1 + i * 1e-13) for i in range(8)],
    dtype=torch.float64,
)
diff_mat = lam_eeg.unsqueeze(-1) - lam_eeg.unsqueeze(-2)
eye_mask = torch.eye(22, dtype=torch.bool)
k_log_naive = torch.where(
    eye_mask,
    1.0 / lam_eeg.unsqueeze(-1),
    (lam_eeg.log().unsqueeze(-1) - lam_eeg.log().unsqueeze(-2))
    / diff_mat.where(~eye_mask, torch.ones_like(diff_mat)),
)
k_log_stable = loewner_log(lam_eeg)
rel_heatmap = ((k_log_naive - k_log_stable).abs() / k_log_stable.abs()).clamp(min=1e-16)

im = ax2.imshow(
    np.log10(rel_heatmap.numpy()), cmap="magma", vmin=-16, vmax=-1, origin="upper"
)
cbar = fig.colorbar(im, ax=ax2, shrink=0.88)
cbar.set_label(r"$\log_{10}$ relative error of naive Loewner")
ax2.set_xlabel("Eigenvalue index $j$")
ax2.set_ylabel("Eigenvalue index $i$")
ax2.set_title("(b) Naive Error on Clustered 22-Ch EEG Spectrum")
plt.show()

######################################################################
# Sensitivity Hierarchy of Spectral Functions (Appendix A, Table 8)
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Appendix A of :cite:t:`congedo2026newlook` also characterizes how spectral
# conditioning propagates through each function via its worst-case derivative
# at the spectrum bounds :math:`\frac{1}{\sigma} \le |\lambda_i| \le \rho`
# (where :math:`\kappa(\Lambda) \le \rho \sigma = \kappa(P)\kappa(Q)`):
#
# .. list-table:: Worst-case derivative growth (Table 8 of :cite:p:`congedo2026newlook`)
#    :header-rows: 1
#    :widths: 22 20 22 36
#
#    * - Function :math:`f(s)`
#      - Derivative :math:`f'(s)`
#      - Worst-Case Bound
#      - Practical Consequence
#    * - :math:`\sqrt{s}`
#      - :math:`\tfrac{1}{2} s^{-1/2}`
#      - :math:`\tfrac{1}{2}\sigma^{1/2}`
#      - Mildest sensitivity (sublinear, exp. :math:`1/2`)
#    * - :math:`s^t,\; t \in (0, 1)`
#      - :math:`t s^{t-1}`
#      - :math:`t \sigma^{1-t}`
#      - Sublinear, exponent :math:`1 - t \in (0, 1)`
#    * - :math:`\log(s)`
#      - :math:`s^{-1}`
#      - :math:`\sigma`
#      - Linear in small eigenvalues; regularize :math:`\lambda_{\min}`
#    * - :math:`s^{-1/2}`
#      - :math:`-\tfrac{1}{2} s^{-3/2}`
#      - :math:`\tfrac{1}{2}\sigma^{3/2}`
#      - Superlinear; :math:`1000\times` :math:`\sigma` amplifies error :math:`31{,}623\times`
#    * - :math:`\exp(s)`
#      - :math:`e^s`
#      - :math:`e^\rho`
#      - **Exponential**; overflows once :math:`s_{\max} > 88.7` (fp32) / :math:`709.8` (fp64)
#
# In particular, ``exp_map_airm`` overflows in the forward pass as soon as the
# largest generalized singular value exceeds :math:`\log(\mu)` (and in the
# backward pass under a quadratic loss at half that threshold,
# :math:`s_{\max} \gtrsim 354.9` in fp64, because :math:`\bar{Y}` and
# :math:`K^{\exp}` both scale as :math:`e^{s_{\max}}`).


######################################################################
# 6. Degenerate Spectra and Jacobi Preconditioning (Appendix E.2)
# ---------------------------------------------------------------
#
# Two edge cases routinely arise in Riemannian deep learning:
#
# 1. **Exact repeated (degenerate) eigenvalues** — e.g. at initialization when
#    :math:`P = I` and :math:`Q = 2I`. Because ``spd_learn`` evaluates the
#    exact limits :math:`K_{ii} = f'(\lambda_i)` without dividing by zero,
#    gradients remain exact and finite with zero perturbation.
# 2. **Poorly scaled / ill-conditioned matrices** — e.g., multi-modal EEG/MEG
#    or heteroscedastic channels spanning many orders of magnitude. Appendix E.2
#    recommends **Jacobi diagonal congruence preconditioning**
#    :math:`D = \operatorname{diag}(P)^{-1/2}`, transforming :math:`(P, Q)` to
#    :math:`(D P D, D Q D)` (whose diagonal is identically :math:`1`) before
#    Cholesky factorization. By congruence invariance (Table 1), the
#    generalized eigenvalues :math:`\Lambda` are mathematically unchanged while
#    the Cholesky condition number drops dramatically.

I4 = torch.eye(4, dtype=torch.float64)
P_deg = I4.clone().requires_grad_(True)
Q_deg = (2.0 * I4).requires_grad_(True)
V_deg = (make_sym(4, 4, seed=30) * 0.25).requires_grad_(True)

for label, fn, args in [
    ("log_map_airm(I, 2I)", lambda p, q: log_map_airm(p, q), (P_deg, Q_deg)),
    (
        "airm_geometric_mean(I, 2I)",
        lambda p, q: airm_geometric_mean(p, q),
        (P_deg, Q_deg),
    ),
    (
        "parallel_transport_airm(V, I, 2I)",
        lambda v, p, q: parallel_transport_airm(v, p, q),
        (V_deg, P_deg, Q_deg),
    ),
]:
    ok = torch.autograd.gradcheck(fn, args, eps=1e-6, atol=1e-4, rtol=1e-3)
    assert ok
    print(f"  Degenerate gradcheck {label:34s}: PASS")

# Sweep heteroscedastic diagonal channel scaling cond(P) in [10^2, 10^16]
conds = np.logspace(2, 16, 8)
err_evd, err_unprecond, err_precond = [], [], []

base_P = make_spd(12, 12, cond=5.0, seed=70)
base_Q = make_spd(12, 12, cond=5.0, seed=71)
# Ground truth from well-conditioned unscaled pair (exact by Table 1 congruence invariance)
d_true = airm_distance(base_P, base_Q).item()

for c in conds:
    scales = torch.logspace(0.0, np.log10(c) / 2.0, 12, dtype=torch.float64)
    D_scale = torch.diag(scales)
    P_scaled = D_scale @ base_P @ D_scale
    Q_scaled = D_scale @ base_Q @ D_scale

    _, p_inv_sqrt_s = matrix_sqrt_inv.apply(P_scaled)
    d_evd = matrix_log.apply(p_inv_sqrt_s @ Q_scaled @ p_inv_sqrt_s).norm().item()
    d_raw = gevd_airm_distance(P_scaled, Q_scaled, precond=False).item()
    d_pre = gevd_airm_distance(P_scaled, Q_scaled, precond=True).item()

    err_evd.append(max(abs(d_evd - d_true) / d_true, 1e-16))
    err_unprecond.append(max(abs(d_raw - d_true) / d_true, 1e-16))
    err_precond.append(max(abs(d_pre - d_true) / d_true, 1e-16))

fig, ax = plt.subplots(figsize=(8.0, 4.0), constrained_layout=True)
ax.loglog(conds, err_evd, "^:", color=C_GRAY, lw=2.0, label="Classical EVD path")
ax.loglog(
    conds,
    err_unprecond,
    "o--",
    color=C_ORANGE,
    lw=2.0,
    label="Unified GEVD (precond=False)",
)
ax.loglog(
    conds,
    err_precond,
    "s-",
    color=C_BLUE,
    lw=2.2,
    label="Unified GEVD + Jacobi (precond=True)",
)
ax.axhline(np.finfo(np.float64).eps, color=C_GRAY, ls=":", lw=1.1, alpha=0.8)
ax.text(
    2.5e13,
    np.finfo(np.float64).eps * 3.0,
    r"$\varepsilon_{\mathrm{fp64}}$",
    fontsize=9,
    color=C_GRAY,
)
ax.set_xlabel(r"Channel-scaling condition number $\kappa(P)$")
ax.set_ylabel("Relative error in AIRM distance")
ax.set_title("§4.1 & Appendix E.2: Classical EVD vs GEVD Under Poor Channel Scaling")
ax.legend(loc="upper left", fontsize=9)
plt.show()


######################################################################
# 7. Computational Efficiency (§4.2) and Optional ``spd-ops`` Acceleration
# ------------------------------------------------------------------------
#
# Section 4.2 (Tables 5–6) of :cite:t:`congedo2026newlook` compares the
# GEVD algorithmic path against the classical EVD path. Even in **100% pure
# PyTorch**, replacing two or three EVDs with a single Cholesky + EVD
# consistently speeds up forward + backward passes across batched SPD matrices.
#
# When even lower latency is desired—fusing the Appendix E.1 Loewner formulas
# and Proposition 2/3 Hadamard pullbacks into a single pass without
# materializing :math:`K` or :math:`Z`—the optional companion library
# `spd-ops <https://github.com/spdlearn/spd-ops>`_ plugs into ``spd_learn`` via
# a reversible runtime hook while keeping ``spd_learn`` itself pure PyTorch:
#
# .. code-block:: python
#
#    # pip install git+https://github.com/spdlearn/spd-ops.git
#    import spd_ops
#
#    with spd_ops.enabled():
#        # CPU: C++/OpenMP | Apple Silicon: Metal | CUDA/ROCm: Triton
#        Y = log_map_airm(P, Q)
#        Y.sum().backward()
#
# Below we time forward + backward latency on a typical EEG mini-batch
# ``(16, 32, 32)`` in ``float32``. If ``spd-ops`` is installed, a third bar
# shows the additional fused-kernel speedup automatically.


def _bench_fwd_bwd(fn, *tensors, warmup=3, iters=12):
    """Return median forward + backward wall-clock latency in milliseconds."""
    for _ in range(warmup):
        xs = [t.detach().clone().requires_grad_(True) for t in tensors]
        fn(*xs).sum().backward()
    times_ms = []
    for _ in range(iters):
        xs = [t.detach().clone().requires_grad_(True) for t in tensors]
        t0 = time.perf_counter()
        fn(*xs).sum().backward()
        times_ms.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times_ms))


def _evd_log_map(p, q):
    ps, pis = matrix_sqrt_inv.apply(p)
    return ps @ matrix_log.apply(pis @ q @ pis) @ ps


def _evd_exp_map(p, v):
    ps, pis = matrix_sqrt_inv.apply(p)
    return ps @ matrix_exp.apply(pis @ v @ pis) @ ps


def _evd_geodesic(p, q):
    ps, pis = matrix_sqrt_inv.apply(p)
    return ps @ matrix_power.apply(pis @ q @ pis, 0.35) @ ps


def _evd_transport(p, q, v):
    qs, qis = matrix_sqrt_inv.apply(q)
    e = qis @ matrix_power.apply(qis @ p @ qis, -0.5) @ qs
    return e.mT @ v @ e


P_b = make_spd(16, 32, 32, cond=20.0, dtype=torch.float32, seed=80)
Q_b = make_spd(16, 32, 32, cond=20.0, dtype=torch.float32, seed=81)
V_b = make_sym(16, 32, 32, dtype=torch.float32, seed=82) * 0.25

bench_ops = [
    ("log_map", _evd_log_map, log_map_airm, (P_b, Q_b)),
    ("exp_map", _evd_exp_map, exp_map_airm, (P_b, V_b)),
    (
        "geodesic",
        _evd_geodesic,
        lambda p, q: airm_geodesic(p, q, 0.35),
        (P_b, Q_b),
    ),
    (
        "transport",
        lambda p, q: _evd_transport(p, q, V_b),
        lambda p, q: parallel_transport_airm(V_b, p, q),
        (P_b, Q_b),
    ),
]

op_names, evd_times, gevd_times, ops_times = [], [], [], []
for name, fn_evd, fn_gevd, inputs in bench_ops:
    t_evd = _bench_fwd_bwd(fn_evd, *inputs)
    t_gevd = _bench_fwd_bwd(fn_gevd, *inputs)
    op_names.append(name)
    evd_times.append(t_evd)
    gevd_times.append(t_gevd)
    if HAS_SPD_OPS:
        with spd_ops.enabled():
            t_ops = _bench_fwd_bwd(fn_gevd, *inputs)
        ops_times.append(t_ops)
        print(
            f"  {name:10s}: EVD={t_evd:6.2f} ms | GEVD={t_gevd:6.2f} ms "
            f"({t_evd / t_gevd:.2f}x) | +spd-ops={t_ops:6.2f} ms ({t_evd / t_ops:.2f}x)"
        )
    else:
        print(
            f"  {name:10s}: EVD={t_evd:6.2f} ms | GEVD={t_gevd:6.2f} ms "
            f"({t_evd / t_gevd:.2f}x)"
        )

if not HAS_SPD_OPS:
    print(
        "\nTip: install optional fused kernels with "
        "`pip install git+https://github.com/spdlearn/spd-ops.git` "
        "to enable C++/Metal/Triton acceleration."
    )

fig, ax = plt.subplots(figsize=(8.0, 4.0), constrained_layout=True)
x = np.arange(len(op_names))
if HAS_SPD_OPS:
    w = 0.26
    ax.bar(x - w, evd_times, w, label="Classical EVD path", color=C_GRAY, alpha=0.75)
    ax.bar(x, gevd_times, w, label="Unified GEVD (PyTorch)", color=C_BLUE)
    ax.bar(x + w, ops_times, w, label="Unified GEVD + spd-ops", color=C_ORANGE)
    for i, (te, to) in enumerate(zip(evd_times, ops_times)):
        ax.text(
            x[i] + w,
            to + 0.04 * max(evd_times),
            f"{te / to:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=C_ORANGE,
        )
else:
    w = 0.34
    ax.bar(
        x - w / 2, evd_times, w, label="Classical EVD path", color=C_GRAY, alpha=0.75
    )
    ax.bar(x + w / 2, gevd_times, w, label="Unified GEVD (PyTorch)", color=C_BLUE)
    for i, (te, tg) in enumerate(zip(evd_times, gevd_times)):
        ax.text(
            x[i] + w / 2,
            tg + 0.04 * max(evd_times),
            f"{te / tg:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=C_BLUE,
        )

ax.set_xticks(x)
ax.set_xticklabels(op_names)
ax.set_ylabel("Forward + Backward latency (ms)")
ax.set_title(
    "§4.2 Efficiency: Classical EVD vs Unified GEVD — Batch (16, 32, 32), float32"
)
ax.set_ylim(0, max(evd_times) * 1.32)
ax.legend(loc="upper right", fontsize=9)
plt.show()


######################################################################
# Summary
# -------
#
# In this tutorial we walked through the core contributions of
# :cite:t:`congedo2026newlook` (and ``ChainRulesSPD.jl``
# :cite:p:`congedo2026chainrulesspd`) as implemented in ``spd_learn``:
#
# - **One decomposition, two functions**: Joint diagonalization replaces 2–3
#   EVDs with a single Cholesky-reduced GEVD and unifies every core AIRM
#   operation through :math:`\varphi` (Proposition 1) and :math:`\psi`
#   (Corollary 1), requiring only two closed-form pullbacks (Propositions 2 & 3).
# - **Direct parallel transport & new identities**: :math:`\psi(\sqrt{\cdot}, P, Q)`
#   enables true parallel transport without Schur decompositions (unlocking
#   direct parallel-transport BatchNorm, Eq. 31), while Appendix D yields compact
#   identities such as the differentiable arithmetic–harmonic geodesic
#   (Corollary D.5) via :func:`~spd_learn.functional.gevd_phi`.
# - **Precision without thresholds**: Appendix E.1 eliminates catastrophic
#   cancellation in Loewner matrices across float32 and float64, Appendix A
#   (Table 8) characterizes exponential sensitivity of ``exp_map_airm``, and
#   Appendix E.2 (``precond=True``) protects poorly scaled matrices.
# - **Pure PyTorch first, native fusion optional**: Everything above runs out
#   of the box in pure PyTorch, and optional
#   `spd-ops <https://github.com/spdlearn/spd-ops>`_ kernels accelerate the
#   Loewner + Hadamard pullbacks on CPU, Apple Silicon, and CUDA/ROCm.
#
# .. seealso::
#
#    - :ref:`spd-concepts-tutorial` -- Introduction to SPD matrices and AIRM geometry
#    - :ref:`tutorial-numerical-precision` -- Choosing float32 vs float64 and stability thresholds
#    - :ref:`numerical_stability` -- Numerical stability reference guide
#    - :ref:`geometric_concepts` -- Mathematical foundations of Riemannian metrics
#    - `spd-ops <https://github.com/spdlearn/spd-ops>`_ -- Optional fused C++/Metal/Triton kernels
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
#
