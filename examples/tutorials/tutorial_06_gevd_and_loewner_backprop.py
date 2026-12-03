# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-gevd-loewner:

A New Look at the SPD Manifold: Paper Showcase & Executable Walkthrough
=======================================================================

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **TRANSACTIONS ON MACHINE LEARNING RESEARCH · 12/2026 · PAPER SHOWCASE**

   *A New Look at the Riemannian Manifold of Positive Definite Matrices*

   **Marco Congedo** :sup:`1` · **Rajendra Bhatia** :sup:`2` · **Florent Bouchard** :sup:`3`

   :sup:`1` GIPSA-lab, University Grenoble-Alpes, CNRS, Grenoble-INP (Grenoble, France) ·
   :sup:`2` Department of Mathematics, Ashoka University (Sonipat, India) ·
   :sup:`3` L2S, University Paris-Saclay, CNRS, CentraleSupélec (Gif-sur-Yvette, France)

   Paper: `OpenReview (txJmrkxLxk) <https://openreview.net/forum?id=txJmrkxLxk>`_ ·
   Julia reference: `ChainRulesSPD.jl <https://github.com/Marco-Congedo/ChainRulesSPD.jl>`_ (MIT) ·
   PyTorch implementation: :mod:`spd_learn.functional.gevd` & :mod:`spd_learn.functional.loewner`

.. grid:: 1 1 3 3
   :gutter: 3

   .. grid-item-card:: 1 GEVD
      :text-align: center

      Replaces 2–3 symmetric EVDs across distance, geodesic, Log, Exp, and parallel transport.

   .. grid-item-card:: 2 Pullbacks
      :text-align: center

      Propositions 2 (:math:`\varphi`) and 3 (:math:`\psi`) differentiate every core AIRM map.

   .. grid-item-card:: 0 Cutoffs
      :text-align: center

      Appendix E.1 Loewner formulas hold ~:math:`10^{-16}` accuracy down to :math:`\delta = 10^{-15}`.

Riemannian Neural Networks (RieNNs) trained on EEG or hyperspectral covariance
matrices spend most of their compute budget inside a handful of two-matrix
operations on the Symmetric Positive Definite (SPD) manifold :math:`\spd`
endowed with the Affine-Invariant Riemannian Metric (AIRM): geodesics,
geometric means, logarithmic and exponential maps, distances, and parallel
transport. Textbook autograd implementations evaluate each of these through
two or three separate eigendecompositions (EVDs), rely on ad-hoc workarounds
for non-symmetric matrix square roots, and lose precision whenever eigenvalues
cluster.

:cite:t:`congedo2026newlook` (with companion Julia package ``ChainRulesSPD.jl``
:cite:p:`congedo2026chainrulesspd`) shows that all of these operations are
instances of **one joint diagonalization** and **two master functions**,
:math:`\varphi` and :math:`\psi`. By the end of this walkthrough, you will see
*why* a single generalized eigenproblem suffices, *where* classical EVD paths
and naive Loewner matrices silently lose up to 15 digits of precision, *how*
``spd_learn`` implements every proposition and appendix identity in pure
PyTorch, and *when* optional fused native kernels from
`spd-ops <https://github.com/spdlearn/spd-ops>`_ accelerate the remaining
pullback overhead.

.. contents:: Story outline
   :local:
   :depth: 2

**Estimated runtime**: < 15 seconds on CPU (no external downloads required).
"""

######################################################################
# Setup: MOABB-Inspired Visual Grammar and Synthetic SPD Fixtures
# ---------------------------------------------------------------
#
# Every quantitative claim in this showcase is reproduced directly in PyTorch
# on synthetic SPD matrices (with 50-digit :mod:`decimal` ground truth for the
# Loewner cancellation audit). Figures follow the Economist-inspired
# :mod:`moabb` palette (deep navy, green-teal, sky blue, purple, amber, muted
# coral) with consistent semantic roles throughout the tutorial:
#
# - **Muted coral / slate** marks classical EVD baselines and naive formulas.
# - **Green-teal / deep navy** marks the unified GEVD path and Jacobi
#   preconditioning from :cite:t:`congedo2026newlook`.
# - **Warm amber** highlights optional fused ``spd-ops`` kernels.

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

# MOABB brand palette (CVD-friendly Wong + ColorBrewer spread)
MOABB_NAVY = "#2F3E5C"
MOABB_TEAL = "#1B9E77"
MOABB_SKY = "#56B4E9"
MOABB_PURPLE = "#7E63B8"
MOABB_AMBER = "#E69F00"
MOABB_CORAL = "#D55E5E"
MOABB_DARK_TEXT = "#1b3a57"
GRID_COLOR = "#758D99"

DEFAULT_SOURCE = (
    "Source: Congedo, Bhatia & Bouchard (TMLR 2026) · Reproduced in SPD Learn"
)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "text.color": MOABB_DARK_TEXT,
        "axes.labelcolor": MOABB_DARK_TEXT,
        "xtick.color": MOABB_DARK_TEXT,
        "ytick.color": MOABB_DARK_TEXT,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": GRID_COLOR,
        "grid.alpha": 0.28,
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "none",
        "legend.framealpha": 0.92,
    }
)


def style_moabb_figure(
    fig,
    axes,
    title: str,
    subtitle: str,
    *,
    source: str = DEFAULT_SOURCE,
    grid_axis: str = "both",
    keep_left_spine: bool = False,
    wspace: float = 0.28,
):
    """Apply the MOABB/Economist visual header, clean spines, and source footer."""
    ax_list = list(np.atleast_1d(axes).ravel())
    for ax in ax_list:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(keep_left_spine)
        if keep_left_spine:
            ax.spines["left"].set_color(GRID_COLOR)
            ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_color(GRID_COLOR)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.tick_params(axis="both", which="both", length=0, colors=MOABB_DARK_TEXT)
        if grid_axis == "y":
            ax.grid(True, axis="y", color=GRID_COLOR, alpha=0.28, linewidth=0.6)
            ax.grid(False, axis="x")
        elif grid_axis == "both":
            ax.grid(True, axis="both", color=GRID_COLOR, alpha=0.28, linewidth=0.6)
        elif grid_axis == "none":
            ax.grid(False)

    # Economist/MOABB signature top rule (navy line + teal accent tab)
    fig.patches.append(
        plt.Rectangle(
            (0.06, 0.955),
            0.88,
            0.008,
            transform=fig.transFigure,
            clip_on=False,
            facecolor=MOABB_NAVY,
            edgecolor="none",
        )
    )
    fig.patches.append(
        plt.Rectangle(
            (0.06, 0.946),
            0.045,
            0.009,
            transform=fig.transFigure,
            clip_on=False,
            facecolor=MOABB_TEAL,
            edgecolor="none",
        )
    )
    fig.text(
        0.06,
        0.928,
        title,
        fontsize=13,
        fontweight="bold",
        color=MOABB_DARK_TEXT,
        ha="left",
        va="top",
    )
    fig.text(
        0.06,
        0.872,
        subtitle,
        fontsize=9.8,
        color=GRID_COLOR,
        ha="left",
        va="top",
    )
    fig.text(
        0.06,
        0.018,
        source,
        fontsize=8.2,
        fontstyle="italic",
        color=GRID_COLOR,
        ha="left",
        va="bottom",
    )
    fig.subplots_adjust(left=0.075, right=0.96, top=0.77, bottom=0.16, wspace=wspace)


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


def spd_ellipse(mat_2x2, n_pts=200):
    """Return (x, y) contour of the 2D SPD ellipse {x : x^T M^{-1} x = 1}."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts)
    circle = np.stack([np.cos(theta), np.sin(theta)], axis=0)
    evals, evecs = np.linalg.eigh(mat_2x2)
    return evecs @ np.diag(np.sqrt(evals)) @ circle


print(f"PyTorch: {torch.__version__} | optional spd-ops installed: {HAS_SPD_OPS}")


######################################################################
# 1. The Hidden Cost of Textbook AIRM: Symmetries and the Three-EVD Bottleneck
# ----------------------------------------------------------------------------
#
# Why do practitioners care so deeply about the Affine-Invariant Riemannian
# Metric (AIRM) on :math:`\spd` in the first place? Section 2 (Table 1) of
# :cite:t:`congedo2026newlook` highlights two defining invariances:
#
# - **Congruence (affine) invariance** holds across *all five* core operations
#   under any invertible spatial mixing :math:`X \in \mathrm{GL}(n)` (for
#   example, linear re-referencing or volume conduction in EEG):
#
#   .. math::
#
#      \delta_R(X^\top P X, X^\top Q X) = \delta_R(P, Q), \qquad
#      (X^\top P X) \#_t (X^\top Q X) = X^\top (P \#_t Q) X,
#
#   and identically for :math:`\Exp{P}(\xi)`, :math:`\Log{P}(Q)`, and parallel
#   transport :math:`P_{P \to Q}(S)`.
# - **Inversion invariance (self-duality)** holds for distance, geodesic, and
#   parallel transport (:math:`P^{-1} \#_t Q^{-1} = (P \#_t Q)^{-1}`), but
#   **not** for :math:`\Exp{P}` or :math:`\Log{P}`.
#
# Any fast algorithm must preserve every row of Table 1 to machine precision.
# Yet textbook PyTorch libraries pay a steep price for these symmetries:
# evaluating :math:`P^{1/2} f(P^{-1/2} Q P^{-1/2}) P^{1/2}` demands **two full
# symmetric EVDs**, and parallel transport—needing the non-symmetric square
# root :math:`(P^{-1} Q)^{1/2}` whose Schur pullback is absent from autograd—
# falls back to the **three-EVD workaround** (Eq. 9 of
# :cite:p:`congedo2026newlook`):
#
# .. math::
#
#    (P^{-1} Q)^{1/2} = Q^{-1/2}\bigl(Q^{-1/2} P Q^{-1/2}\bigr)^{-1/2} Q^{1/2}.
#
# Before replacing that multi-EVD machinery, let us establish our baseline by
# verifying every symmetry in Table 1 numerically on :math:`6 \times 6` SPD
# matrices.

P = make_spd(6, 6, cond=15.0, seed=10)
Q = make_spd(6, 6, cond=15.0, seed=11)
S = make_spd(6, 6, cond=12.0, seed=12)
xi = make_sym(6, 6, seed=13) * 0.4

gen_x = torch.Generator().manual_seed(99)
X = torch.randn(6, 6, generator=gen_x, dtype=torch.float64)
X_inv = torch.linalg.inv(X)

Px, Qx, Sx, xix = X.mT @ P @ X, X.mT @ Q @ X, X.mT @ S @ X, X.mT @ xi @ X
P_inv, Q_inv, S_inv = torch.linalg.inv(P), torch.linalg.inv(Q), torch.linalg.inv(S)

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
    ("Log map Log_P(Q)", log_map_airm(P, Q), X_inv.mT @ log_map_airm(Px, Qx) @ X_inv),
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
print("\nTable 1 — Inversion invariance (self-duality, fp64):")
print(f"  Distance  |d(P,Q) - d(P^-1, Q^-1)|           = {inv_dist:.2e}")
print(f"  Geodesic  |P#_t Q - (P^-1 #_t Q^-1)^-1|      = {inv_geo:.2e}")
print(f"  Transport |PT(S) - PT_inv(S^-1)^-1|          = {inv_pt:.2e}")
print(
    "  Log map   |Log_P(Q) - (Log_{P^-1}(Q^-1))^-1| = "
    f"{(log_map_airm(P, Q) - torch.linalg.inv(log_map_airm(P_inv, Q_inv))).abs().max().item():.2e}"
    "  (not self-dual, matching Table 1)"
)


######################################################################
# 2. One Decomposition, Two Master Functions: Joint Diagonalization Unifies AIRM
# ------------------------------------------------------------------------------
#
# Can we keep every invariance in Table 1 while cutting those 2–3 EVDs down to
# one? Section 3 of :cite:t:`congedo2026newlook` shows that the answer rests on
# a single classical object: the **joint diagonalizer** :math:`B` of the pair
# :math:`(P \in \spd, Q \in \syms)` (Eqs. 11–15):
#
# .. math::
#
#    B^\top P B = I, \qquad B^\top Q B = \Lambda, \qquad
#    A := B^{-1} = B^\top P,
#
# which immediately factors both matrices and their product as
# :math:`P = A^\top A`, :math:`Q = A^\top \Lambda A`, and
# :math:`P^{-1} Q = B \Lambda A`. Via Cholesky reduction :math:`P = L L^\top`
# and one symmetric EVD :math:`L^{-1} Q L^{-\top} = U \Lambda U^\top`, we
# obtain :math:`A = (L U)^\top` and :math:`B = L^{-\top} U` **without ever
# inverting a dense matrix** (Corollaries D.7a/b).
#
# Three results then collapse the entire AIRM API onto :math:`(\Lambda, A, B)`:
#
# - **Remark 1 (Eq. 16)**: Every divergence in the :math:`\alpha\beta`-logdet
#   family—AIRM :math:`\delta_R^2(P, Q) = \mathrm{tr}(\log^2 \Lambda)`,
#   Jeffrey, Stein, and Burg—depends *solely* on :math:`\Lambda`.
# - **Proposition 1 (Eqs. 19–23)**: Kubo & Ando's :math:`\varphi` function
#   :math:`\varphi(f, P, Q) := P f(P^{-1} Q) = A^\top f(\Lambda) A` covers the
#   geodesic, geometric mean, logarithmic map, and exponential map.
# - **Corollary 1 (Eqs. 24–25)**: The companion function
#   :math:`\psi(f, P, Q) := f(P^{-1} Q) = B f(\Lambda) A` evaluates the
#   non-symmetric square root :math:`T = \psi(\sqrt{\cdot}, P, Q) = B \Lambda^{1/2} A`
#   directly, yielding parallel transport :math:`P_{P \to Q}(S) = T^\top S T`.
#
# .. list-table:: Unification and decomposition cost (Table 2 of :cite:p:`congedo2026newlook`)
#    :header-rows: 1
#    :widths: 22 16 25 17 20
#
#    * - AIRM Operation
#      - Scalar :math:`f(\lambda)`
#      - GEVD Formula
#      - EVD vs. GEVD
#      - ``spd_learn`` API
#    * - Distance :math:`\dairm{P}{Q}`
#      - :math:`\log(\lambda)`
#      - :math:`\|\log(\Lambda)\|_2` (Rem. 1)
#      - 2 EVD → 1 Chol+1 EVD
#      - :func:`~spd_learn.functional.airm_distance`
#    * - Geodesic :math:`P \#_t Q`
#      - :math:`\lambda^t`
#      - :math:`\varphi(\lambda^t, P, Q) = A^\top \Lambda^t A`
#      - 2 EVD → 1 Chol+1 EVD
#      - :func:`~spd_learn.functional.airm_geodesic`
#    * - Geometric mean :math:`P \# Q`
#      - :math:`\sqrt{\lambda}`
#      - :math:`\varphi(\sqrt{\cdot}, P, Q) = A^\top \Lambda^{1/2} A`
#      - 2 EVD → 1 Chol+1 EVD
#      - :func:`~spd_learn.functional.airm_geometric_mean`
#    * - Logarithmic map :math:`\Log{P}(Q)`
#      - :math:`\log(\lambda)`
#      - :math:`\varphi(\log, P, Q) = A^\top \log(\Lambda) A`
#      - 2 EVD → 1 Chol+1 EVD
#      - :func:`~spd_learn.functional.log_map_airm`
#    * - Exponential map :math:`\Exp{P}(\xi)`
#      - :math:`\exp(\lambda)`
#      - :math:`\varphi(\exp, P, \xi) = A^\top \exp(\Lambda) A`
#      - 2 EVD → 1 Chol+1 EVD
#      - :func:`~spd_learn.functional.exp_map_airm`
#    * - Parallel transport :math:`P_{P\to Q}(S)`
#      - :math:`\sqrt{\lambda}`
#      - :math:`T^\top S T,\; T = \psi(\sqrt{\cdot}, P, Q)`
#      - 2–3 EVD → 1 Chol+1 EVD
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

# Remark 1: three alpha-beta-logdet divergences from the same Lambda
airm_d2_lam = lam.log().square().sum()
jeffrey_div = 0.5 * (lam + 1.0 / lam - 2.0).sum()
stein_div = (torch.log(0.5 * (1.0 + lam)) - 0.5 * torch.log(lam)).sum()
assert abs(airm_d2_lam.sqrt().item() - airm_distance(P, Q).item()) < 1e-13
print(
    f"\nRemark 1 divergences from single Lambda: "
    f"AIRM^2={airm_d2_lam.item():.4f}, Jeffrey={jeffrey_div.item():.4f}, "
    f"Stein={stein_div.item():.4f}"
)

# Exact parity between GEVD and classical multi-EVD / Eq. (9) workaround
P_sqrt, P_inv_sqrt = matrix_sqrt_inv.apply(P)
Q_sqrt, Q_inv_sqrt = matrix_sqrt_inv.apply(Q)
log_evd = P_sqrt @ matrix_log.apply(P_inv_sqrt @ Q @ P_inv_sqrt) @ P_sqrt
geo_evd = P_sqrt @ matrix_power.apply(P_inv_sqrt @ Q @ P_inv_sqrt, 0.5) @ P_sqrt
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
# Geometrically, Proposition 1 turns matrix interpolation into scalar
# exponentiation inside a **fixed congruence frame**. Every point on the
# geodesic :math:`\gamma(t) = A^\top \Lambda^t A` shares the exact same basis
# :math:`A`; only the diagonal weights :math:`\lambda_k^t` slide smoothly from
# :math:`1` to :math:`\lambda_k`.

P2 = torch.tensor([[2.6, 0.8], [0.8, 0.65]], dtype=torch.float64)
Q2 = torch.tensor([[0.7, -0.55], [-0.55, 2.5]], dtype=torch.float64)
lam2, _, _ = _gevd(P2, Q2, compute_B=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.9))

for t_step in np.linspace(0.0, 1.0, 7):
    M_t = airm_geodesic(P2, Q2, float(t_step)).numpy()
    ell = spd_ellipse(M_t)
    if t_step == 0.0:
        col, lw, ls, lbl = MOABB_NAVY, 2.6, "-", r"$P$ ($t=0$)"
    elif t_step == 0.5:
        col, lw, ls, lbl = (
            MOABB_TEAL,
            2.7,
            "--",
            r"$P \# Q = \varphi(\sqrt{\cdot},P,Q)$ ($t=0.5$)",
        )
    elif t_step == 1.0:
        col, lw, ls, lbl = MOABB_CORAL, 2.6, "-.", r"$Q$ ($t=1$)"
    else:
        col, lw, ls, lbl = GRID_COLOR, 1.0, "-", None
    ax1.plot(
        ell[0], ell[1], color=col, lw=lw, ls=ls, alpha=0.95 if lbl else 0.48, label=lbl
    )

ax1.set_aspect("equal")
ax1.set_xlim(-1.85, 1.85)
ax1.set_ylim(-1.75, 2.45)
ax1.set_title(r"(a) AIRM Geodesic Ellipses $\gamma(t) = A^\top \Lambda^t A$", pad=8)
ax1.set_xlabel(r"$x_1$")
ax1.set_ylabel(r"$x_2$")
ax1.legend(loc="upper center", fontsize=8.3)

t_dense = np.linspace(0.0, 1.0, 100)
for idx, (col, ls, mk, lbl) in enumerate(
    [
        (MOABB_NAVY, "-", "o", r"$\lambda_1^t$"),
        (MOABB_TEAL, "--", "s", r"$\lambda_2^t$"),
    ]
):
    vals = lam2[idx].item() ** t_dense
    ax2.plot(
        t_dense,
        vals,
        color=col,
        ls=ls,
        lw=2.3,
        marker=mk,
        markevery=16,
        ms=5,
        label=f"{lbl} (at t=1: {lam2[idx].item():.2f})",
    )
ax2.axvline(0.5, color=GRID_COLOR, ls=":", lw=1.3, label="Geometric mean ($t=0.5$)")
ax2.annotate(
    f"mid-point: {np.sqrt(lam2[1].item()):.2f}",
    xy=(0.5, np.sqrt(lam2[1].item())),
    xytext=(0.56, 1.85),
    fontsize=8.5,
    color=MOABB_TEAL,
    arrowprops={"arrowstyle": "->", "color": MOABB_TEAL, "lw": 1.0},
)
ax2.set_xlabel(r"Geodesic parameter $t$")
ax2.set_ylabel(r"Generalized eigenvalue power $\lambda_k^t$")
ax2.set_title(r"(b) Scalar Spectral Evolution in Fixed Basis $A$", pad=8)
ax2.legend(loc="upper left", fontsize=8.3)

style_moabb_figure(
    fig,
    (ax1, ax2),
    title="Along an AIRM geodesic, the congruence basis A never moves",
    subtitle="Proposition 1 (Eq. 20): 2×2 SPD geodesic γ(t) = AᵀΛᵗA and scalar powers λₖᵗ (float64)",
    grid_axis="both",
    keep_left_spine=True,
)
plt.show()


######################################################################
# 3. The BatchNorm Subtlety & Appendix D: Where Direct Parallel Transport Matters
# -------------------------------------------------------------------------------
#
# Does switching from EVD workarounds to :math:`(\varphi, \psi)` only speed up
# existing layers, or does it expose geometric structure that classical layers
# missed? Section 2.3 of :cite:t:`congedo2026newlook` uncovers a subtle gap in
# standard SPD Batch Normalization (Eq. 10), which normalizes a sample
# :math:`Q_k` from empirical Fréchet mean :math:`G` to learnable bias
# :math:`\Gamma` in two steps:
#
# .. math::
#
#    C_k^{\text{std}} = \Gamma^{1/2}\bigl(G^{-1/2} Q_k G^{-1/2}\bigr)\Gamma^{1/2}.
#
# Because matrix square roots do not commute in general, :math:`C_k^{\text{std}}`
# coincides with **true parallel transport**
# :math:`P_{G \to \Gamma}(Q_k) = (G^{-1}\Gamma)^{\top/2} Q_k (G^{-1}\Gamma)^{1/2}`
# (Eq. 31, ``BNdpt`` in §4.3) **only when :math:`G` and :math:`\Gamma`
# commute**. The geometric gap is governed by **Lemma D.3 (Eq. 43)**:
# :math:`H = G^{1/2}(G^{-1}\Gamma)^{1/2}\Gamma^{-1/2}` is an **orthogonal
# rotation** in whitened coordinates—absent from Eq. (10) whenever
# :math:`G\Gamma \neq \Gamma G$. On hyperspectral SPDNet benchmarks (Table 7:
# ``Rices90`` :math:`256\times 256` and ``HyperLeaf`` :math:`204\times 204`),
# ``GEVD-BN`` matches ``EVD-BN`` F1-scores identically at lower wall-clock
# time, while ``GEVD-BNdpt`` converges in fewer epochs with lower cross-seed
# variance.
#
# Appendix D of :cite:t:`congedo2026newlook` derives four further compact
# identities from the same joint diagonalizer :math:`(B, \Lambda)`:
#
# - **Corollary D.1 (Eq. 37 — Geometric-mean whitening)**:
#   :math:`Z := B \Lambda^{-1/4}` satisfies :math:`Z^\top P Z = \Lambda^{-1/2}`,
#   :math:`Z^\top Q Z = \Lambda^{1/2}`, and :math:`Z^\top (P \# Q) Z = I`
#   without ever computing :math:`(P \# Q)^{-1/2}`.
# - **Corollary D.3 (Eq. 45)**: :math:`(P^{-1}Q)^{1/2} = (P \# Q)^{-1} Q`.
# - **Lemma D.4 (Eq. 46 — primal-dual relation)**: Letting
#   :math:`\tilde{f}(x) := f(1/x)`,
#   :math:`\psi(f, P, Q) = P^{-1}\varphi(f, P, Q) = Q^{-1}\varphi(\tilde{f}, Q, P)`,
#   exposing the exact algebraic origin of the Eq. (9) workaround.
# - **Corollary D.6 (Eq. 49 — Inversion-free dual geodesic)**:
#   :math:`P^{-1} \#_t Q^{-1} = (P \#_t Q)^{-1} = B \Lambda^{-t} B^\top`.
# - **Corollary D.5 (Eq. 47 — Arithmetic–harmonic geodesic)**: Even the
#   geodesic joining the arithmetic mean :math:`P \nabla Q = \tfrac{1}{2}(P+Q)`
#   and harmonic mean :math:`P ! Q = 2(P^{-1}+Q^{-1})^{-1}` (used in
#   learnable-mean batch normalization) is *still* a single :math:`\varphi` map:
#
#   .. math::
#
#      (P \nabla Q) \#_t (P ! Q)
#      = \varphi\!\bigl(2^{2t-1}(1+\lambda)^{1-2t}\lambda^t,\; P, Q\bigr).

# Verify §2.3 non-commutativity gap in 6x6
G_bn = make_spd(6, 6, cond=10.0, seed=40)
Gamma_bn = make_spd(6, 6, cond=10.0, seed=41)
Q_sample = make_spd(6, 6, cond=8.0, seed=42)

_, G_inv_sqrt = matrix_sqrt_inv.apply(G_bn)
Gamma_sqrt, _ = matrix_sqrt_inv.apply(Gamma_bn)
C_std = Gamma_sqrt @ (G_inv_sqrt @ Q_sample @ G_inv_sqrt) @ Gamma_sqrt
C_dpt = parallel_transport_airm(Q_sample, G_bn, Gamma_bn)

evals_G, evecs_G = torch.linalg.eigh(G_bn)
Gamma_comm = (evecs_G * (evals_G * 0.7 + 0.5).unsqueeze(-2)) @ evecs_G.mT
Gamma_comm_sqrt, _ = matrix_sqrt_inv.apply(Gamma_comm)
C_std_comm = Gamma_comm_sqrt @ (G_inv_sqrt @ Q_sample @ G_inv_sqrt) @ Gamma_comm_sqrt
C_dpt_comm = parallel_transport_airm(Q_sample, G_bn, Gamma_comm)

print("§2.3 RieNN BatchNorm Eq. (10) vs Direct Parallel Transport Eq. (31):")
print(
    f"  Non-commuting (G, Gamma): ||C_std - C_dpt||_F = {(C_std - C_dpt).norm().item():.4f}  (distinct maps!)"
)
print(
    f"  Commuting     (G, Gamma): ||C_std - C_dpt||_F = {(C_std_comm - C_dpt_comm).norm().item():.2e}  (identical)"
)

# Verify Appendix D identities (Cor. D.1, Lem. D.3, Cor. D.3, Lem. D.4, Cor. D.6)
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

T_pt = (B * lam.sqrt().unsqueeze(-2)) @ A
H_orth = P_sqrt @ T_pt @ Q_inv_sqrt
err_d3_orth = (
    (H_orth.mT @ H_orth - torch.eye(6, dtype=torch.float64)).abs().max().item()
)
err_d3_cor = (T_pt - torch.linalg.solve(G_mean, Q)).abs().max().item()

phi_inv_sqrt_qp = gevd_phi(
    Q, P, fn=lambda x: x.rsqrt(), deriv=lambda x: -0.5 * x.pow(-1.5)
)
err_d4_a = (T_pt - torch.linalg.solve(P, G_mean)).abs().max().item()
err_d4_b = (T_pt - torch.linalg.solve(Q, phi_inv_sqrt_qp)).abs().max().item()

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
print("\nAppendix D identities verified (max abs diff, fp64):")
print(
    f"  Cor. D.1 whitening (P, Q, P#Q)  = ({err_d1_p:.2e}, {err_d1_q:.2e}, {err_d1_g:.2e})"
)
print(f"  Lem. D.3 H^T H - I              = {err_d3_orth:.2e}")
print(f"  Cor. D.3 (P^-1 Q)^1/2-(P#Q)^-1Q = {err_d3_cor:.2e}")
print(f"  Lem. D.4 phi-psi duality        = ({err_d4_a:.2e}, {err_d4_b:.2e})")
print(f"  Cor. D.6 dual geodesic          = {err_d6:.2e}")

######################################################################
# Because ``spd_learn`` exposes :func:`~spd_learn.functional.gevd_phi` and
# :func:`~spd_learn.functional.gevd_psi` directly, implementing **Corollary
# D.5** as a differentiable PyTorch layer takes five lines—no manual pullback
# derivation required. Let us verify it and visualize both the §2.3 BatchNorm
# rotation discrepancy and the Corollary D.5 geodesic in 2D.


def arith_harm_geodesic(p, q, t=0.35):
    """Differentiable (P nabla Q) #_t (P ! Q) via Corollary D.5 and gevd_phi."""
    c = 2.0 ** (2.0 * t - 1.0)

    def fn(x):
        return c * (1.0 + x).pow(1.0 - 2.0 * t) * x.pow(t)

    def deriv(x):
        return fn(x) * (t / x + (1.0 - 2.0 * t) / (1.0 + x))

    return gevd_phi(p, q, fn=fn, deriv=deriv)


ah_ref = airm_geodesic(0.5 * (P + Q), 2.0 * torch.linalg.inv(P_inv + Q_inv), t_val)
err_d5 = (ah_ref - arith_harm_geodesic(P, Q, t_val)).abs().max().item()
assert err_d5 < 1e-12
print(f"  Cor. D.5 arith-harm geodesic    = {err_d5:.2e}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 5.0))

# Panel (a): 45-deg rotated (G, Gamma) so Lemma D.3 polar rotation H != I
c45 = np.cos(np.pi / 4.0)
R45 = torch.tensor([[c45, -c45], [c45, c45]], dtype=torch.float64)
G2 = torch.diag(torch.tensor([4.5, 0.25], dtype=torch.float64))
Gam2 = R45 @ G2 @ R45.mT
r150 = np.deg2rad(150.0)
R150 = torch.tensor(
    [[np.cos(r150), -np.sin(r150)], [np.sin(r150), np.cos(r150)]], dtype=torch.float64
)
Qk2 = R150 @ torch.diag(torch.tensor([2.5, 0.4], dtype=torch.float64)) @ R150.mT
_, G2_is = matrix_sqrt_inv.apply(G2)
Gam2_s, _ = matrix_sqrt_inv.apply(Gam2)
C2_std = (Gam2_s @ (G2_is @ Qk2 @ G2_is) @ Gam2_s).numpy()
C2_dpt = parallel_transport_airm(Qk2, G2, Gam2).numpy()

ell_in, ell_std, ell_dpt = (
    spd_ellipse(Qk2.numpy()),
    spd_ellipse(C2_std),
    spd_ellipse(C2_dpt),
)
ax1.plot(ell_in[0], ell_in[1], color=GRID_COLOR, ls=":", lw=1.8, label=r"Input $Q_k$")
ax1.plot(
    ell_std[0],
    ell_std[1],
    color=MOABB_CORAL,
    ls="--",
    lw=2.5,
    label=r"Standard BN $\Gamma^{1/2}(G^{-1/2}Q_kG^{-1/2})\Gamma^{1/2}$",
)
ax1.plot(
    ell_dpt[0],
    ell_dpt[1],
    color=MOABB_TEAL,
    ls="-",
    lw=2.5,
    label=r"Direct PT $P_{G\to\Gamma}(Q_k)$ (Eq. 31)",
)
ax1.fill(ell_dpt[0], ell_dpt[1], color=MOABB_TEAL, alpha=0.09)
ax1.fill(ell_std[0], ell_std[1], color=MOABB_CORAL, alpha=0.08)
ax1.set_aspect("equal")
lim_a = max(np.abs(ell_std).max(), np.abs(ell_dpt).max(), np.abs(ell_in).max()) * 1.12
ax1.set_xlim(-lim_a, lim_a)
ax1.set_ylim(-lim_a, lim_a * 1.52)
ax1.set_xlabel(r"$x_1$")
ax1.set_ylabel(r"$x_2$")
ax1.set_title("(a) §2.3: Non-Commuting BN vs Direct Transport", pad=8)
ax1.legend(loc="upper center", fontsize=7.9)

# Panel (b): Corollary D.5 geodesic passing through P # Q at t=0.5
for t_step in np.linspace(0.0, 1.0, 7):
    ell = spd_ellipse(arith_harm_geodesic(P2, Q2, float(t_step)).numpy())
    if t_step == 0.0:
        col, lw, ls, lbl = (
            MOABB_AMBER,
            2.6,
            "-",
            r"Arithmetic mean $P \nabla Q$ ($t=0$)",
        )
    elif t_step == 0.5:
        col, lw, ls, lbl = MOABB_TEAL, 2.6, "--", r"Geometric mean $P \# Q$ ($t=0.5$)"
    elif t_step == 1.0:
        col, lw, ls, lbl = MOABB_NAVY, 2.6, "-.", r"Harmonic mean $P ! Q$ ($t=1$)"
    else:
        col, lw, ls, lbl = GRID_COLOR, 1.0, "-", None
    ax2.plot(
        ell[0], ell[1], color=col, lw=lw, ls=ls, alpha=0.95 if lbl else 0.45, label=lbl
    )

ax2.set_aspect("equal")
ax2.set_xlim(-1.65, 1.65)
ax2.set_ylim(-1.65, 2.38)
ax2.set_xlabel(r"$x_1$")
ax2.set_ylabel(r"$x_2$")
ax2.set_title(r"(b) Cor. D.5: $(P \nabla Q) \#_t (P ! Q)$ via $\varphi$", pad=8)
ax2.legend(loc="upper center", fontsize=8.0)

style_moabb_figure(
    fig,
    (ax1, ax2),
    title="Non-commutativity tilts BatchNorm away from true parallel transport",
    subtitle="(a) 51% Frobenius gap when G and Γ rotate by 45° (Lemma D.3); (b) Cor. D.5 geodesic via gevd_phi",
    grid_axis="both",
    keep_left_spine=True,
)
plt.show()


######################################################################
# 4. Collapsing All Backpropagation Into Two Closed-Form Rules (§3.3)
# -------------------------------------------------------------------
#
# Forward-pass GEVD formulas have been studied before (e.g., Bini et al.,
# 2026), yet RieNN libraries could not adopt them because reverse-mode
# differentiation rules were missing. Section 3.3 of
# :cite:t:`congedo2026newlook` closes that gap by deriving **exact closed-form
# pullbacks** for :math:`\varphi` and :math:`\psi` that reuse the saved
# factors :math:`(\Lambda, A, B, f(\Lambda))`:
#
# - **Proposition 2** (:math:`Y = \varphi(f, P, Q) = A^\top f(\Lambda) A`):
#
#   .. math::
#
#      J = \operatorname{sym}(A \bar{Y} A^\top), \qquad
#      \bar{Q} = B (K \odot J) B^\top, \qquad
#      \bar{P} = B (Z \odot J) B^\top,
#
#   where :math:`K_{ij} = \frac{f(\lambda_i) - f(\lambda_j)}{\lambda_i - \lambda_j}`
#   is the Loewner matrix of :math:`f` at :math:`\Lambda`, and
#   :math:`Z_{ij} = \tfrac{1}{2}\bigl((f(\lambda_i) + f(\lambda_j)) - (\lambda_i + \lambda_j) K_{ij}\bigr)`.
#   For the geometric mean (:math:`f(\lambda) = \sqrt{\lambda}`), :math:`Z`
#   simplifies algebraically to the cancellation-free form
#   :math:`Z_{ij} = \sqrt{\lambda_i \lambda_j}\, K_{ij}`.
#
# - **Proposition 3** (:math:`Y = \psi(f, P, Q) = B f(\Lambda) A`, used by
#   :func:`~spd_learn.functional.parallel_transport_airm`):
#
#   .. math::
#
#      H = B^\top \bar{Y} A^\top, \qquad
#      \bar{Q} = \operatorname{sym}\!\bigl(B (K \odot H) B^\top\bigr), \qquad
#      \bar{P} = \operatorname{sym}\!\bigl(B (W \odot H) B^\top\bigr),
#
#   with :math:`W_{ij} = -\lambda_i K_{ij}` (:math:`i \neq j`) and
#   :math:`W_{ii} = -\lambda_i f'(\lambda_i)`.
#
# - **Remark 1** (:math:`\delta_R^2(P, Q) = \sum_i \log^2 \lambda_i`): depends
#   only on :math:`\Lambda`, so its gradients need **no Loewner matrix at all**:
#   :math:`\bar{Q} = 2 B \operatorname{diag}(\log(\Lambda)/\Lambda) B^\top` and
#   :math:`\bar{P} = -2 B \operatorname{diag}(\log(\Lambda)) B^\top`.
#
# Let us audit every built-in AIRM pullback—plus our custom Corollary D.5
# :func:`~spd_learn.functional.gevd_phi` layer and a cube-root
# :func:`~spd_learn.functional.gevd_psi` layer—against finite differences with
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
    (
        "Cor. D.5 arith-harm geodesic (gevd_phi)",
        lambda p, q: arith_harm_geodesic(p, q, t=0.35),
        (P_g, Q_g),
    ),
    (
        "Custom cube-root map (gevd_psi)",
        lambda p, q: gevd_psi(
            p,
            q,
            fn=lambda x: x.pow(1.0 / 3.0),
            deriv=lambda x: (1.0 / 3.0) * x.pow(-2.0 / 3.0),
        ),
        (P_g, Q_g),
    ),
]

for name, fn, args in gradchecks:
    ok = torch.autograd.gradcheck(fn, args, eps=1e-6, atol=1e-4, rtol=1e-3)
    assert ok, f"gradcheck failed for {name}"
    print(f"  gradcheck {name:42s}: PASS")


######################################################################
# 5. Where Naive Spectral Gradients Break: Cancellation and Overflow Walls
# ------------------------------------------------------------------------
#
# Exact analytical formulas are only half the battle—floating-point arithmetic
# determines whether gradients survive real EEG spectra. Appendices E.1 and A
# of :cite:t:`congedo2026newlook` isolate two distinct failure mechanisms.
#
# **Failure 1 — Catastrophic cancellation in the Loewner matrix (Appendix E.1).**
# Subtracting :math:`f(\lambda_i) - f(\lambda_j)` directly when
# :math:`\lambda_i \approx \lambda_j` destroys up to 15 significant digits;
# patching around it with a hard cutoff :math:`|\lambda_i - \lambda_j| < \tau`
# breaks matrix symmetry and injects an artificial jump at :math:`\tau`.
# Equations (52)–(56) of Appendix E.1 eliminate both flaws via **continuous,
# threshold-free, bitwise-symmetric** identities built from ``expm1``,
# ``log1p``, and rationalized denominators:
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
# :math:`\Delta = |\lambda_i - \lambda_j|`. Auditing against 50-digit
# :mod:`decimal` ground truth across :math:`\delta \in [10^{-1}, 10^{-15}]`
# reveals how dramatically the two paths diverge.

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
base_x, p_exp = 2.5, 0.37
ops_audit = [
    (
        "exp",
        loewner_exp,
        lambda a, b: (torch.exp(a) - torch.exp(b)) / (a - b),
        MOABB_NAVY,
        "o",
    ),
    (
        "log",
        loewner_log,
        lambda a, b: (torch.log(a) - torch.log(b)) / (a - b),
        MOABB_CORAL,
        "s",
    ),
    (
        "sqrt",
        loewner_sqrt,
        lambda a, b: (torch.sqrt(a) - torch.sqrt(b)) / (a - b),
        MOABB_TEAL,
        "^",
    ),
    (
        f"pow (p={p_exp})",
        lambda lam_in: loewner_power(lam_in, p_exp),
        lambda a, b: (a.pow(p_exp) - b.pow(p_exp)) / (a - b),
        MOABB_PURPLE,
        "D",
    ),
]

naive_errs = {name: [] for name, _, _, _, _ in ops_audit}
stable_errs = {name: [] for name, _, _, _, _ in ops_audit}

for d in deltas:
    x_t = torch.tensor(base_x, dtype=torch.float64)
    y_t = torch.tensor(base_x * (1.0 + d), dtype=torch.float64)
    pair = torch.stack([x_t, y_t])
    for name, stable_fn, naive_fn, _, _ in ops_audit:
        key = "pow" if name.startswith("pow") else name
        ref = _decimal_loewner_ref(key, x_t.item(), y_t.item(), p=p_exp)
        stable_errs[name].append(
            max(abs(stable_fn(pair)[0, 1].item() - ref) / abs(ref), 1e-17)
        )
        naive_errs[name].append(
            max(abs(naive_fn(x_t, y_t).item() - ref) / abs(ref), 1e-17)
        )

print("Max relative error at delta = 1e-15 (fp64, vs 50-digit Decimal):")
for name, _, _, _, _ in ops_audit:
    print(
        f"  {name:14s}: naive = {naive_errs[name][-1]:.2e}  |  spd_learn = {stable_errs[name][-1]:.2e}"
    )

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.0))

for name, _, _, col, mk in ops_audit:
    ax1.loglog(
        deltas,
        naive_errs[name],
        ls="--",
        lw=1.5,
        alpha=0.78,
        color=col,
        marker=mk,
        markevery=5,
        ms=4.5,
        fillstyle="none",
        label=f"{name} (naive)",
    )
    ax1.loglog(
        deltas,
        stable_errs[name],
        ls="-",
        lw=2.2,
        color=col,
        marker=mk,
        markevery=5,
        ms=4.5,
        label=f"{name} (Appendix E.1)",
    )

ax1.axhline(np.finfo(np.float64).eps, color=GRID_COLOR, ls=":", lw=1.2)
ax1.text(
    8e-15,
    np.finfo(np.float64).eps * 3.2,
    r"$\varepsilon_{\mathrm{fp64}} \approx 2.2\times 10^{-16}$",
    fontsize=8.3,
    color=GRID_COLOR,
)
ax1.invert_xaxis()
ax1.set_xlabel(
    r"Relative eigenvalue gap $\delta = |\lambda_i - \lambda_j| / \lambda_i$"
)
ax1.set_ylabel("Relative error vs 50-digit reference")
ax1.set_title("(a) Pairwise Cancellation Sweep (float64)", pad=8)
ax1.legend(ncol=2, fontsize=7.4, loc="upper left")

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
cbar = fig.colorbar(im, ax=ax2, shrink=0.86, pad=0.03)
cbar.set_label(r"$\log_{10}$ relative error (naive vs E.1)", fontsize=9)
ax2.set_xlabel("Eigenvalue index $j$")
ax2.set_ylabel("Eigenvalue index $i$")
ax2.set_title("(b) Naive Error on Clustered 22-Ch EEG Spectrum", pad=8)

style_moabb_figure(
    fig,
    (ax1, ax2),
    title="Naive Loewner matrices lose 13+ digits as eigenvalues cluster; Appendix E.1 loses none",
    subtitle="Audited against 50-digit Decimal ground truth (Eqs. 52–56) on scalar pairs and a 22-channel clustered spectrum",
    grid_axis="both",
    wspace=0.26,
)
ax2.grid(False)
plt.show()

######################################################################
# **Failure 2 — The sensitivity hierarchy and the exponential overflow wall
# (Appendix A, Table 8).** Even with exact Loewner formulas, the derivative
# :math:`f'(s)` itself amplifies perturbations depending on the spectral
# bounds :math:`\frac{1}{\sigma} \le |\lambda_i| \le \rho`
# (:math:`\kappa(\Lambda) \le \rho \sigma = \kappa(P)\kappa(Q)`):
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
# Crucially, ``exp_map_airm`` under a quadratic loss overflows in the backward
# pass at *half* the forward threshold (:math:`s_{\max} \gtrsim 354.9` in
# ``float64``) because both the upstream gradient :math:`\bar{Y}` and the
# Loewner diagonal :math:`K^{\exp}_{ii}` scale as :math:`e^{s_{\max}}`.

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.8))

sigma_grid = np.logspace(0, 6, 60)
sens_curves = [
    (r"$\sqrt{s}$ (exp. $1/2$)", 0.5 * sigma_grid**0.5, MOABB_TEAL, "-", "o"),
    (r"$s^{0.35}$ (exp. $0.65$)", 0.35 * sigma_grid**0.65, MOABB_SKY, "-.", "D"),
    (r"$\log(s)$ (exp. $1$)", sigma_grid, MOABB_NAVY, "--", "s"),
    (r"$s^{-1/2}$ (exp. $3/2$)", 0.5 * sigma_grid**1.5, MOABB_CORAL, ":", "^"),
]
for lbl, yv, col, ls, mk in sens_curves:
    ax1.loglog(
        sigma_grid,
        yv,
        color=col,
        ls=ls,
        lw=2.3,
        marker=mk,
        markevery=10,
        ms=5,
        label=lbl,
    )
ax1.set_xlabel(r"Inverse smallest eigenvalue $\sigma = 1 / s_{\min}$")
ax1.set_ylabel(r"Worst-case derivative $|f'(1/\sigma)|$")
ax1.set_title("(a) Polynomial Growth Driven by Small Eigenvalues", pad=8)
ax1.legend(loc="upper left", fontsize=8.3)

rho_grid = np.linspace(1.0, 750.0, 200)
ax2.plot(
    rho_grid,
    rho_grid / np.log(10.0),
    color=MOABB_PURPLE,
    lw=2.5,
    label=r"$\log_{10} f'(\rho) = \rho / \ln 10$",
)
ax2.axvline(
    88.72,
    color=MOABB_CORAL,
    ls="--",
    lw=1.6,
    label=r"fp32 fwd overflow ($s_{\max} \approx 88.7$)",
)
ax2.axvline(
    354.89,
    color=MOABB_NAVY,
    ls="-.",
    lw=1.6,
    label=r"fp64 quad-loss bwd ($s_{\max} \approx 354.9$)",
)
ax2.axvline(
    709.78,
    color=GRID_COLOR,
    ls=":",
    lw=1.6,
    label=r"fp64 fwd overflow ($s_{\max} \approx 709.8$)",
)
ax2.axvspan(709.78, 750.0, color=GRID_COLOR, alpha=0.14)
ax2.set_xlabel(r"Largest generalized singular value $\rho = s_{\max}$")
ax2.set_ylabel(r"$\log_{10}$ derivative magnitude $\log_{10}(e^{\rho})$")
ax2.set_title(r"(b) Exponential Overflow Wall of $\mathrm{Exp}_P(\xi)$", pad=8)
ax2.legend(loc="lower right", fontsize=7.8)

style_moabb_figure(
    fig,
    (ax1, ax2),
    title="Square root and log fail polynomially; Exp hits a hard overflow wall",
    subtitle="Appendix A (Table 8): worst-case spectral derivative growth across float32 and float64",
    grid_axis="both",
    wspace=0.25,
)
plt.show()


######################################################################
# 6. Surviving 16 Orders of Magnitude of Channel Scaling (§4.1 & Appendix E.2)
# ----------------------------------------------------------------------------
#
# Real neuroimaging pipelines routinely mix sensors or frequency bands whose
# variances span many orders of magnitude, and initialization often starts at
# exact repeated spectra (:math:`P = I, Q = 2I`). How do the classical EVD
# path and the unified GEVD path behave under both stress tests?
#
# 1. **Exact degeneracy** (:math:`P = I, Q = 2I`): Because Appendix E.1
#    evaluates the exact limit :math:`K_{ii} = f'(\lambda_i)` without dividing
#    by zero, gradients pass ``gradcheck`` cleanly with zero jitter.
# 2. **Poor channel scaling (Appendix E.2)**: Symmetric EVD mixes all channel
#    scales into one eigensolver before forming :math:`P^{-1/2}`, losing digits
#    linearly with :math:`\kappa(P)`. Cholesky reduction respects diagonal
#    scaling, and **Jacobi diagonal congruence preconditioning**
#    (:math:`D = \operatorname{diag}(P)^{-1/2}`, ``precond=True``) rescales the
#    diagonal of :math:`P` to :math:`1` beforehand without changing
#    :math:`\Lambda` (Table 1 congruence invariance).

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
    assert torch.autograd.gradcheck(fn, args, eps=1e-6, atol=1e-4, rtol=1e-3)
    print(f"  Degenerate gradcheck {label:34s}: PASS")


def _sweep_channel_scaling(conds_arr, dtype, seeds=(70, 72, 74, 76, 78)):
    """Return per-seed relative AIRM distance errors across diagonal channel scaling."""
    floor = 1e-8 if dtype == torch.float32 else 1e-16
    res = {k: np.zeros((len(seeds), len(conds_arr))) for k in ("evd", "raw", "pre")}
    for s_idx, sd in enumerate(seeds):
        bp = make_spd(12, 12, cond=5.0, seed=sd)
        bq = make_spd(12, 12, cond=5.0, seed=sd + 1)
        d_true = airm_distance(bp, bq).item()
        for c_idx, c in enumerate(conds_arr):
            scales = torch.logspace(0.0, np.log10(c) / 2.0, 12, dtype=torch.float64)
            D_s = torch.diag(scales)
            Ps = (D_s @ bp @ D_s).to(dtype=dtype)
            Qs = (D_s @ bq @ D_s).to(dtype=dtype)

            _, pis = matrix_sqrt_inv.apply(Ps)
            d_evd = matrix_log.apply(pis @ Qs @ pis).norm().item()
            d_raw = gevd_airm_distance(Ps, Qs, precond=False).item()
            d_pre = gevd_airm_distance(Ps, Qs, precond=True).item()

            res["evd"][s_idx, c_idx] = max(abs(d_evd - d_true) / d_true, floor)
            res["raw"][s_idx, c_idx] = max(abs(d_raw - d_true) / d_true, floor)
            res["pre"][s_idx, c_idx] = max(abs(d_pre - d_true) / d_true, floor)
    return res


conds_32, conds_64 = np.logspace(1, 7, 7), np.logspace(2, 16, 8)
err_32 = _sweep_channel_scaling(conds_32, torch.float32)
err_64 = _sweep_channel_scaling(conds_64, torch.float64)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.9))

for ax, conds_x, data, eps_val, eps_lbl, title in [
    (
        ax1,
        conds_32,
        err_32,
        np.finfo(np.float32).eps,
        r"$\varepsilon_{\mathrm{fp32}}$",
        "(a) float32 (5-Seed Median & IQR)",
    ),
    (
        ax2,
        conds_64,
        err_64,
        np.finfo(np.float64).eps,
        r"$\varepsilon_{\mathrm{fp64}}$",
        "(b) float64 (5-Seed Median & IQR)",
    ),
]:
    for key, lbl, col, ls, mk in [
        ("evd", "Classical EVD path", MOABB_CORAL, ":", "^"),
        ("raw", "Unified GEVD (precond=False)", MOABB_TEAL, "--", "o"),
        ("pre", "Unified GEVD + Jacobi (precond=True)", MOABB_NAVY, "-", "s"),
    ]:
        med = np.median(data[key], axis=0)
        q25 = np.percentile(data[key], 25, axis=0)
        q75 = np.percentile(data[key], 75, axis=0)
        ax.loglog(conds_x, med, ls=ls, marker=mk, color=col, lw=2.2, ms=5.5, label=lbl)
        ax.fill_between(conds_x, q25, q75, color=col, alpha=0.14)

    ax.axhline(eps_val, color=GRID_COLOR, ls=":", lw=1.1, alpha=0.85)
    ax.text(conds_x[-2], eps_val * 2.8, eps_lbl, fontsize=9, color=GRID_COLOR)
    ax.set_xlabel(r"Channel-scaling condition number $\kappa(P)$")
    ax.set_ylabel("Relative error in AIRM distance")
    ax.set_title(title, pad=8)
    ax.legend(loc="upper left", fontsize=8.0)

style_moabb_figure(
    fig,
    (ax1, ax2),
    title="Classical EVD loses 12 digits under channel scaling; GEVD stays at machine precision",
    subtitle="§4.1 & Appendix E.2: 12×12 SPD pairs with heteroscedastic diagonal scaling D P D (5 random seeds)",
    grid_axis="both",
    wspace=0.26,
)
plt.show()


######################################################################
# 7. From Mathematical Unity to Wall-Clock Speed (§4.2 & Optional ``spd-ops``)
# ----------------------------------------------------------------------------
#
# Does conceptual unity translate into real training speed? Section 4.2
# (Tables 5–6) of :cite:t:`congedo2026newlook` benchmarks forward + backward
# passes across matrix sizes. Even in **100% pure PyTorch**, replacing 2–3
# EVDs with one Cholesky factorization plus one symmetric EVD cuts latency
# substantially across batched SPD tensors.
#
# When even tighter latency is needed—fusing the Appendix E.1 Loewner formulas
# and Proposition 2/3 Hadamard pullbacks into a single pass without
# materializing :math:`K` or :math:`Z`—the optional companion library
# `spd-ops <https://github.com/spdlearn/spd-ops>`_ attaches via a reversible
# runtime hook while keeping ``spd_learn`` itself pure PyTorch:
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
# Below we measure median ± IQR forward + backward latency on (a) all four
# core operations at EEG mini-batch ``(16, 32, 32)`` and (b) ``log_map_airm``
# scaling across :math:`n \in \{8, 16, 22, 32, 48, 64\}` (CPU, ``float32``).


def _bench_fwd_bwd_stats(fn, *tensors, warmup=3, iters=11):
    """Return (median_ms, q25_ms, q75_ms) for forward + backward latency."""
    for _ in range(warmup):
        xs = [t.detach().clone().requires_grad_(True) for t in tensors]
        fn(*xs).sum().backward()
    times_ms = []
    for _ in range(iters):
        xs = [t.detach().clone().requires_grad_(True) for t in tensors]
        t0 = time.perf_counter()
        fn(*xs).sum().backward()
        times_ms.append((time.perf_counter() - t0) * 1e3)
    arr = np.array(times_ms)
    return (
        float(np.median(arr)),
        float(np.percentile(arr, 25)),
        float(np.percentile(arr, 75)),
    )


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
    ("geodesic", _evd_geodesic, lambda p, q: airm_geodesic(p, q, 0.35), (P_b, Q_b)),
    (
        "transport",
        lambda p, q: _evd_transport(p, q, V_b),
        lambda p, q: parallel_transport_airm(V_b, p, q),
        (P_b, Q_b),
    ),
]

op_names, evd_stats, gevd_stats, ops_stats = [], [], [], []
for name, fn_evd, fn_gevd, inputs in bench_ops:
    s_evd = _bench_fwd_bwd_stats(fn_evd, *inputs)
    s_gevd = _bench_fwd_bwd_stats(fn_gevd, *inputs)
    op_names.append(name)
    evd_stats.append(s_evd)
    gevd_stats.append(s_gevd)
    if HAS_SPD_OPS:
        with spd_ops.enabled():
            s_ops = _bench_fwd_bwd_stats(fn_gevd, *inputs)
        ops_stats.append(s_ops)
        print(
            f"  {name:10s}: EVD={s_evd[0]:5.2f} ms | GEVD={s_gevd[0]:5.2f} ms "
            f"({s_evd[0] / s_gevd[0]:.2f}x) | +spd-ops={s_ops[0]:5.2f} ms ({s_evd[0] / s_ops[0]:.2f}x)"
        )
    else:
        print(
            f"  {name:10s}: EVD={s_evd[0]:5.2f} ms | GEVD={s_gevd[0]:5.2f} ms "
            f"({s_evd[0] / s_gevd[0]:.2f}x)"
        )

sizes = [8, 16, 22, 32, 48, 64]
scale_evd, scale_gevd, scale_ops = [], [], []
for n_dim in sizes:
    pn = make_spd(16, n_dim, n_dim, cond=15.0, dtype=torch.float32, seed=90 + n_dim)
    qn = make_spd(16, n_dim, n_dim, cond=15.0, dtype=torch.float32, seed=190 + n_dim)
    scale_evd.append(_bench_fwd_bwd_stats(_evd_log_map, pn, qn, warmup=2, iters=7))
    scale_gevd.append(_bench_fwd_bwd_stats(log_map_airm, pn, qn, warmup=2, iters=7))
    if HAS_SPD_OPS:
        with spd_ops.enabled():
            scale_ops.append(
                _bench_fwd_bwd_stats(log_map_airm, pn, qn, warmup=2, iters=7)
            )

if not HAS_SPD_OPS:
    print(
        "\nTip: install optional fused kernels with "
        "`pip install git+https://github.com/spdlearn/spd-ops.git` "
        "to enable C++/Metal/Triton acceleration."
    )


def _as_yerr(stats_list):
    meds = np.array([s[0] for s in stats_list])
    lows = np.maximum(meds - np.array([s[1] for s in stats_list]), 0.0)
    highs = np.maximum(np.array([s[2] for s in stats_list]) - meds, 0.0)
    return meds, np.vstack([lows, highs])


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.0))

x = np.arange(len(op_names))
m_evd, e_evd = _as_yerr(evd_stats)
m_gevd, e_gevd = _as_yerr(gevd_stats)
err_kw = {"lw": 1.0, "capsize": 2.5, "ecolor": MOABB_DARK_TEXT}

if HAS_SPD_OPS:
    m_ops, e_ops = _as_yerr(ops_stats)
    w = 0.26
    ax1.bar(
        x - w,
        m_evd,
        w,
        yerr=e_evd,
        error_kw=err_kw,
        label="Classical EVD path",
        color=MOABB_CORAL,
        alpha=0.82,
        edgecolor="white",
    )
    ax1.bar(
        x,
        m_gevd,
        w,
        yerr=e_gevd,
        error_kw=err_kw,
        label="Unified GEVD (PyTorch)",
        color=MOABB_TEAL,
        hatch="//",
        edgecolor="white",
    )
    ax1.bar(
        x + w,
        m_ops,
        w,
        yerr=e_ops,
        error_kw=err_kw,
        label="Unified GEVD + spd-ops",
        color=MOABB_AMBER,
        hatch="..",
        edgecolor="white",
    )
    for i in range(len(op_names)):
        top_y = m_ops[i] + e_ops[1, i] + 0.05 * m_evd.max()
        ax1.text(
            x[i] + w + 0.03,
            top_y,
            f"{m_evd[i] / m_ops[i]:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=MOABB_NAVY,
        )
else:
    w = 0.34
    ax1.bar(
        x - w / 2,
        m_evd,
        w,
        yerr=e_evd,
        error_kw=err_kw,
        label="Classical EVD path",
        color=MOABB_CORAL,
        alpha=0.82,
        edgecolor="white",
    )
    ax1.bar(
        x + w / 2,
        m_gevd,
        w,
        yerr=e_gevd,
        error_kw=err_kw,
        label="Unified GEVD (PyTorch)",
        color=MOABB_TEAL,
        hatch="//",
        edgecolor="white",
    )
    for i in range(len(op_names)):
        top_y = m_gevd[i] + e_gevd[1, i] + 0.04 * m_evd.max()
        ax1.text(
            x[i] + w / 2,
            top_y,
            f"{m_evd[i] / m_gevd[i]:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=MOABB_NAVY,
        )

ax1.set_xticks(x)
ax1.set_xticklabels(op_names)
ax1.set_ylabel("Forward + Backward latency (ms)")
ax1.set_title("(a) Batch (16, 32, 32) Median ± IQR", pad=8)
ax1.set_ylim(0, (m_evd + e_evd[1]).max() * 1.38)
ax1.legend(loc="upper right", fontsize=8.2)

se_med = np.array([s[0] for s in scale_evd])
sg_med = np.array([s[0] for s in scale_gevd])
ax2.plot(
    sizes, se_med, "^:", color=MOABB_CORAL, lw=2.1, ms=6, label="Classical EVD path"
)
ax2.fill_between(
    sizes,
    [s[1] for s in scale_evd],
    [s[2] for s in scale_evd],
    color=MOABB_CORAL,
    alpha=0.14,
)
ax2.plot(
    sizes,
    sg_med,
    "s--",
    color=MOABB_TEAL,
    lw=2.3,
    ms=5.5,
    label="Unified GEVD (PyTorch)",
)
ax2.fill_between(
    sizes,
    [s[1] for s in scale_gevd],
    [s[2] for s in scale_gevd],
    color=MOABB_TEAL,
    alpha=0.15,
)
if HAS_SPD_OPS:
    so_med = np.array([s[0] for s in scale_ops])
    ax2.plot(
        sizes,
        so_med,
        "o-",
        color=MOABB_AMBER,
        lw=2.3,
        ms=5.5,
        label="Unified GEVD + spd-ops",
    )
    ax2.fill_between(
        sizes,
        [s[1] for s in scale_ops],
        [s[2] for s in scale_ops],
        color=MOABB_AMBER,
        alpha=0.16,
    )

ax2.set_xticks(sizes)
ax2.set_xlabel(r"Matrix size $n$ (batch = 16, float32)")
ax2.set_ylabel("Forward + Backward latency (ms)")
ax2.set_title(r"(b) $\mathrm{Log}_P(Q)$ Scaling With Matrix Size", pad=8)
ax2.legend(loc="upper left", fontsize=8.2)

style_moabb_figure(
    fig,
    (ax1, ax2),
    title="One Cholesky + EVD cuts forward-backward time nearly in half",
    subtitle="§4.2 CPU wall-clock benchmarks (float32, median ± IQR) — pure PyTorch GEVD and optional spd-ops",
    grid_axis="y",
    wspace=0.25,
)
plt.show()


######################################################################
# 8. What This Changes in Practice — and Where the Boundaries Remain
# ------------------------------------------------------------------
#
# **What is established:**
#
# - Every built-in AIRM primitive in ``spd_learn`` (:func:`~spd_learn.functional.airm_distance`,
#   :func:`~spd_learn.functional.airm_geodesic`, :func:`~spd_learn.functional.airm_geometric_mean`,
#   :func:`~spd_learn.functional.log_map_airm`, :func:`~spd_learn.functional.exp_map_airm`,
#   and :func:`~spd_learn.functional.parallel_transport_airm`) now runs through
#   a single Cholesky-reduced GEVD, Propositions 2 & 3 pullbacks, and Appendix
#   E.1 cancellation-free Loewner matrices—cutting multi-EVD latency while
#   preserving Table 1 invariances and surviving 16 orders of magnitude of
#   channel scaling.
# - Custom Riemannian layers (such as the Corollary D.5 arithmetic–harmonic
#   geodesic) take only a few lines via :func:`~spd_learn.functional.gevd_phi`
#   and :func:`~spd_learn.functional.gevd_psi`.
#
# **Where the boundaries remain:**
#
# - **Exponential overflow is intrinsic**: ``exp_map_airm`` overflows once the
#   largest generalized singular value exceeds :math:`88.7` (``float32``) or
#   :math:`709.8` (``float64``) regardless of EVD vs. GEVD (Appendix A, Table 8).
# - **Tiny unbatched matrices on CPU**: For single matrices with :math:`n \le 16`,
#   PyTorch's ``solve_triangular`` dispatch overhead can offset the saved EVD;
#   batched training or optional fused kernels from
#   `spd-ops <https://github.com/spdlearn/spd-ops>`_ eliminate that overhead.
# - **Direct parallel-transport BatchNorm** (``BNdpt``): Table 7 of
#   :cite:t:`congedo2026newlook` shows faster, lower-variance convergence on
#   hyperspectral SPDNet benchmarks, but tuning learning rates specifically for
#   ``BNdpt`` on EEG BCI benchmarks remains an open empirical question.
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
