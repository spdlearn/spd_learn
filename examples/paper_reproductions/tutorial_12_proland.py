# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-proland:

ProLand: Retraction-Free Stiefel Landing and Muon Adapter Updates
=================================================================

When you adapt a spatial-filter matrix or linear layer through a low-rank
increment :math:`\Delta\mathbf{W} = \mathbf{B}\mathbf{A}`
(:math:`\mathbf{B} \in \mathbb{R}^{m \times r}`,
:math:`\mathbf{A} \in \mathbb{R}^{r \times n}`), unconstrained training can
leave the columns of :math:`\mathbf{B}` highly correlated, wasting part of
the available rank budget. Constraining :math:`\mathbf{B}` to the **Stiefel
manifold** :math:`\operatorname{St}(m, r) = \{\mathbf{B} : \mathbf{B}^\top\mathbf{B} = \mathbf{I}_r\}`
eliminates basis redundancy without shrinking the expressible rank-:math:`r`
class :math:`\{\mathbf{B}\mathbf{A} : \mathbf{B} \in \operatorname{St}(m, r)\} = \{\Delta\mathbf{W} : \operatorname{rank}(\Delta\mathbf{W}) \le r\}`.

How should we maintain :math:`\mathbf{B}^\top\mathbf{B} = \mathbf{I}_r` during
training? Per-step polar or QR retractions pay an :math:`\mathcal{O}(mr^2)`
orthogonalization at every step *and* glue iterates strictly onto a curved
nonconvex surface. **Landing** methods :cite:p:`ablin2022landing` instead let
iterates explore an ambient tube around :math:`\operatorname{St}(m, r)` while
pulling :math:`\mathbf{B}^\top\mathbf{B} \to \mathbf{I}_r` smoothly.

Zhou, Zeng, Deng, Ge, and Ye introduce **ProLand** (*Product-space Landing*)
:cite:p:`zhou2027proland`, combining two geometric ideas that cleanly separate
objective progress from feasibility restoration:

1. **Muon-style spectral directions in the product differential space**
   :math:`\mathcal{S}_{\mathbf{B},\mathbf{A}} = \{\Delta\mathbf{B}\,\mathbf{A} + \mathbf{B}\,\Delta\mathbf{A}\}`,
   computed via the canonical polar factor :math:`\mathbf{U}\mathbf{V}^\top`
   on a core of at most :math:`2r \times 2r`—never forming dense
   :math:`m \times n` optimizer states.
2. **Stiefel-orthogonal factor realization** :math:`\mathbf{B}_t^\top\mathbf{D}_{B,t} = \mathbf{0}`
   *even at infeasible iterates*, which makes the optimization step
   Frobenius-orthogonal to the Landing gradient
   :math:`\mathbf{B}_t(\mathbf{B}_t^\top\mathbf{B}_t - \mathbf{I}_r)` and
   cancels every :math:`\mathcal{O}(\gamma_t)` linear disturbance from the
   Gram-error recurrence.

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **Fifteenth International Conference on Learning Representations** (ICLR 2027)

   **Chenyu Zhou** :sup:`1,†`, **Yuxuan Zeng** :sup:`1,†`, **Qi Deng** :sup:`1`,
   **Dongdong Ge** :sup:`1`, **Yinyu Ye** :sup:`1,2,3`

   | :sup:`1` Shanghai Jiao Tong University · :sup:`2` SIMIS · :sup:`3` Stanford University (:sup:`†` equal contribution)

   `OpenReview (0CDQfZWRNF) <https://openreview.net/forum?id=0CDQfZWRNF>`__ ·
   `Preprint (arXiv 2611.00236) <https://arxiv.org/abs/2611.00236>`__ ·
   :func:`~spd_learn.functional.stiefel_landing` ·
   :func:`~spd_learn.functional.bimap_transform` ·
   :class:`~spd_learn.modules.BiMap`

   Equation, table and appendix numbers below follow arXiv version 1
   (30 October 2026).

.. meta::
   :description: Work through Zhou et al. (ICLR 2027) ProLand in PyTorch with SPD Learn: infeasible Stiefel escape from retraction traps, B^T D_B = 0 Gram decoupling, thin polar core, and a synthetic BiMap adapter comparison.

.. dropdown:: Run the walkthrough on your computer

   In a fresh Jupyter kernel, run the downloaded notebook from its first cell.
   It installs the matching SPD Learn source and loads the plotting helpers.
   All computations run on CPU in a few seconds.

   To run the Python script from a checkout, install the dependencies with
   ``python -m pip install -e . matplotlib``. For a separate script download,
   place
   :download:`proland_tutorial_utils.py <../../../../../examples/paper_reproductions/proland_tutorial_utils.py>`
   and :download:`gevd_tutorial_utils.py <../../../../../examples/paper_reproductions/gevd_tutorial_utils.py>`
   alongside the script.

1. Why per-step Stiefel retractions can trap an adapter—and how Landing can escape
----------------------------------------------------------------------------------

Zhou et al. (Figure 1 and Appendix H) ask a question that convergence rates
do not answer: *does allowing temporary infeasibility change which stationary
point an optimizer reaches?* Consider fitting :math:`\operatorname{diag}(1.5, 1)`
with a rank-1 product :math:`\mathbf{W} = \mathbf{B}\mathbf{A}`
(:math:`\mathbf{B} \in \operatorname{St}(2, 1)`,
:math:`\mathbf{A} \in \mathbb{R}^{1 \times 2}`):

.. math::

   f(\mathbf{B}\mathbf{A}) = \frac{1}{2}\Bigl[
     (w_{11} - 1.5)^2 + (w_{22} - 1)^2 + 4w_{12}^2 + 4w_{21}^2
   \Bigr], \qquad \mathbf{W} = \mathbf{B}\mathbf{A} .

Because :math:`\operatorname{rank}(\mathbf{W}) \le 1` forces
:math:`w_{12}w_{21} = w_{11}w_{22}`, the off-diagonal penalty costs at least
:math:`4|w_{11}w_{22}|` and separates **two axis minima** (up to sign symmetry
:math:`(\mathbf{B}, \mathbf{A}) \leftrightarrow (-\mathbf{B}, -\mathbf{A})`):

- the **global minimum** :math:`\mathbf{W}_{\mathrm{good}} = \operatorname{diag}(1.5, 0)`
  at :math:`\mathbf{B} = (\pm 1, 0)^\top` with objective :math:`f = 0.500`, and
- a **strict local minimum** :math:`\mathbf{W}_{\mathrm{bad}} = \operatorname{diag}(0, 1)`
  at :math:`\mathbf{B} = (0, \pm 1)^\top` with objective :math:`f = 1.125`.

Starting from the *same* feasible point
:math:`\mathbf{B}_0 = (\tfrac{1}{2}, \tfrac{\sqrt{3}}{2})^\top`,
:math:`\mathbf{A}_0 = 1.5\,\mathbf{B}_0^\top` under the exact same
product-space Muon direction rule (Appendix L.5: :math:`\beta = 0.9`,
:math:`\gamma_t = 0.2 \cdot 0.97^{\max(0, t - 100)}`), let us compare
**ProLand** (:math:`\rho = 0.30`) against **per-step polar retraction** and
**scale-compensated retraction**. The value :math:`\rho = 0.30` is specific to
this two-factor example; the language benchmarks use :math:`\rho = 0.05`.
"""

# sphinx_gallery_thumbnail_number = 1

import matplotlib.pyplot as plt
import numpy as np
import proland_tutorial_utils as figures
import torch

from gevd_tutorial_utils import enable_style

import spd_learn.functional as spd

from spd_learn.init import stiefel_


enable_style()
torch.set_default_dtype(torch.float64)


def gram_error(mat):
    """Gram error C = B^T B - I, zero on the Stiefel manifold."""
    return mat.mT @ mat - torch.eye(mat.shape[-1])


def compact_polar(mat, tol=1e-12):
    """Canonical polar factor UV^T over the numerically nonzero spectrum."""
    u_m, sv, vh = torch.linalg.svd(mat, full_matrices=False)
    keep = sv > tol * sv.max()
    return u_m[:, keep] @ vh[keep, :]


def project_product(mat, b_fac, a_fac):
    """Orthogonal projector Pi_{B,A}(Z) = P_B Z + (I - P_B) Z P_A."""
    pb = b_fac @ torch.linalg.pinv(b_fac)
    pa = torch.linalg.pinv(a_fac) @ a_fac
    return pb @ mat + (mat - pb @ mat) @ pa


def dense_directions(b_t, a_t, gradient, momentum):
    """Muon directions D_B, D_A and next momentum of the dense Algorithm 1."""
    projected = project_product(gradient, b_t, a_t)
    momentum = 0.9 * project_product(momentum, b_t, a_t) + 0.1 * projected
    y_t = compact_polar(0.9 * momentum + 0.1 * projected)
    d_a = torch.linalg.pinv(b_t) @ y_t
    d_b = (y_t - b_t @ d_a) @ torch.linalg.pinv(a_t)
    return d_b, d_a, momentum


def run_rank1_benchmark(mode="proland", rho=0.30, steps=800):
    """Run Appendix H & L.5 rank-1 two-minimum benchmark."""
    curvature = torch.tensor([[1.0, 4.0], [4.0, 1.0]])
    target = torch.diag(torch.tensor([1.5, 1.0]))
    b_t = torch.tensor([[0.5], [np.sqrt(3.0) / 2.0]])
    a_t = 1.5 * b_t.mT
    momentum = torch.zeros(2, 2)
    b_path = [b_t]
    for t in range(steps):
        step_size = 0.2 * (0.97 ** max(0, t - 100))
        gradient = curvature * (b_t @ a_t - target)
        d_b, d_a, momentum = dense_directions(b_t, a_t, gradient, momentum)
        b_moved, a_t = b_t - step_size * d_b, a_t - step_size * d_a
        if mode == "proland":
            b_t = spd.stiefel_landing(b_t, rho) - step_size * d_b
        else:
            b_t = spd.orthogonal_polar_factor(b_moved)
        if mode == "scaled":  # keep the product BA
            a_t = b_t.mT @ b_moved @ a_t
        b_path.append(b_t)
    loss = 0.5 * (curvature * (b_t @ a_t - target) ** 2).sum().item()
    b_path = torch.stack(b_path)
    violation = gram_error(b_path).abs().flatten().tolist()
    return b_path.squeeze(2).numpy(), loss, max(violation), violation[-1]


b_pro, f_pro, peak_violation, final_violation = run_rank1_benchmark("proland")
b_ret, f_ret, _, _ = run_rank1_benchmark("retract")
_, f_scl, _, _ = run_rank1_benchmark("scaled")
assert abs(f_pro - 0.500) < 1e-6 and final_violation < 1e-12
assert abs(f_ret - 1.125) < 1e-6 and abs(f_scl - 1.125) < 1e-6
print(
    f"ProLand (ρ=0.30): f = {f_pro:.3f} (global min)\n"
    f"  peak |BᵀB-1| = {peak_violation:.3f}, final = {final_violation:.1e}"
)
print(
    f"Polar retraction: f = {f_ret:.3f} (local min)\n"
    f"Scale-compensated retraction: f = {f_scl:.3f} (local min)"
)
figures.plot_infeasible_escape(b_pro, b_ret)
plt.show()

######################################################################
# **Figure 1.** Grey contours show the loss of the balanced slice
# :math:`\mathbf{A} = c\,\mathbf{B}^\top`, minimized over the scale :math:`c`;
# the actual iterates also move :math:`\mathbf{A}` freely. Starting from
# :math:`\mathbf{B}_0 = (0.5, \sqrt{3}/2)^\top`, per-step polar retraction (dashed orange) stays glued to the Stiefel circle
# :math:`\mathbf{B}^\top\mathbf{B} = 1` and stalls at the local minimum
# :math:`\operatorname{diag}(0, 1)` (:math:`f = 1.125`). **ProLand** (blue,
# :math:`\rho = 0.30`) temporarily leaves the circle
# (:math:`\max |\mathbf{B}^\top\mathbf{B} - 1| = 0.494`) and lands on the
# global optimum :math:`\operatorname{diag}(1.5, 0)` at :math:`(-1, 0)^\top`
# (:math:`f = 0.500`) with machine-zero final feasibility error.
#
# This is one starting point and one schedule. The explorer below repeats the
# run for other values of :math:`\rho`: both outcomes occur, and they are not
# split by a single threshold (:math:`\rho = 0.23` ends in the local minimum
# between two values that escape).
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for running the sampled values of ρ shown in the explorer</summary>

explorer_frames = []
rho_specs = [
    ("proland", 0.08, "Landing, ρ = 0.08"),
    ("proland", 0.14, "Landing, ρ = 0.14"),
    ("proland", 0.20, "Landing, ρ = 0.20"),
    ("proland", 0.23, "Landing, ρ = 0.23"),
    ("proland", 0.30, "Landing, ρ = 0.30 (Appendix L.5)"),
    ("proland", 0.34, "Landing, ρ = 0.34"),
    ("proland", 0.48, "Landing, ρ = 0.48"),
    ("proland", 0.70, "Landing, ρ = 0.70"),
    ("retract", 0.00, "Per-step polar retraction"),
]
for mode, rho, label in rho_specs:
    b_path, loss, viol_max, viol_end = run_rank1_benchmark(mode, rho)
    points = np.vstack([b_path[:180:3], b_path[180::20], b_path[-1:]])
    is_global = loss < 0.7
    basin = "Global min diag(1.5, 0)" if is_global else "Local min diag(0, 1)"
    explorer_frames.append(
        dict(
            pts=np.round(points, 4).tolist(),
            end_xy=np.round(b_path[-1], 4).tolist(),
            label=label,
            loss=loss,
            viol_max=viol_max,
            viol_end=viol_end,
            basin=basin,
        )
    )

######################################################################
# .. raw:: html
#
#    </details>

figures.proland_landing_explorer(explorer_frames)

######################################################################
# 2. Orthogonal decoupling (:math:`\mathbf{B}^\top\mathbf{D}_B = \mathbf{0}`) and the thin polar core
# ------------------------------------------------------------------------------------------------------
#
# How does ProLand recover feasibility while moving along a Muon-style
# spectral direction? At iteration :math:`t`, let
# :math:`\mathbf{G}_t = \nabla f(\mathbf{B}_t\mathbf{A}_t)` and let
# :math:`\Pi_t(\mathbf{Z}) = \mathbf{P}_{B_t}\mathbf{Z} + (\mathbf{I} - \mathbf{P}_{B_t})\mathbf{Z}\mathbf{P}_{A_t}`
# be the orthogonal projector onto the first-order product space
# :math:`\mathcal{S}_t = \operatorname{range}\mathrm{D}\Phi(\mathbf{B}_t, \mathbf{A}_t)`.
# Algorithm 1 of :cite:t:`zhou2027proland` forms a reprojected Nesterov
# lookahead :math:`\mathbf{J}_t \in \mathcal{S}_t`, computes its polar factor
# :math:`\mathbf{Y}_t = \operatorname{polar}(\mathbf{J}_t)`, and realizes
# :math:`\boldsymbol{\xi}_t = \Pi_t\mathbf{Y}_t = \mathbf{B}_t\mathbf{D}_{A,t} + \mathbf{D}_{B,t}\mathbf{A}_t`
# through:
#
# .. math::
#
#    \mathbf{D}_{A,t} = \mathbf{B}_t^\dagger\mathbf{Y}_t, \qquad
#    \mathbf{D}_{B,t} = (\mathbf{I}_m - \mathbf{P}_{B_t})\mathbf{Y}_t\mathbf{A}_t^\dagger, \qquad
#    \mathbf{B}_{t+1} = \mathbf{B}_t - \gamma_t\mathbf{D}_{B,t}
#                       - \rho\,\mathbf{B}_t(\mathbf{B}_t^\top\mathbf{B}_t - \mathbf{I}_r) .
#
# The first and last terms of :math:`\mathbf{B}_{t+1}` are one call of
# :func:`~spd_learn.functional.stiefel_landing`.
#
# Because :math:`\mathbf{B}_t^\top(\mathbf{I}_m - \mathbf{P}_{B_t}) = \mathbf{0}`
# holds **at arbitrary rank and even when** :math:`\mathbf{B}_t \notin \operatorname{St}(m, r)`,
# we always have :math:`\mathbf{B}_t^\top\mathbf{D}_{B,t} = \mathbf{0}` and
# therefore :math:`\langle \mathbf{D}_{B,t}, \mathbf{B}_t\mathbf{C}_t \rangle_F = 0`
# where :math:`\mathbf{C}_t = \mathbf{B}_t^\top\mathbf{B}_t - \mathbf{I}_r`.
# Expanding :math:`\mathbf{C}_{t+1}` yields the **exact Gram recursion**
# (Appendix C.1):
#
# .. math::
#
#    \mathbf{C}_{t+1}
#    = (1 - 2\rho)\mathbf{C}_t + (\rho^2 - 2\rho)\mathbf{C}_t^2
#      + \rho^2\mathbf{C}_t^3
#      + \gamma_t^2\,\mathbf{D}_{B,t}^\top\mathbf{D}_{B,t} .
#
# Every :math:`\mathcal{O}(\gamma_t)` linear term vanishes. Proposition 4.1
# turns this into a feasibility bound under conditions: the singular values of
# :math:`\mathbf{A}_t` stay in :math:`[a_-, A_{\max}]` with :math:`a_- > 0`
# (Assumption 4.2), :math:`\|\mathbf{C}_0\|_{\mathrm{op}} \le \epsilon < 1`,
# :math:`0 < \rho \le 1/2`, and
# :math:`\gamma_t \le a_-\sqrt{\epsilon(1 - q_C)}` with
# :math:`q_C = 1 - (1 - \epsilon)(2\rho + \rho^2\epsilon)`. A constant step
# :math:`\gamma` then satisfies
#
# .. math::
#
#    \|\mathbf{C}_t\|_{\mathrm{op}}
#    \le q_C^t\,\|\mathbf{C}_0\|_{\mathrm{op}}
#      + \frac{\gamma^2 (1 - q_C^t)}{a_-^2 (1 - q_C)} ,
#
# so the initial violation decays geometrically down to an
# :math:`\mathcal{O}(\gamma^2)` floor (from :math:`\mathbf{C}_0 = \mathbf{0}`, the
# whole run stays below it). The condition on :math:`\mathbf{A}_t` matters:
# Proposition C.4 builds a counterexample in which full row rank alone is not
# enough.
#
# Since every matrix in :math:`\mathcal{S}_t` has rank at most :math:`2r`,
# Algorithm 2 of :cite:t:`zhou2027proland` tracks momentum solely through factor
# gradients :math:`\mathbf{g}_{A,t} = \mathbf{B}_t^\top\mathbf{G}_t` and
# :math:`\mathbf{g}_{B,t} = \mathbf{G}_t\mathbf{A}_t^\top` and evaluates
# :math:`\operatorname{polar}(\mathbf{J}_t)` via thin QR plus a core of at most
# :math:`2r \times 2r`, in :math:`\mathcal{O}((m + n)r^2 + r^3)` operations. In
# exact arithmetic, and from the same initial state and gradients, it produces
# the iterates of the dense Algorithm 1 (Proposition B.1).
#
# .. dropdown:: Derivation — Thin-core polar factor (Proposition B.1)
#
#    Writing :math:`\mathbf{J}_t = \mathbf{L}_{J,t}\mathbf{R}_{J,t}^\top` with
#    :math:`2r`-column reconstructions
#    :math:`\mathbf{L}_{J,t} = [(\mathbf{B}_t^\dagger)^\top,\; (\mathbf{I} - \mathbf{P}_{B_t})\widehat{\mathbf{M}}_{B,t}]`
#    and :math:`\mathbf{R}_{J,t} = [\widehat{\mathbf{M}}_{A,t}^\top,\; \mathbf{A}_t^\dagger]`,
#    take reduced QR factorizations :math:`\mathbf{L}_{J,t} = \mathbf{Q}_L\mathbf{L}_c`
#    and :math:`\mathbf{R}_{J,t} = \mathbf{Q}_R\mathbf{R}_c`. Because
#    :math:`\mathbf{Q}_L` and :math:`\mathbf{Q}_R` have orthonormal columns,
#    the nonzero singular values of :math:`\mathbf{J}_t` coincide with those of
#    the core :math:`\mathbf{K}_c = \mathbf{L}_c\mathbf{R}_c^\top`,
#    which is at most :math:`2r \times 2r` (rectangular when :math:`m` or
#    :math:`n` is below :math:`2r`), so
#    :math:`\operatorname{polar}(\mathbf{J}_t) = (\mathbf{Q}_L\operatorname{polar}(\mathbf{K}_c))\mathbf{Q}_R^\top`.


def proland_thin_step(b_t, a_t, g_a, g_b, momentum, step_size, rho, beta=0.9):
    """One Algorithm 2 ProLand update using a thin polar core."""
    left, right = momentum  # M = L R^T
    m_a = beta * (b_t.mT @ left @ right.mT) + (1.0 - beta) * g_a
    m_b = beta * (left @ (right.mT @ a_t.mT)) + (1.0 - beta) * g_b
    lookahead_a = beta * m_a + (1.0 - beta) * g_a
    lookahead_b = beta * m_b + (1.0 - beta) * g_b
    b_pinv, a_pinv = torch.linalg.pinv(b_t), torch.linalg.pinv(a_t)
    momentum_left = torch.cat([b_pinv.mT, m_b - b_t @ (b_pinv @ m_b)], dim=1)
    momentum_right = torch.cat([m_a.mT, a_pinv], dim=1)
    lookahead_left = torch.cat(
        [b_pinv.mT, lookahead_b - b_t @ (b_pinv @ lookahead_b)], dim=1
    )
    lookahead_right = torch.cat([lookahead_a.mT, a_pinv], dim=1)
    q_l, l_c = torch.linalg.qr(lookahead_left)
    q_r, r_c = torch.linalg.qr(lookahead_right)
    polar_left = q_l @ compact_polar(l_c @ r_c.mT)
    d_a = b_pinv @ polar_left @ q_r.mT
    d_b = (polar_left - b_t @ (b_pinv @ polar_left)) @ (q_r.mT @ a_pinv)
    b_next = spd.stiefel_landing(b_t, rho) - step_size * d_b
    return b_next, a_t - step_size * d_a, (momentum_left, momentum_right)


######################################################################
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for checking the Gram recursion, thin-core equivalence, and O(γ²) scaling</summary>

torch.manual_seed(7)
M_D, N_D, R_D = 24, 16, 3
RHO, STEP_SIZE = 0.15, 0.04
B_dense = stiefel_(torch.empty(M_D, R_D)) + 0.10 * torch.randn(M_D, R_D)
A_dense = 0.5 * torch.randn(R_D, N_D)
B_thin, A_thin = B_dense, A_dense
momentum = torch.zeros(M_D, N_D)
thin_momentum = (torch.zeros(M_D, 1), torch.zeros(N_D, 1))
err_ortho, err_gram, err_core = 0.0, 0.0, 0.0

for _ in range(25):
    G_step = torch.randn(M_D, N_D)
    D_B, D_A, momentum = dense_directions(B_dense, A_dense, G_step, momentum)
    err_ortho = max(err_ortho, torch.linalg.norm(B_dense.mT @ D_B))
    C_t = gram_error(B_dense)
    C_next = (
        (1.0 - 2.0 * RHO) * C_t
        + (RHO**2 - 2.0 * RHO) * (C_t @ C_t)
        + RHO**2 * (C_t @ C_t @ C_t)
        + STEP_SIZE**2 * (D_B.mT @ D_B)
    )
    B_dense = spd.stiefel_landing(B_dense, RHO) - STEP_SIZE * D_B
    A_dense = A_dense - STEP_SIZE * D_A
    err_gram = max(err_gram, torch.dist(gram_error(B_dense), C_next))

    g_a, g_b = B_thin.mT @ G_step, G_step @ A_thin.mT
    B_thin, A_thin, thin_momentum = proland_thin_step(
        B_thin, A_thin, g_a, g_b, thin_momentum, STEP_SIZE, RHO
    )
    gap = torch.dist(B_dense, B_thin) + torch.dist(A_dense, A_thin)
    err_core = max(err_core, gap)

assert err_ortho < 1e-14 and err_gram < 1e-14 and err_core < 1e-13

U_fix = stiefel_(torch.empty(M_D, M_D))


def violation_floor(step_size, along_b):
    """Violation after 100 updates along prescribed orthonormal directions.

    There is no objective and no A. With along_b = 0 the directions obey
    B^T D = 0; otherwise they also have a component along B.
    """
    b_t = U_fix[:, :R_D]
    for k in range(100):
        ref_col = torch.roll(U_fix, shifts=k, dims=1)[:, R_D : 2 * R_D]
        p_b = b_t @ torch.linalg.pinv(b_t)
        d_orth = torch.linalg.qr(ref_col - p_b @ ref_col).Q
        d_b = along_b * b_t + (1.0 - along_b**2) ** 0.5 * d_orth
        b_t = spd.stiefel_landing(b_t, RHO) - step_size * d_b
    return torch.linalg.matrix_norm(gram_error(b_t), ord=2).item()


gammas = [0.004, 0.008, 0.016, 0.032, 0.064]
viol_orth = [violation_floor(gamma, along_b=0.0) for gamma in gammas]
viol_unproj = [violation_floor(gamma, along_b=0.6) for gamma in gammas]

log_v = np.log(viol_orth[-1] / viol_orth[0])
slope_orth = log_v / np.log(gammas[-1] / gammas[0])
assert 1.97 < slope_orth < 2.03

######################################################################
# .. raw:: html
#
#    </details>

print(
    f"Max ‖BᵀD_B‖_F = {err_ortho:.2e} | Gram err = {err_gram:.2e}\n"
    f"Thin core vs dense err = {err_core:.2e} | "
    f"log-log slope = {slope_orth:.3f} (C.1: 2)"
)
figures.plot_gram_floor(gammas, viol_orth, viol_unproj)
plt.show()

######################################################################
# **Figure 2.** Constraint violation after 100 updates with *prescribed*
# orthonormal directions and :math:`\rho = 0.15`. This controlled illustration
# isolates the Gram recursion; it runs neither an objective nor
# ``proland_thin_step``. Directions with
# :math:`\mathbf{B}^\top\mathbf{D}_B = \mathbf{0}` (blue) leave a violation that
# grows as :math:`\gamma^2` (fitted slope ``2.00``); adding a component along
# :math:`\mathbf{B}` (orange) brings back the :math:`\mathcal{O}(\gamma)` term.
# On the :math:`24 \times 16`, :math:`r = 3` problem above, the thin core and
# the dense update agree to rounding error over 25 steps.
#
# 3. Adapting a frozen ``BiMap`` filter: a synthetic comparison
# -------------------------------------------------------------
#
# This section is **our adaptation, not an experiment from the paper**.
# :class:`~spd_learn.modules.BiMap` projects a sensor covariance
# :math:`\mathbf{C} \in \mathcal{S}_{++}^m` to
# :math:`\mathbf{W}^\top\mathbf{C}\mathbf{W} \in \mathcal{S}_{++}^p`
# (:func:`~spd_learn.functional.bimap_transform`). We freeze
# :math:`\mathbf{W}_0 \in \operatorname{St}(m, p)` and fit a low-rank adapter
# :math:`\mathbf{W} = \mathbf{W}_0 + \mathbf{B}\mathbf{A}` to the outputs of a
# known teacher :math:`\mathbf{W}_0 + \mathbf{B}_\star\mathbf{A}_\star`, on
# covariances of Gaussian noise (:math:`m = 12`, :math:`p = 6`,
# :math:`r = 3`), with the squared AIRM loss
# (:func:`~spd_learn.functional.airm_distance`).
#
# We compare **ProLand** (:math:`\rho = 0.12`), the same update **without
# Landing** (:math:`\rho = 0`), and **per-factor Muon**, which orthogonalizes the
# two factor gradients separately. All three get the same budget: five learning
# rates, chosen by the median final loss on five tuning problems, then ten new
# problems with fixed seeds. The step size is constant for 60 updates, then falls
# linearly over the last 40 and is zero at the final one. This schedule is our
# choice; the paper's decoder benchmarks use a constant rate.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for the synthetic BiMap adapter comparison</summary>

M_CH, P_SUB, R_AD, N_STEP = 12, 6, 3, 100


def adapt_bimap_lora(seed, method, lr):
    """Return loss and violation at all N_STEP + 1 states, and the final W."""
    torch.manual_seed(seed)
    w_0 = stiefel_(torch.empty(M_CH, P_SUB))
    b_star = stiefel_(torch.empty(M_CH, R_AD))
    a_star = 0.45 * torch.randn(R_AD, P_SUB)
    covs = spd.real_covariance(torch.randn(24, M_CH, 40))
    covs = covs + 0.1 * torch.eye(M_CH)
    targets = spd.bimap_transform(covs, w_0 + b_star @ a_star)
    b_t = stiefel_(torch.empty(M_CH, R_AD))
    a_t = 0.05 * torch.randn(R_AD, P_SUB)
    momentum = (torch.zeros(M_CH, 1), torch.zeros(P_SUB, 1))
    m_a, m_b = torch.zeros_like(a_t), torch.zeros_like(b_t)
    hist = []
    for t in range(N_STEP + 1):
        w_t = (w_0 + b_t @ a_t).requires_grad_(True)
        outputs = spd.bimap_transform(covs, w_t)
        loss = (spd.airm_distance(outputs, targets) ** 2).mean()
        violation = torch.linalg.matrix_norm(gram_error(b_t), ord=2)
        hist.append((loss.item(), violation.item()))
        if t == N_STEP:
            return np.array(hist).T, w_t.detach()
        (g_w,) = torch.autograd.grad(loss, w_t)
        step_size = lr * min(1.0, (N_STEP - t - 1) / 40.0)
        g_a, g_b = b_t.mT @ g_w, g_w @ a_t.mT
        if method == "Per-factor Muon":
            m_a, m_b = 0.85 * m_a + 0.15 * g_a, 0.85 * m_b + 0.15 * g_b
            a_t = a_t - step_size * compact_polar(0.85 * m_a + 0.15 * g_a)
            b_t = b_t - step_size * compact_polar(0.85 * m_b + 0.15 * g_b)
        else:
            rho = 0.12 if method == "ProLand" else 0.0
            b_t, a_t, momentum = proland_thin_step(
                b_t, a_t, g_a, g_b, momentum, step_size, rho, beta=0.85
            )


def final_loss(seed, method, lr):
    """Final loss of one run, or inf if the run diverges."""
    try:
        return adapt_bimap_lora(seed, method, lr)[0][0, -1]
    except torch.linalg.LinAlgError:
        return np.inf


LR_GRID = (0.0125, 0.025, 0.05, 0.1, 0.2)
runs, summary = {}, []
for name in ("ProLand", "No Landing", "Per-factor Muon"):
    tune = [[final_loss(s, name, lr) for s in range(5)] for lr in LR_GRID]
    lr_best = LR_GRID[np.argmin(np.median(tune, axis=1))]
    out = [adapt_bimap_lora(s, name, lr_best) for s in range(100, 110)]
    runs[name] = np.stack([hist for hist, _ in out])
    peak = runs[name][:, 1].max(axis=1)
    final = runs[name][:, :, -1]
    median_final_loss, median_final_violation = np.median(final, axis=0)
    w_fin = torch.stack([w for _, w in out])
    w_viol = torch.linalg.matrix_norm(gram_error(w_fin), ord=2).numpy()
    s_min = torch.linalg.svdvals(w_fin).min().item()
    summary.append(
        f"{name}: lr {lr_best}, final loss {median_final_loss:.1e}, "
        f"diverged in tuning: {np.isinf(tune).sum()}\n"
        f"  ||B'B - I||: peak {np.median(peak):.2f} "
        f"(above 1 in {(peak > 1).sum()} of 10 runs), "
        f"final {median_final_violation:.1e}\n"
        f"  ||W'W - I||: final {np.median(w_viol):.2f} | "
        f"smallest singular value of any W: {s_min:.2f}"
    )

######################################################################
# .. raw:: html
#
#    </details>

print("Medians over ten held-out problems", *summary, sep="\n")
figures.plot_bimap_spd_adaptation(runs)
plt.show()

######################################################################
# **Figure 3.** Median and interquartile range over ten held-out problems, each
# method at its own tuned learning rate. **A**, with an equal tuning budget the
# three losses overlap. The order of their medians is not stable: starting the
# decay one update later swaps the two controls, so these ten problems do not
# rank the methods. **B**, ProLand ends much closer to the Stiefel manifold, but
# it does not stay close throughout. Its violation has a median peak of ``0.88``
# and exceeds ``1`` in ``3`` of the ten runs (the thin blue line is the largest
# value over runs), before it falls to a median of ``7.9e-04``. The medians of
# both updates without Landing finish above ``1``.
#
# The excursions come from :math:`\mathbf{D}_B`, which contains
# :math:`\mathbf{A}^\dagger`, so a small singular value of :math:`\mathbf{A}` can
# amplify it. :math:`\mathbf{A}` starts small, and most runs peak early.
# Proposition 4.1 keeps the violation below some :math:`\epsilon < 1` during the
# whole run, but only if :math:`\gamma` is small enough relative to the smallest
# singular value of :math:`\mathbf{A}`. This experiment does not enforce that
# condition, and the runs that exceed ``1`` cannot satisfy it, so neither the size
# of the excursions nor the recovery is guaranteed here.
#
# The step size therefore still matters. At the largest rate, ``0.2``, ProLand
# diverged on ``4`` of the ``5`` tuning problems, and the other two methods on
# none: once an eigenvalue of
# :math:`\mathbf{B}^\top\mathbf{B} - \mathbf{I}` exceeds :math:`2 / \rho`, the
# Landing correction amplifies it instead of shrinking it.
#
# Landing also constrains :math:`\mathbf{B}` only. The adapted filter
# :math:`\mathbf{W}_0 + \mathbf{B}\mathbf{A}` is **not** on the Stiefel manifold
# (its final Gram error has a median of about ``1.81`` for every method), and
# nothing in the update prevents it from losing rank, which would make
# :math:`\mathbf{W}^\top\mathbf{C}\mathbf{W}` singular. The printed smallest
# singular value checks that this did not happen here.
#
# 4. What the authors measured across GLUE and 3B–16B language models
# -------------------------------------------------------------------
#
# Across **11 language benchmarks** and **8 encoder/decoder model–rank
# configurations**—DeBERTa-v3-base on 4 GLUE tasks (:math:`r = 16`),
# AdamW-pretrained **Qwen2.5-3B** and **Llama-3.2-3B** (:math:`r \in \{4, 8, 16\}`),
# and Muon-pretrained **Moonlight-16B-A3B** (:math:`r = 16`)—Zhou et al.
# report ProLand first in **every** model–rank average, with
# :math:`\rho = 0.05` throughout. The learning-rate protocol differs by model:
# a fixed :math:`3 \times 10^{-4}` for DeBERTa, a three-point grid selected on a
# PIQA holdout for the two 3B models, and rates taken from the sMuon paper for
# Moonlight. The comparator column lists the best non-AdamW baseline:
#
# .. list-table:: Reported LoRA fine-tuning benchmarks and Landing ablation (:cite:t:`zhou2027proland`)
#    :header-rows: 1
#
#    * - Backbone & Benchmark
#      - Rank
#      - AdamW
#      - Best other baseline
#      - ProLand
#    * - DeBERTa-v3-base (4 GLUE avg)
#      - r = 16
#      - 81.42
#      - 83.89 (sMuon)
#      - 84.46 ± 0.38
#    * - Qwen2.5-3B (7-task zero-shot)
#      - r = 4 / 8 / 16
#      - 66.60 / 66.73 / 66.97
#      - 66.73 / 66.92 / 66.96
#      - 67.56 / 68.02 / 67.89
#    * - Llama-3.2-3B (7-task zero-shot)
#      - r = 4 / 8 / 16
#      - 64.55 / 64.47 / 64.29
#      - 65.14 / 65.54 / 65.71
#      - 65.69 / 66.05 / 66.29
#    * - Moonlight-16B-A3B (Muon-pretrained)
#      - r = 16
#      - 66.89
#      - 71.68 (Per-factor Muon)
#      - 72.14 (+5.25 vs AdamW)
#    * - OpenBookQA Landing ablation
#      - r = 16 (Acc / Med viol)
#      - —
#      - 38.93% / 101.4e-3 (ρ = 0); 39.67% / 0.5e-3 (retraction)
#      - 40.73% / 7.6e-3 (−92.5% viol vs ρ = 0)
#
# Three takeaways:
#
# - **Rates for stationarity and feasibility (Theorem 4.2).** In exact
#   arithmetic and for a large enough number of updates :math:`T`, an iterate
#   drawn uniformly from the tail
#   :math:`t \ge \lceil 2b \log T / |\log q_C| \rceil` of the run, independently of
#   its randomness, satisfies in expectation (:math:`b = 1/2` with exact and
#   :math:`3/4` with stochastic gradients):
#
#   - with exact gradients, constant :math:`\gamma = \theta T^{-1/2}`, and
#     :math:`\beta` independent of :math:`T`:
#     :math:`\|\Pi_t\nabla f\|_* = \mathcal{O}(T^{-1/2})` and
#     :math:`\|\mathbf{C}_t\|_{\mathrm{op}} = \mathcal{O}(T^{-1})`;
#   - with stochastic gradients, constant :math:`\gamma = c_\gamma T^{-3/4}`,
#     and :math:`1 - \beta = c_\beta T^{-1/2}`: :math:`\mathcal{O}(T^{-1/4})` and
#     :math:`\mathcal{O}(T^{-3/2})`.
#
#   This requires a smooth objective that is bounded below, with unbiased
#   gradients of bounded variance (Assumption 4.1), the bounds on
#   :math:`\mathbf{A}_t` (Assumption 4.2), the conditions of Proposition 4.1, and
#   an initial momentum at bounded distance from the projected gradient. None of
#   :math:`\rho`, :math:`\epsilon`, and these bounds may depend on :math:`T`.
# - **Moonlight.** On this Muon-pretrained checkpoint ProLand exceeds the AdamW
#   adapter by ``+5.25`` points and per-factor Muon by ``+0.46``.
# - **For** ``spd_learn``. In the experiment above, ``proland_thin_step`` brought
#   the adapter basis :math:`\mathbf{B}` back close to orthonormal by the end of
#   the run, after excursions along the way. Only under the conditions of
#   Proposition 4.1 does the paper bound the violation during the whole run. The
#   step uses no retraction, but it still computes thin QR factorizations,
#   pseudo-inverses, and a small SVD. It does not keep an adapted
#   :class:`~spd_learn.modules.BiMap` filter orthonormal, or full rank.
#
# .. seealso::
#
#    - :ref:`tutorial-imuon` — intrinsic Riemannian Muon optimization on matrix
#      manifolds (:func:`~spd_learn.functional.imuon_direction`).
#    - :ref:`tutorial-gevd-loewner` — AIRM distances and Loewner backpropagation
#      (:cite:t:`congedo2026newlook`).
#    - :class:`~spd_learn.modules.BiMap` — bilinear spatial-filter projections
#      on SPD covariance matrices.
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
