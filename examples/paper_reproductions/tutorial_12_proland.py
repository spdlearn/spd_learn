# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-proland:

ProLand: Retraction-Free Stiefel Landing and Muon Adapter Updates
=================================================================

When you adapt a spatial-filter matrix or linear layer through a low-rank
increment :math:`\Delta\mathbf{W} = \mathbf{B}\mathbf{A}`
(:math:`\mathbf{B} \in \mathbb{R}^{m \times r}`,
:math:`\mathbf{A} \in \mathbb{R}^{r \times n}`), unconstrained AdamW often
drives the columns of :math:`\mathbf{B}` toward collinear directions, wasting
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
   computed via the canonical polar factor
   (:func:`~spd_learn.functional.orthogonal_polar_factor`) on an exact
   :math:`2r \times 2r` thin core—never forming dense :math:`m \times n`
   optimizer states.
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
   :func:`~spd_learn.functional.orthogonal_polar_factor` ·
   :func:`~spd_learn.functional.bimap_transform` ·
   :class:`~spd_learn.modules.BiMap`

.. meta::
   :description: Reproduce Zhou et al. (ICLR 2027) ProLand in PyTorch with SPD Learn: infeasible Stiefel escape from retraction traps, B^T D_B = 0 Gram decoupling, exact 2r x 2r polar core, and BiMap SPD spatial-filter adaptation.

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

1. Why per-step Stiefel retractions can trap an adapter—and how Landing escapes
-------------------------------------------------------------------------------

Before proving convergence rates, Zhou et al. (Figure 1 and Appendix H) ask a
deeper question: *does allowing temporary infeasibility change which stationary
point an optimizer reaches?* Consider fitting :math:`\operatorname{diag}(1.5, 1)`
with a rank-1 product :math:`\mathbf{W} = \mathbf{B}\mathbf{A}`
(:math:`\mathbf{B} \in \operatorname{St}(2, 1)`,
:math:`\mathbf{A} \in \mathbb{R}^{1 \times 2}`):

.. math::

   f(\mathbf{B}\mathbf{A}) = \frac{1}{2}\Bigl[
     (w_{11} - 1.5)^2 + (w_{22} - 1)^2 + 4w_{12}^2 + 4w_{21}^2
   \Bigr], \qquad \mathbf{W} = \mathbf{B}\mathbf{A} .

Because :math:`\operatorname{rank}(\mathbf{W}) \le 1` forces
:math:`w_{12}w_{21} = w_{11}w_{22}`, the off-diagonal penalty creates an
interior saddle barrier :math:`4|w_{11}w_{22}|` separating **two strict
axis minima** (up to sign symmetry
:math:`(\mathbf{B}, \mathbf{A}) \leftrightarrow (-\mathbf{B}, -\mathbf{A})`):

- the **global minimum** :math:`\mathbf{W}_{\mathrm{good}} = \operatorname{diag}(1.5, 0)`
  at :math:`\mathbf{B} = (\pm 1, 0)^\top` with objective :math:`f = 0.500`, and
- a **strict local minimum** :math:`\mathbf{W}_{\mathrm{bad}} = \operatorname{diag}(0, 1)`
  at :math:`\mathbf{B} = (0, \pm 1)^\top` with objective :math:`f = 1.125`.

Starting from the *same* feasible point
:math:`\mathbf{B}_0 = (\tfrac{1}{2}, \tfrac{\sqrt{3}}{2})^\top`,
:math:`\mathbf{A}_0 = 1.5\,\mathbf{B}_0^\top` under the exact same
product-space Muon direction rule (Appendix L.4: :math:`\beta = 0.9`,
:math:`\gamma_t = 0.2 \cdot 0.97^{\max(0, t - 100)}`), let us compare
**ProLand** (:math:`\rho = 0.30`) against **per-step polar retraction** and
**scale-compensated retraction**.
"""

# sphinx_gallery_thumbnail_number = 1

import matplotlib.pyplot as plt
import numpy as np
import proland_tutorial_utils as figures
import torch

from gevd_tutorial_utils import enable_style

import spd_learn.functional as spd


enable_style()
dt = torch.float64


def compact_polar(mat, tol=1e-12):
    """Canonical polar factor UV^T via orthogonal_polar_factor or thin SVD."""
    u_m, sv, vh = torch.linalg.svd(mat, full_matrices=False)
    keep = sv > tol
    if not bool(keep.any()):
        return torch.zeros_like(mat)
    if bool(keep.all()) and mat.shape[-2] == mat.shape[-1]:
        return spd.orthogonal_polar_factor(mat)
    return u_m[..., :, keep] @ vh[..., keep, :]


def project_product(mat, b_fac, a_fac):
    """Orthogonal projector Pi_{B,A}(Z) = P_B Z + (I - P_B) Z P_A."""
    pb = b_fac @ torch.linalg.pinv(b_fac)
    pa = torch.linalg.pinv(a_fac) @ a_fac
    return pb @ mat + (mat - pb @ mat) @ pa


def run_rank1_benchmark(mode="proland", rho=0.30, steps=800):
    """Run Appendix H & L.4 rank-1 two-minimum benchmark."""
    b_cur = torch.tensor([[0.5], [np.sqrt(3.0) / 2.0]], dtype=dt)
    a_cur = 1.5 * b_cur.mT.clone()
    h_ema = torch.zeros((2, 2), dtype=dt)
    i_1 = torch.eye(1, dtype=dt)
    b_hist, v_max = [b_cur.squeeze(1).numpy().copy()], 0.0
    for t in range(steps):
        gam = 0.2 * (0.97 ** max(0, t - 100))
        w_m = b_cur @ a_cur
        g_m = torch.stack(
            [
                torch.stack([w_m[0, 0] - 1.5, 4.0 * w_m[0, 1]]),
                torch.stack([4.0 * w_m[1, 0], w_m[1, 1] - 1.0]),
            ]
        )
        pg = project_product(g_m, b_cur, a_cur)
        h_ema = 0.9 * project_product(h_ema, b_cur, a_cur) + 0.1 * pg
        y_pol = compact_polar(0.9 * h_ema + 0.1 * pg)
        bp, ap = torch.linalg.pinv(b_cur), torch.linalg.pinv(a_cur)
        d_a = bp @ y_pol
        d_b = (y_pol - b_cur @ d_a) @ ap
        if mode == "proland":
            c_err = b_cur.mT @ b_cur - i_1
            b_cur = b_cur - gam * d_b - rho * (b_cur @ c_err)
            a_cur = a_cur - gam * d_a
        else:
            b_tmp, a_tmp = b_cur - gam * d_b, a_cur - gam * d_a
            nrm = torch.linalg.norm(b_tmp)
            b_cur = b_tmp / nrm
            a_cur = a_tmp * nrm if mode == "scaled" else a_tmp
        v_cur = abs(float((b_cur.mT @ b_cur - 1.0).item()))
        v_max = max(v_max, v_cur)
        b_hist.append(b_cur.squeeze(1).numpy().copy())
    w_end = b_cur @ a_cur
    f_end = 0.5 * float(
        (w_end[0, 0] - 1.5) ** 2
        + (w_end[1, 1] - 1.0) ** 2
        + 4.0 * w_end[0, 1] ** 2
        + 4.0 * w_end[1, 0] ** 2
    )
    v_end = abs(float((b_cur.mT @ b_cur - 1.0).item()))
    return np.array(b_hist), f_end, v_max, v_end


b_pro, f_pro, vm_pro, ve_pro = run_rank1_benchmark("proland", rho=0.30)
b_ret, f_ret, _, ve_ret = run_rank1_benchmark("retract")
_, f_scl, _, _ = run_rank1_benchmark("scaled")
assert abs(f_pro - 0.500) < 1e-6 and ve_pro < 1e-12
assert abs(f_ret - 1.125) < 1e-6 and abs(f_scl - 1.125) < 1e-6
print(
    f"ProLand (ρ=0.30): f = {f_pro:.3f} (global min), "
    f"peak |BᵀB-1| = {vm_pro:.3f}, final = {ve_pro:.1e}"
)
print(
    f"Polar retraction: f = {f_ret:.3f} | "
    f"Scale-comp. retraction: f = {f_scl:.3f} (local trap)"
)
figures.plot_infeasible_escape(b_pro, b_ret)
plt.show()

######################################################################
# **Figure 1.** Starting from :math:`\mathbf{B}_0 = (0.5, \sqrt{3}/2)^\top`,
# per-step polar retraction (dashed orange) stays glued to the Stiefel circle
# :math:`\mathbf{B}^\top\mathbf{B} = 1` and stalls at the strict local trap
# :math:`\operatorname{diag}(0, 1)` (:math:`f = 1.125`). **ProLand** (blue,
# :math:`\rho = 0.30`) temporarily steps into the surrounding ambient tube
# (:math:`\max |\mathbf{B}^\top\mathbf{B} - 1| = 0.494`), swings past the
# barrier, and lands on the global optimum :math:`\operatorname{diag}(1.5, 0)`
# at :math:`(-1, 0)^\top` (:math:`f = 0.500`) with machine-zero final
# feasibility error.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for sweeping the Landing tube across ρ in the interactive explorer</summary>

explorer_frames = []
rho_specs = [
    ("proland", 0.08, "Soft Landing (ρ = 0.08)"),
    ("proland", 0.14, "Light Landing (ρ = 0.14)"),
    ("proland", 0.20, "ProLand window (ρ = 0.20)"),
    ("proland", 0.30, "ProLand paper default (ρ = 0.30)"),
    ("proland", 0.34, "Upper escape window (ρ = 0.34)"),
    ("proland", 0.48, "Stiff Landing (ρ = 0.48)"),
    ("proland", 0.70, "Near-hard Landing (ρ = 0.70)"),
    ("retract", 0.00, "Per-step Polar Retraction"),
]
for md, rv, lb in rho_specs:
    bh, fl, vm, ve = run_rank1_benchmark(md, rho=rv)
    sub = np.vstack([bh[:180:3], bh[180::20], bh[-1:]])
    bsn = "Global min diag(1.5, 0)" if fl < 0.7 else "Local trap diag(0, 1)"
    explorer_frames.append(
        dict(
            pts=np.round(sub, 4).tolist(),
            end_xy=np.round(bh[-1], 4).tolist(),
            label=lb,
            loss=fl,
            viol_max=vm,
            viol_end=ve,
            basin=bsn,
        )
    )

######################################################################
# .. raw:: html
#
#    </details>

figures.proland_landing_explorer(explorer_frames)

######################################################################
# 2. Orthogonal decoupling (:math:`\mathbf{B}^\top\mathbf{D}_B = \mathbf{0}`) and the exact :math:`2r \times 2r` core
# -------------------------------------------------------------------------------------------------------------------
#
# Why does ProLand recover feasibility so cleanly while moving along a
# Muon-style spectral direction? At iteration :math:`t`, let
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
# Because :math:`\mathbf{B}_t^\top(\mathbf{I}_m - \mathbf{P}_{B_t}) = \mathbf{0}`
# holds **at arbitrary rank and even when** :math:`\mathbf{B}_t \notin \operatorname{St}(m, r)`,
# we always have :math:`\mathbf{B}_t^\top\mathbf{D}_{B,t} = \mathbf{0}` and
# therefore :math:`\langle \mathbf{D}_{B,t}, \mathbf{B}_t\mathbf{C}_t \rangle_F = 0`
# where :math:`\mathbf{C}_t = \mathbf{B}_t^\top\mathbf{B}_t - \mathbf{I}_r`.
# Expanding :math:`\mathbf{C}_{t+1}` yields the **exact cubic Gram recursion**
# (Proposition 4.1):
#
# .. math::
#
#    \mathbf{C}_{t+1}
#    = (1 - 2\rho)\mathbf{C}_t + (\rho^2 - 2\rho)\mathbf{C}_t^2
#      + \rho^2\mathbf{C}_t^3
#      + \gamma_t^2\,\mathbf{D}_{B,t}^\top\mathbf{D}_{B,t} .
#
# Every :math:`\mathcal{O}(\gamma_t)` linear term vanishes! As a result,
# steady-state constraint violation scales **quadratically** as
# :math:`\mathcal{O}(\gamma^2)` rather than :math:`\mathcal{O}(\gamma)`.
#
# Better still, since every matrix in :math:`\mathcal{S}_t` has rank at most
# :math:`2r`, Algorithm 2 of :cite:t:`zhou2027proland` tracks momentum solely
# through factor gradients :math:`\mathbf{g}_{A,t} = \mathbf{B}_t^\top\mathbf{G}_t`
# and :math:`\mathbf{g}_{B,t} = \mathbf{G}_t\mathbf{A}_t^\top` and evaluates
# :math:`\operatorname{polar}(\mathbf{J}_t)` via thin QR plus a tiny
# :math:`2r \times 2r` core—matching dense :math:`m \times n` arithmetic to
# machine precision in :math:`\mathcal{O}((m + n)r^2 + r^3)` operations!
#
# .. dropdown:: Derivation — Exact 2r × 2r thin-core polar realization (Proposition B.1)
#
#    Writing :math:`\mathbf{J}_t = \mathbf{L}_{J,t}\mathbf{R}_{J,t}^\top` with
#    thin :math:`2r`-column reconstructions
#    :math:`\mathbf{L}_{J,t} = [(\mathbf{B}_t^\dagger)^\top,\; (\mathbf{I} - \mathbf{P}_{B_t})\widehat{\mathbf{M}}_{B,t}]`
#    and :math:`\mathbf{R}_{J,t} = [\widehat{\mathbf{M}}_{A,t}^\top,\; \mathbf{A}_t^\dagger]`,
#    take reduced QR factorizations :math:`\mathbf{L}_{J,t} = \mathbf{Q}_L\mathbf{L}_c`
#    and :math:`\mathbf{R}_{J,t} = \mathbf{Q}_R\mathbf{R}_c`. Because
#    :math:`\mathbf{Q}_L` and :math:`\mathbf{Q}_R` have orthonormal columns,
#    the singular values of :math:`\mathbf{J}_t` coincide with those of the
#    :math:`2r \times 2r` core :math:`\mathbf{K}_c = \mathbf{L}_c\mathbf{R}_c^\top`,
#    so :math:`\operatorname{polar}(\mathbf{J}_t) = (\mathbf{Q}_L\operatorname{polar}(\mathbf{K}_c))\mathbf{Q}_R^\top`.


def proland_thin_step(b_t, a_t, g_a, g_b, l_h, r_h, gam, rho=0.05, beta=0.9):
    """One exact Algorithm 2 ProLand update using a 2r x 2r polar core."""
    m_a = beta * ((b_t.mT @ l_h) @ r_h.mT) + (1.0 - beta) * g_a
    m_b = beta * (l_h @ (r_h.mT @ a_t.mT)) + (1.0 - beta) * g_b
    hm_a = beta * m_a + (1.0 - beta) * g_a
    hm_b = beta * m_b + (1.0 - beta) * g_b
    bp, ap = torch.linalg.pinv(b_t), torch.linalg.pinv(a_t)
    l_new = torch.cat([bp.mT, m_b - b_t @ (bp @ m_b)], dim=1)
    r_new = torch.cat([m_a.mT, ap], dim=1)
    l_j = torch.cat([bp.mT, hm_b - b_t @ (bp @ hm_b)], dim=1)
    r_j = torch.cat([hm_a.mT, ap], dim=1)
    q_l, l_c = torch.linalg.qr(l_j, mode="reduced")
    q_r, r_c = torch.linalg.qr(r_j, mode="reduced")
    u_y = q_l @ compact_polar(l_c @ r_c.mT)
    bp_u = bp @ u_y
    d_a = bp_u @ q_r.mT
    d_b = (u_y - b_t @ bp_u) @ (q_r.mT @ ap)
    i_r = torch.eye(b_t.shape[1], dtype=b_t.dtype)
    b_next = b_t - gam * d_b - rho * (b_t @ (b_t.mT @ b_t - i_r))
    return b_next, a_t - gam * d_a, d_b, l_new, r_new


######################################################################
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for verifying the cubic Gram recursion, 2r-core equivalence, and O(γ²) scaling</summary>

torch.manual_seed(7)
M_D, N_D, R_D = 24, 16, 3
I_R = torch.eye(R_D, dtype=dt)
B_init = spd.orthogonal_polar_factor(torch.randn(M_D, M_D, dtype=dt))[:, :R_D]
B_init = B_init + 0.10 * torch.randn(M_D, R_D, dtype=dt)
A_init = 0.5 * torch.randn(R_D, N_D, dtype=dt)

B_dense, A_dense = B_init.clone(), A_init.clone()
B_thin, A_thin = B_init.clone(), A_init.clone()
H_dense = torch.zeros((M_D, N_D), dtype=dt)
L_h = torch.zeros((M_D, 1), dtype=dt)
R_h = torch.zeros((N_D, 1), dtype=dt)
RHO_T, GAM_T = 0.15, 0.04
err_ortho, err_gram, err_core = 0.0, 0.0, 0.0

for _ in range(25):
    G_step = torch.randn(M_D, N_D, dtype=dt)
    p_g = project_product(G_step, B_dense, A_dense)
    H_dense = 0.9 * project_product(H_dense, B_dense, A_dense) + 0.1 * p_g
    Y_d = compact_polar(0.9 * H_dense + 0.1 * p_g)
    bp_d, ap_d = torch.linalg.pinv(B_dense), torch.linalg.pinv(A_dense)
    da_d = bp_d @ Y_d
    db_d = (Y_d - B_dense @ da_d) @ ap_d
    orth_cur = float(torch.linalg.matrix_norm(B_dense.mT @ db_d))
    err_ortho = max(err_ortho, orth_cur)
    c_t = B_dense.mT @ B_dense - I_R
    c_rec = (
        (1.0 - 2.0 * RHO_T) * c_t
        + (RHO_T**2 - 2.0 * RHO_T) * (c_t @ c_t)
        + (RHO_T**2) * (c_t @ c_t @ c_t)
        + (GAM_T**2) * (db_d.mT @ db_d)
    )
    B_dense = B_dense - GAM_T * db_d - RHO_T * (B_dense @ c_t)
    A_dense = A_dense - GAM_T * da_d
    c_after = B_dense.mT @ B_dense - I_R
    err_gram = max(err_gram, float(torch.linalg.matrix_norm(c_after - c_rec)))

    B_thin, A_thin, _, L_h, R_h = proland_thin_step(
        B_thin,
        A_thin,
        B_thin.mT @ G_step,
        G_step @ A_thin.mT,
        L_h,
        R_h,
        gam=GAM_T,
        rho=RHO_T,
    )
    diff_ba = float(torch.linalg.matrix_norm(B_dense - B_thin)) + float(
        torch.linalg.matrix_norm(A_dense - A_thin)
    )
    err_core = max(err_core, diff_ba)

assert err_ortho < 1e-14 and err_gram < 1e-14 and err_core < 1e-13

# Steady-state feasibility floor across step sizes gamma: O(gamma^2) vs O(gamma)
gammas = [0.004, 0.008, 0.016, 0.032, 0.064]
viol_orth, viol_unproj = [], []
U_fix = spd.orthogonal_polar_factor(torch.randn(M_D, M_D, dtype=dt))
for gm in gammas:
    b_o = U_fix[:, :R_D].clone()
    b_u = U_fix[:, :R_D].clone()
    for k in range(100):
        ref_col = torch.roll(U_fix, shifts=k, dims=1)[:, R_D : 2 * R_D]
        pb_o = b_o @ torch.linalg.pinv(b_o)
        d_orth, _ = torch.linalg.qr(ref_col - pb_o @ ref_col, mode="reduced")
        b_o = b_o - gm * d_orth - 0.15 * (b_o @ (b_o.mT @ b_o - I_R))
        pb_u = b_u @ torch.linalg.pinv(b_u)
        q_u, _ = torch.linalg.qr(ref_col - pb_u @ ref_col, mode="reduced")
        d_unp = 0.6 * b_u + 0.8 * q_u
        b_u = b_u - gm * d_unp - 0.15 * (b_u @ (b_u.mT @ b_u - I_R))
    v_o = torch.linalg.matrix_norm(b_o.mT @ b_o - I_R, ord=2).item()
    v_u = torch.linalg.matrix_norm(b_u.mT @ b_u - I_R, ord=2).item()
    viol_orth.append(float(v_o))
    viol_unproj.append(float(v_u))

log_v = np.log(viol_orth[-1] / viol_orth[0])
slope_orth = log_v / np.log(gammas[-1] / gammas[0])
assert 1.97 < slope_orth < 2.03

dims = np.array([32, 64, 128, 256, 512, 1024, 2048], dtype=float)
r_fl = 4.0
cost_dense = 6.0 * (dims**3) + 4.0 * (dims**2) * r_fl
cost_thin = 16.0 * dims * (r_fl**2) + 6.0 * ((2.0 * r_fl) ** 3)

######################################################################
# .. raw:: html
#
#    </details>

print(
    f"Max ‖BᵀD_B‖_F = {err_ortho:.2e} | Gram err = {err_gram:.2e}\n"
    f"2r-core vs dense err = {err_core:.2e} | "
    f"log-log slope = {slope_orth:.3f} (theory 2.000)"
)
figures.plot_gram_floor_and_core_cost(
    gammas, viol_orth, viol_unproj, dims, cost_dense, cost_thin
)
plt.show()

######################################################################
# **Figure 2.** Left: Enforcing :math:`\mathbf{B}_t^\top\mathbf{D}_{B,t} = \mathbf{0}`
# cancels linear :math:`\mathcal{O}(\gamma)` interference with Landing,
# yielding an exact quadratic :math:`\mathcal{O}(\gamma^2)` steady-state
# feasibility floor (measured log-log slope ``2.00``). Right: ProLand's thin
# :math:`2r \times 2r` core reproduces dense :math:`m \times n` polar updates
# to :math:`< 10^{-14}` while cutting per-step arithmetic from
# :math:`\mathcal{O}(m^3)` to :math:`\mathcal{O}(mr^2 + r^3)`.
#
# 3. Adapting a frozen ``BiMap`` spatial filter on SPD EEG covariances
# --------------------------------------------------------------------
#
# In ``spd_learn``, :class:`~spd_learn.modules.BiMap` projects multichannel
# sensor covariances :math:`\mathbf{C} \in \mathcal{S}_{++}^m` onto informative
# spatial subspaces via
# :math:`\mathbf{W}^\top\mathbf{C}\mathbf{W} \in \mathcal{S}_{++}^p`
# (:func:`~spd_learn.functional.bimap_transform`). Across recording sessions
# or subjects, electrode shifts perturb a pretrained spatial filter
# :math:`\mathbf{W}_0 \in \operatorname{St}(m, p)` by a low-rank adapter
# :math:`\mathbf{W} = \mathbf{W}_0 + \mathbf{B}\mathbf{A}` with
# :math:`\mathbf{B} \in \operatorname{St}(m, r)` and
# :math:`\mathbf{A} \in \mathbb{R}^{r \times p}`.
#
# Let us adapt :math:`(\mathbf{B}, \mathbf{A})` (:math:`m = 12` sensors,
# :math:`p = 6` spatial filters, rank :math:`r = 3`) under intrinsic squared
# **AIRM geodesic loss** (:func:`~spd_learn.functional.airm_distance`) using
# our exact :math:`2r \times 2r` ``proland_thin_step`` (:math:`\rho = 0.12`),
# comparing against **ProLand without Landing** (:math:`\rho = 0`) and
# **uncoordinated per-factor Muon**.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for BiMap SPD spatial-filter adaptation with ProLand</summary>

torch.manual_seed(19)
M_CH, P_SUB, R_AD, N_B = 12, 6, 3, 24
I_AD = torch.eye(R_AD, dtype=dt)


def rand_stiefel(rows, cols):
    q_m = spd.orthogonal_polar_factor(torch.randn(rows, rows, dtype=dt))
    return q_m[:, :cols]


W0, B_gt = rand_stiefel(M_CH, P_SUB), rand_stiefel(M_CH, R_AD)
A_gt = 0.45 * torch.randn(R_AD, P_SUB, dtype=dt)
X_ep = torch.randn(N_B, M_CH, 40, dtype=dt)
C_ep = (X_ep @ X_ep.mT) / 40.0 + 0.1 * torch.eye(M_CH, dtype=dt)
Y_ep = spd.bimap_transform(C_ep, W0 + B_gt @ A_gt)


def adapt_bimap_lora(rho_val, coordinated=True, n_steps=100):
    torch.manual_seed(42)
    b_f = rand_stiefel(M_CH, R_AD)
    a_f = 0.05 * torch.randn(R_AD, P_SUB, dtype=dt)
    lh = torch.zeros((M_CH, 1), dtype=dt)
    rh = torch.zeros((P_SUB, 1), dtype=dt)
    ha, hb = torch.zeros_like(a_f), torch.zeros_like(b_f)
    losses, viols = [], []
    for t in range(n_steps):
        w_eff = (W0 + b_f @ a_f).detach().requires_grad_(True)
        y_hat = spd.bimap_transform(C_ep, w_eff)
        loss = (spd.airm_distance(y_hat, Y_ep) ** 2).mean()
        (g_w,) = torch.autograd.grad(loss, w_eff)
        losses.append(float(loss.item()))
        v_op = torch.linalg.matrix_norm(b_f.mT @ b_f - I_AD, ord=2).item()
        viols.append(float(v_op))
        # Linear decay over final 40% of updates (matching Section 5.1)
        decay = max(0.12, 1.0 - max(0, t - 60) / 42.0)
        gam = 0.048 * decay
        g_a, g_b = b_f.mT @ g_w, g_w @ a_f.mT
        if coordinated:
            b_f, a_f, _, lh, rh = proland_thin_step(
                b_f, a_f, g_a, g_b, lh, rh, gam=gam, rho=rho_val, beta=0.85
            )
        else:
            ha = 0.85 * ha + 0.15 * g_a
            hb = 0.85 * hb + 0.15 * g_b
            da = compact_polar(0.85 * ha + 0.15 * g_a)
            db = compact_polar(0.85 * hb + 0.15 * g_b)
            b_f = b_f - 0.5 * gam * db
            a_f = a_f - 0.5 * gam * da
    return np.array(losses), np.array(viols)


l_pro, v_pro = adapt_bimap_lora(0.12, coordinated=True)
l_nol, v_nol = adapt_bimap_lora(0.00, coordinated=True)
l_pfm, v_pfm = adapt_bimap_lora(0.00, coordinated=False)
red_pct = 100.0 * (1.0 - v_pro[-1] / v_nol[-1])
assert red_pct > 98.0 and l_pro[-1] < 0.25 * l_pfm[-1]

######################################################################
# .. raw:: html
#
#    </details>

print(
    f"BiMap AIRM loss — ProLand: {l_pro[-1]:.2e} | "
    f"NoLand: {l_nol[-1]:.2e} | PerFactor: {l_pfm[-1]:.2e}\n"
    f"Stiefel viol — ProLand: {v_pro[-1]:.2e} vs "
    f"NoLand: {v_nol[-1]:.3f} ({red_pct:.1f}% lower)"
)
figures.plot_bimap_spd_adaptation(
    np.arange(len(l_pro)), l_pro, l_nol, l_pfm, v_pro, v_nol, v_pfm
)
plt.show()

######################################################################
# **Figure 3.** Left: Product-space spectral coordination drives the
# :class:`~spd_learn.modules.BiMap` AIRM distance down an order of magnitude
# faster than uncoordinated per-factor Muon. Right: Without Landing
# (:math:`\rho = 0`), basis columns drift far off :math:`\operatorname{St}(12, 3)`,
# whereas ProLand (:math:`\rho = 0.12`) cuts final Stiefel violation by over
# ``99%`` with zero per-step SVD/QR retractions.
#
# 4. What the authors measured across GLUE and 3B–16B language models
# -------------------------------------------------------------------
#
# Across **11 language benchmarks** and **8 encoder/decoder model–rank
# configurations**—DeBERTa-v3-base on 4 GLUE tasks (:math:`r = 16`),
# AdamW-pretrained **Qwen2.5-3B** and **Llama-3.2-3B** (:math:`r \in \{4, 8, 16\}`),
# and Muon-pretrained **Moonlight-16B-A3B** (:math:`r = 16`)—Zhou et al.
# report ProLand first in **every** model–rank average (:math:`\rho = 0.05`
# throughout, zero hyperparameter search beyond the shared 3-point learning-rate
# grid):
#
# .. list-table:: Reported LoRA fine-tuning benchmarks and Landing ablation (:cite:t:`zhou2027proland`)
#    :header-rows: 1
#
#    * - Backbone & Benchmark
#      - Rank
#      - AdamW
#      - Strongest Baseline
#      - ProLand (Ours)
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
#      - 38.93% / 101.4e-3 (ρ = 0)
#      - 40.73% / 7.6e-3 (−92.5% viol)
#
# Three practical takeaways stand out for geometric deep learning in
# ``spd_learn``:
#
# - **Joint stationarity + feasibility rates (Theorem 4.2).** ProLand achieves
#   :math:`\mathcal{O}(T^{-1/2})` product-space nuclear-norm stationarity and
#   :math:`\mathcal{O}(T^{-1})` Stiefel violation deterministically, and
#   :math:`\mathcal{O}(T^{-1/4})` stationarity with :math:`\mathcal{O}(T^{-3/2})`
#   Stiefel violation under stochastic gradients—at a single common output!
# - **Optimizer compatibility matters.** On the Muon-pretrained Moonlight-16B
#   checkpoint, retaining spectral updates in product space outperforms AdamW
#   LoRA by ``+5.25`` percentage points while still beating per-factor Muon and
#   retraction-based Riemannion.
# - **Drop-in retraction-free Stiefel adapters for SPD networks.** Any
#   orthonormal :class:`~spd_learn.modules.BiMap` spatial projection can be
#   adapted or trained inside a controllable feasibility tube using
#   ``proland_thin_step`` without differentiating through per-step SVD/QR
#   retractions.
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
