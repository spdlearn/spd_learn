# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-bmwg:

BMWG: Bayesian Matrix-Weighted Graphs on the SPD Cone
=====================================================

Imagine two weather stations across a bay—or two gene modules inside a
tumor—where each node records two signals. In winter, the first signal locks
tightly between the two nodes while the second is only loosely coupled. In
summer, the *total* coupling budget between the two nodes stays identical:
same trace, same determinant, and same individual eigenvalues. Only *which
combination* of signals moves together has rotated by 45°—now their sum rises
and falls in lockstep while their difference decouples.

If your graph assigns a single number (a scalar weight) to each edge, what
change does it report between winter and summer? *Zero.*

Dey introduces **Bayesian Matrix-Weighted Graphs** (BMWG) to resolve this blind
spot :cite:p:`dey2027bmwg`. Each edge :math:`e=(i,j)` carries its own symmetric
positive definite (SPD) weight matrix :math:`W_e \in \mathcal{S}_{++}^d`. We
walk through how BMWG turns context comparison into affine-invariant geometry
and a single generalized eigenvalue decomposition (GEVD), samples edge
posteriors on the SPD cone via **ConeMALA** without ever projecting back onto
the cone, and uses a same-truth null replicate to separate genuine structural
rewiring from finite-sample noise.

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **Fifteenth International Conference on Learning Representations** (ICLR 2027)

   **Papri Dey** :sup:`1`

   | :sup:`1` Department of Statistics, University of Missouri

   `OpenReview (RhBMJ6DiHi) <https://openreview.net/forum?id=RhBMJ6DiHi>`__ ·
   `Preprint (arXiv 2609.08055) <https://arxiv.org/abs/2609.08055>`__ ·
   `Author's repository (MIT) <https://github.com/papridey/bayesian-matrix-weighted-graphs>`__ ·
   :func:`~spd_learn.functional.airm_distance` ·
   :func:`~spd_learn.functional.exp_map_airm` ·
   :func:`~spd_learn.functional.vec_to_sym`

.. meta::
   :description: Work through Papri Dey's ICLR 2027 Bayesian Matrix-Weighted Graphs paper in PyTorch with SPD Learn: SPD edge Laplacians, GEVD directional modes, ConeMALA sampling, and null-calibrated change detection.

.. dropdown:: Run the walkthrough on your computer

   In a fresh Jupyter kernel, run the downloaded notebook from its first cell.
   It installs the matching SPD Learn source and loads the plotting helpers.
   All computations run on CPU in a few seconds.

   To run the Python script from a checkout, install the dependencies with
   ``python -m pip install -e . matplotlib scipy``. For a separate script
   download, place
   :download:`bmwg_tutorial_utils.py <../../../../../examples/paper_reproductions/bmwg_tutorial_utils.py>`
   and :download:`gevd_tutorial_utils.py <../../../../../examples/paper_reproductions/gevd_tutorial_utils.py>`
   alongside the script.

1. What does a matrix on an edge penalize?
------------------------------------------

Suppose a graph has :math:`m` nodes, each observing a vector
:math:`x_i \in \mathbb{R}^d`, stacked into :math:`x \in \mathbb{R}^{md}`. For
each undirected edge :math:`e=(i,j) \in \mathcal{E}`, an incidence block
:math:`B_e \in \mathbb{R}^{md \times d}` places :math:`+I_d` on node :math:`i`
and :math:`-I_d` on node :math:`j`, so :math:`B_e^\top x = x_i - x_j` is the
vector difference across the edge. With edge matrices
:math:`W_e \in \mathcal{S}_{++}^d` and diagonal ridge :math:`\rho > 0`, BMWG
models :math:`x \sim \mathcal{N}(0, Q(W)^{-1})` through the block Laplacian
precision

.. math::

   Q(W) = \rho I_{md} + \sum_{e \in \mathcal{E}} B_e W_e B_e^\top,
   \qquad
   x^\top Q(W) x = \rho \|x\|_2^2
   + \sum_{(i,j) \in \mathcal{E}} (x_i - x_j)^\top W_{ij} (x_i - x_j) > 0 .

Think of each edge term :math:`(x_i - x_j)^\top W_{ij} (x_i - x_j)` as an
**anisotropic multidimensional spring** linking node :math:`i` and node
:math:`j`. A scalar-weighted graph restricts :math:`W_{ij} = w_{ij} I_d`,
pulling all :math:`d` channels toward agreement with identical stiffness and
ignoring cross-channel coupling (such as pressure gradients driving wind
gradients, or one pathway co-regulating another). Letting
:math:`W_{ij} \in \mathcal{S}_{++}^d` be a full SPD matrix gives each edge its
own principal axes and cross-channel stiffnesses while preserving the two key
guarantees of scalar graph Laplacians:

1. **Automatic global positive definiteness.** In an unconstrained
   :math:`md \times md` precision matrix, editing one off-diagonal block can
   create negative eigenvalues elsewhere. Here, as long as :math:`\rho > 0` and
   every :math:`W_e \succ 0` lives on the SPD cone, :math:`Q(W) \succ 0` holds
   for *every* graph topology without cross-edge feasibility checks.
2. **Invariance to within-node units.** If we rescale or linearly mix the
   coordinates inside each node (:math:`x_i' = A x_i` for invertible
   :math:`A \in \mathrm{GL}(d)`), keeping the physical energy
   :math:`(x_i - x_j)^\top W_{ij} (x_i - x_j)` unchanged transforms every edge
   matrix by **congruence**, :math:`W_e' = A^{-\top} W_e A^{-1}`.

Let us build a 4-module, 5-edge graph (a 4-node cycle plus diagonal chord
M0–M2, with :math:`d = 2` features per node), rotate the chord M0–M2 by 45° at
exact affine-invariant distance :math:`D^* = 1.5`, and check what happens to
Euclidean Frobenius differences versus
:func:`~spd_learn.functional.airm_distance` when we change sensor units.
"""

# sphinx_gallery_thumbnail_number = 1

import bmwg_tutorial_utils as figures
import matplotlib.pyplot as plt
import numpy as np
import torch

from gevd_tutorial_utils import enable_style
from scipy.optimize import minimize

import spd_learn.functional as spd


enable_style()
dt = torch.float64
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2))
LABELS = ("M0-M1", "M1-M2", "M2-M3", "M3-M0", "M0-M2")
M, D, E, CH, RHO, NU, D_STAR = 4, 2, 5, 4, 0.5, 4.0, 1.5
EYE, B = torch.eye(D, dtype=dt), torch.zeros((5, 8, 2), dtype=dt)
for _e, (_i, _j) in enumerate(EDGES):
    B[_e, _i * D : (_i + 1) * D] = EYE
    B[_e, _j * D : (_j + 1) * D] = -EYE

r = float(np.exp(np.arccosh(np.sqrt(np.cosh(D_STAR / np.sqrt(2.0))))))
W0 = torch.diag(torch.tensor([r, 1.0 / r], dtype=dt))
R45 = torch.tensor([[1.0, -1.0], [1.0, 1.0]], dtype=dt) / np.sqrt(2.0)
W_rot = R45 @ W0 @ R45.mT
W_scale = torch.diag(torch.tensor([r * np.exp(D_STAR), 1.0 / r], dtype=dt))

A = torch.tensor([[2.0, 0.3], [0.0, 0.5]], dtype=dt)
Ai = torch.linalg.inv(A).mT
for tag, P, Q in (
    ("Original units", W0, W_rot),
    ("Changed units ", Ai @ W0 @ Ai.mT, Ai @ W_rot @ Ai.mT),
):
    d_ai = spd.airm_distance(P, Q).item()
    d_fr = torch.linalg.matrix_norm(Q - P).item()
    print(f"{tag}   AIRM {d_ai:.6f}   Frobenius ||ΔW||_F {d_fr:.3f}")

######################################################################
# Changing coordinates inside each node inflates the Euclidean matrix
# difference from 1.571 to 2.491—a 59% jump from a pure change of units—while
# the affine-invariant distance stays fixed at 1.500000.
#
# 2. Which directions strengthened, and which weakened?
# -----------------------------------------------------
#
# Knowing that edge M0–M2 moved by :math:`\delta_{\mathrm{AI}} = 1.5` tells us
# *how much* the relationship changed, not *how* it changed. Both
# ``W_scale`` (amplifying feature 1 alone, :math:`\Delta\operatorname{tr} = +7.16`)
# and ``W_rot`` (rotating the coupling axis by 45°,
# :math:`\Delta\operatorname{tr} = 0`) sit at the exact same AIRM distance
# :math:`D^* = 1.5` from :math:`W^{(0)}`.
#
# To read off the mechanism of change, Dey solves the generalized eigenvalue
# problem between the baseline edge :math:`W_e^{(0)}` and the new context
# :math:`W_e^{(1)}` via Cholesky reduction (:cite:t:`congedo2026newlook`,
# :ref:`tutorial-gevd-loewner`):
#
# .. math::
#
#    W_e^{(1)} v_k = \lambda_k W_e^{(0)} v_k, \qquad
#    \eta_k = \log \lambda_k, \qquad
#    \delta_{\mathrm{AI}}\bigl(W_e^{(0)}, W_e^{(1)}\bigr)
#    = \sqrt{\sum_{k=1}^d \eta_k^2} .
#
# Simultaneously, :math:`V^\top W_e^{(0)} V = I_d` and
# :math:`V^\top W_e^{(1)} V = \operatorname{diag}(e^{\eta_k})`:
#
# - Directions with :math:`\eta_k > 0` (:math:`\lambda_k > 1`) **strengthened**
#   in context 1.
# - Directions with :math:`\eta_k < 0` (:math:`\lambda_k < 1`) **weakened** in
#   context 1.
# - Because :math:`\sum_k \eta_k = \log\det(W_e^{(1)}) - \log\det(W_e^{(0)})`,
#   any volume-preserving rotation satisfies :math:`\sum_k \eta_k = 0`:
#   strengthening and weakening cancel in scalar summaries while splitting
#   cleanly into opposing signed modes.


def gevd_modes(W_a, W_b):
    """Solve W_b v = lam W_a v via Cholesky reduction."""
    L = torch.linalg.cholesky(W_a)
    Li = torch.linalg.inv(L)
    lam, U = torch.linalg.eigh(spd.ensure_sym(Li @ W_b @ Li.mT))
    return lam, Li.mT @ U


lam_rot, V_rot = gevd_modes(W0, W_rot)
assert abs(float(W_rot.trace() - W0.trace())) < 1e-12
assert abs(float(lam_rot.log().norm()) - D_STAR) < 1e-13
figures.plot_contours(W0, W_scale, W_rot, lam_rot, V_rot.numpy())
plt.show()

######################################################################
# **Figure 1.** Level contours :math:`\{z : z^\top W_e^{-1} z = 1\}` on chord
# M0–M2. Both perturbations move :math:`W^{(0)}` (dashed grey) by AIRM distance
# :math:`D^* = 1.5`. The 45° rotation (solid blue) keeps trace and determinant
# unchanged, while the primal GEVD rays :math:`u_k = W^{(0)} v_k \mapsto \sqrt{\lambda_k}\, u_k`
# connect the baseline contour directly onto its contracting
# (:math:`\eta_1 = -1.06`) and expanding (:math:`\eta_2 = +1.06`) axes.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for the fixed-distance slider frames</summary>

rt0, irt0 = spd.matrix_sqrt_inv.apply(W0)
S_sc = irt0 @ spd.log_map_airm(W0, W_scale) @ irt0
S_rt = irt0 @ spd.log_map_airm(W0, W_rot) @ irt0
slider_frames = []
for u in np.linspace(0.0, 1.0, 11):
    S_u = (1.0 - float(u)) * S_sc + float(u) * S_rt
    S_u = D_STAR * S_u / torch.linalg.matrix_norm(S_u)
    W_u = spd.exp_map_airm(W0, rt0 @ S_u @ rt0)
    lam_u, V_u = gevd_modes(W0, W_u)
    lbl = (
        "One-direction scale"
        if u == 0
        else ("Pure 45° rotation" if u == 1 else f"{int(u * 100)}% rotation")
    )
    U_u = (W0 @ V_u).numpy() * lam_u.sqrt().numpy()
    primal = [U_u[:, 0], U_u[:, 1]]
    slider_frames.append(
        dict(
            label=lbl,
            w0=W0.numpy(),
            w1=W_u.numpy(),
            primal=primal,
            eta=lam_u.log().numpy(),
            d_airm=spd.airm_distance(W0, W_u).item(),
            d_trace=float((W_u.trace() - W0.trace()).item()),
        )
    )

######################################################################
# .. raw:: html
#
#    </details>

figures.edge_shift_explorer(slider_frames)

######################################################################
# .. dropdown:: Work out the 45° rotation distance and GEVD modes by hand
#
#    Start from :math:`W^{(0)} = \operatorname{diag}(r, r^{-1})` with
#    :math:`r > 1`, so :math:`\det W^{(0)} = 1`. Rotating by :math:`45^\circ`
#    gives
#
#    .. math::
#
#       W_{\mathrm{rot}} = R(45^\circ)\, W^{(0)} R(45^\circ)^\top
#       = \frac{1}{2}\begin{bmatrix} r + r^{-1} & r^{-1} - r \\
#       r^{-1} - r & r + r^{-1} \end{bmatrix}.
#
#    Whitening by :math:`(W^{(0)})^{-1/2} = \operatorname{diag}(r^{-1/2}, r^{1/2})`
#    gives a symmetric matrix :math:`C` with unit determinant and diagonal
#    entries :math:`C_{11} = \frac{r + r^{-1}}{2r}` and
#    :math:`C_{22} = \frac{r + r^{-1}}{2r^{-1}}`, whose trace is
#
#    .. math::
#
#       \operatorname{tr}(C) = \frac{(r + r^{-1})^2}{2}
#       = \frac{r^2 + r^{-2}}{2} + 1 = 2\cosh^2(\log r).
#
#    Because :math:`\lambda_1 \lambda_2 = \det C = 1`, the generalized
#    eigenvalues take the reciprocal form :math:`\lambda_{1,2} = e^{\mp \eta}`
#    with :math:`2\cosh(\eta) = \operatorname{tr}(C) = 2\cosh^2(\log r)`, so
#    :math:`\cosh(\eta) = \cosh^2(\log r)` and
#    :math:`\delta_{\mathrm{AI}} = \sqrt{\eta^2 + \eta^2} = \sqrt{2}\,\eta`.
#    Setting :math:`\eta = D^*/\sqrt{2}` yields the closed-form aspect ratio
#    :math:`r = \exp\bigl(\operatorname{arccosh}\sqrt{\cosh(D^*/\sqrt{2})}\bigr) \approx 2.057`,
#    with exact GEVD modes
#    :math:`(\eta_1, \eta_2) = (-D^*/\sqrt{2}, +D^*/\sqrt{2}) \approx (-1.061, +1.061)`.
#
# 3. Sampling on the SPD cone without falling off (ConeMALA)
# ----------------------------------------------------------
#
# Given :math:`n` zero-mean observations with sample covariance
# :math:`S = \frac{1}{n}\sum_{\ell=1}^n x^{(\ell)} (x^{(\ell)})^\top`, the
# Gaussian log-likelihood couples all :math:`E` edge matrices through
# :math:`\log\det Q(W)`, so the posterior over
# :math:`(W_1, \dots, W_E) \in (\mathcal{S}_{++}^d)^E` has no conjugate closed
# form. An ordinary Euclidean Langevin update
# :math:`W_e - h \nabla_{W_e}\Phi + \sqrt{2h}\,Z_e` routinely steps outside the
# SPD cone whenever :math:`h` or the noise draw is moderate, and clamping
# negative eigenvalues breaks Metropolis–Hastings detailed balance.
#
# Dey's **ConeMALA** sampler stays strictly inside the cone by matching the
# prior measure, gradient, and proposal to product AIRM geometry:
#
# 1. **Intrinsic Wishart potential.** Independent Wishart priors
#    :math:`W_e \sim \mathcal{W}_d(\nu, \Psi)` (with :math:`\nu = d + 2` and
#    :math:`\Psi = \nu^{-1} I_d` so :math:`\mathbb{E}[W_e] = I_d`) carry
#    :math:`\frac{\nu - d - 1}{2}\log\det W_e` against flat Lebesgue measure
#    :math:`dW_e`. Changing reference measure to the affine-invariant volume
#    element :math:`(\det W_e)^{-(d+1)/2}\,dW_e` cancels :math:`-(d+1)/2`,
#    leaving the intrinsic potential
#
#    .. math::
#
#       \Phi(W) = \frac{n}{2}\bigl[\operatorname{tr}(S Q(W)) - \log\det Q(W)\bigr]
#         - \frac{\nu}{2}\sum_{e=1}^E \log\det W_e
#         + \frac{1}{2}\sum_{e=1}^E \operatorname{tr}(\Psi^{-1} W_e) .
#
# 2. **Whitened tangent proposal and exact exponential map.** At the current
#    state :math:`W_e`, whiten the Euclidean gradient into the local identity
#    frame, add isotropic symmetric noise :math:`Z_e \sim \mathcal{N}_{\mathrm{sym}}(0, I)`
#    via :func:`~spd_learn.functional.vec_to_sym`, and retract onto the cone via
#    :math:`W_e' = W_e^{1/2} \exp(T_e) W_e^{1/2} \succ 0`:
#
#    .. math::
#
#       T_e = -h\, W_e^{1/2}\bigl(\nabla_{W_e}\Phi(W)\bigr)W_e^{1/2}
#             + \sqrt{2h}\, Z_e, \qquad
#       W_e' = \operatorname{Exp}_{W_e}\bigl(W_e^{1/2} T_e W_e^{1/2}\bigr) .
#
# Every proposal is guaranteed SPD with **zero eigenvalue clamping**. Let us
# write one complete ConeMALA transition and test it at :math:`n = 0` (pure
# prior sampling, where the exact Wishart mean is :math:`\nu \Psi = I_2`).


def precision(W):
    lap = torch.einsum("eab,ebf,ecf->ac", B, W, B)
    return spd.ensure_sym(lap) + RHO * torch.eye(M * D, dtype=dt)


def phi(W, S, n, nu_e=NU, psi=NU):
    Q, trW = precision(W), torch.diagonal(W, dim1=-2, dim2=-1).sum()
    ldQ = torch.linalg.slogdet(Q).logabsdet
    ldW = torch.linalg.slogdet(W).logabsdet.sum()
    return 0.5 * (n * ((S * Q).sum() - ldQ) + psi * trW - nu_e * ldW)


def conemala_step(W, pv, gr, S, n, h, gen):
    """One projection-free product-AIRM ConeMALA Metropolis-Hastings step."""
    q, s2h = D * (D + 1) // 2, np.sqrt(2.0 * h)
    rt, _ = spd.matrix_sqrt_inv.apply(W)
    mf = spd.ensure_sym(-h * (rt @ gr @ rt))
    tf = mf + s2h * spd.vec_to_sym(torch.randn(E, q, dtype=dt, generator=gen))
    te, tv = torch.linalg.eigh(tf)
    Wp = spd.ensure_sym(rt @ (tv @ torch.diag_embed(te.exp()) @ tv.mT) @ rt)

    Wr = Wp.detach().requires_grad_(True)
    p_tensor = phi(Wr, S, n)
    pp = p_tensor.item()
    gp = spd.ensure_sym(torch.autograd.grad(p_tensor, Wr)[0])

    rtp, irtp = spd.matrix_sqrt_inv.apply(Wp)
    re, rv = torch.linalg.eigh(spd.ensure_sym(irtp @ W @ irtp))
    lre = re.log()
    assert torch.allclose(te, -lre.flip(-1), atol=1e-11)
    tr = rv @ torch.diag_embed(lre) @ rv.mT
    mr = spd.ensure_sym(-h * (rtp @ gp @ rtp))
    lq = (((tr - mr) ** 2).sum() - ((tf - mf) ** 2).sum()).item() / (-4.0 * h)
    u_draw = float(torch.rand((), generator=gen))
    if np.log(u_draw) < min(0.0, (-pp + pv) + lq):
        return Wp, pp, gp, 1
    return W, pv, gr, 0


# Sanity check at n = 0: sample the Wishart prior W_e ~ W_2(4, 1/4 I_2)
S_zero = torch.zeros((M * D, M * D), dtype=dt)
gen0, W_cur = torch.Generator().manual_seed(9), EYE.repeat(E, 1, 1)
W_req = W_cur.clone().requires_grad_(True)
p0 = phi(W_req, S_zero, 0)
pv0, gr0 = p0.item(), spd.ensure_sym(torch.autograd.grad(p0, W_req)[0])
prior_draws = []
for step in range(320):
    W_cur, pv0, gr0, _ = conemala_step(W_cur, pv0, gr0, S_zero, 0, 0.12, gen0)
    if step >= 120:
        prior_draws.append(W_cur.clone())
prior_stack = torch.stack(prior_draws)
min_eig = float(torch.linalg.eigvalsh(prior_stack).min())
mean_diag = float(prior_stack.mean((0, 1)).diagonal().mean())
assert min_eig > 0.0 and abs(mean_diag - 1.0) < 0.25
print(f"Prior (n=0): min eig {min_eig:.3f}, mean diag {mean_diag:.3f}")

######################################################################
# .. dropdown:: Why the curved-volume Jacobians cancel in Metropolis–Hastings
#
#    Mapping tangent proposals :math:`T_e \in \mathcal{S}^d` onto the SPD cone
#    via :math:`W_e' = W_e^{1/2}\exp(T_e)W_e^{1/2}` stretches AIRM volume by
#
#    .. math::
#
#       \log \bigl|\det d\operatorname{Exp}(T_e)\bigr|
#       = \sum_{1 \le i < j \le d}
#         \log \frac{\sinh\bigl((\xi_i - \xi_j)/2\bigr)}{(\xi_i - \xi_j)/2},
#
#    where :math:`\xi_1, \dots, \xi_d` are the eigenvalues of :math:`T_e` (evaluated
#    via a 5-term Horner expansion when :math:`|\xi_i - \xi_j|` is small so
#    :math:`\sinh(x)/x` never loses digits).
#
#    Why does ``conemala_step`` assert ``te == -lre.flip(-1)`` and omit that
#    Jacobian difference from ``lq``? Look at the reverse whitened tangent
#    matrix from :math:`W_e'` back to :math:`W_e`:
#
#    .. math::
#
#       (W_e')^{-1/2} W_e (W_e')^{-1/2}
#       \sim W_e^{1/2} (W_e')^{-1} W_e^{1/2} = e^{-T_e}.
#
#    Similar matrices share eigenvalues, so the eigenvalues of
#    :math:`T_e^{\mathrm{rev}} = \log\bigl((W_e')^{-1/2} W_e (W_e')^{-1/2}\bigr)`
#    are **exact negatives** :math:`(-\xi_d, \dots, -\xi_1)` of :math:`T_e`'s
#    eigenvalues! Because :math:`\sinh(-x)/(-x) = \sinh(x)/x` is even, the
#    forward and reverse volume Jacobians agree to machine precision and cancel
#    identically in the Metropolis–Hastings ratio. Crucially,
#    :math:`T_e^{\mathrm{rev}} \neq -T_e` as *matrices* (they differ by an
#    orthogonal polar factor whenever :math:`W_e` and :math:`T_e` do not
#    commute), so :math:`T_e^{\mathrm{rev}}` is still required for the reverse
#    Gaussian drift term :math:`\|T_e^{\mathrm{rev}} - M_e^{\mathrm{rev}}\|_F^2`.
#
# 4. Separating structural rewiring from finite-sample noise
# ----------------------------------------------------------
#
# Suppose two datasets :math:`C_0` and :math:`C_0'` (:math:`n = 600` samples
# each) are generated from the **exact same baseline graph** :math:`W^\star`.
# Because :math:`D_e = \delta_{\mathrm{AI}}(W_e^{(0)}, W_e^{(1)})` is a
# nonnegative distance between noisy estimates, its posterior median is strictly
# positive on every unchanged edge—and diagonal chord M0–M2 fluctuates more than
# the four cycle edges because of its local graph neighborhood. A fixed cutoff
# such as flagging edge :math:`e` whenever :math:`D_e > 0.5` therefore triggers
# systematic false positives on unchanged edges.
#
# Dey's Experiment A fixes this by separating **effect magnitude** (:math:`D_e`)
# from **change evidence**:
#
# 1. Fit a **same-truth null replicate** :math:`(C_0, C_0')` to obtain each
#    edge's finite-sample noise distribution :math:`D_{e,\mathrm{null}}` and its
#    95th percentile :math:`q_{0.95,e}^{\mathrm{null}}`.
# 2. Score any candidate comparison :math:`(C_0, C_1)` by the posterior
#    exceedance probability
#
#    .. math::
#
#       R_e = \mathbb{P}\bigl(D_{e,\mathrm{cand}} > D_{e,\mathrm{null}}\bigr),
#
#    calling an edge changed when :math:`R_e \ge 0.95` (under no change,
#    :math:`R_e \approx 0.50`).
#
# Let us run Experiment A on our 5-edge graph (:math:`n = 600`, planted
# :math:`D^* = 1.5` on chord M0–M2) under both the **one-direction scale shift**
# and the **45° pure rotation**, comparing **BMWG (ConeMALA)** against two
# natural baselines from Tables 10–12 of the paper:
#
# - **BMWG (Lebesgue MAP):** maximizes the Lebesgue log-posterior (Wishart
#   exponent :math:`\nu - d - 1`) in log-Cholesky coordinates via L-BFGS-B.
# - **Isotropic BMWG:** restricts :math:`W_e = w_e I_d` with
#   :math:`w_e \sim \mathrm{Gamma}(\nu/2, 2/\nu)`—a Bayesian scalar-edge model
#   sharing the exact same graph likelihood and prior mean :math:`I_d`.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for Lebesgue MAP, Isotropic BMWG, and the four ConeMALA chains</summary>

W_BASE = EYE.repeat(E, 1, 1)
W_BASE[CH] = W0


def fit_map(S, n, iso=False):
    ti, tj = torch.tril_indices(D, D)
    pars = (NU / D, NU / D) if iso else (NU - D - 1.0, NU)

    def to_W(x):
        if iso:
            return x.exp()[..., None] * EYE
        L = torch.zeros(E, D, D, dtype=dt)
        L[:, ti, tj] = torch.where(ti == tj, x.exp(), x)
        return L @ L.mT

    def obj(x_np):
        x = torch.tensor(x_np, dtype=dt).reshape(E, -1).requires_grad_(True)
        v = phi(to_W(x), S, n, *pars)
        return v.item(), torch.autograd.grad(v, x)[0].reshape(-1).numpy()

    opts = {"ftol": 1e-13, "gtol": 1e-5}
    x0 = np.zeros(E if iso else E * 3)
    res = minimize(obj, x0, jac=True, method="L-BFGS-B", options=opts)
    assert float(np.max(np.abs(res.jac))) < 1e-3
    return to_W(torch.from_numpy(res.x).reshape(E, -1))


def run_chain(S, n, W_init, burn=120, keep=220, thin=2, h=0.0045, seed=0):
    gen = torch.Generator().manual_seed(seed)
    Wr = W_init.clone().detach().requires_grad_(True)
    p0 = phi(Wr, S, n)
    W, pv, gr = (
        W_init.clone(),
        p0.item(),
        spd.ensure_sym(torch.autograd.grad(p0, Wr)[0]),
    )
    out, acc = [], 0
    for t in range(burn + keep * thin):
        W, pv, gr, ok = conemala_step(W, pv, gr, S, n, h, gen)
        acc += ok if t >= burn else 0
        if t >= burn and (t - burn + 1) % thin == 0:
            out.append(W.clone())
    return torch.stack(out), acc / (keep * thin)


def sim_cov(W, n, seed):
    Lq = np.linalg.cholesky(precision(W).numpy())
    z = np.random.default_rng(seed).standard_normal((M * D, n))
    y = np.linalg.solve(Lq.T, z).T
    return torch.from_numpy((y.T @ y) / n).to(dt)


N_OBS, W_sp, W_rt = 600, W_BASE.clone(), W_BASE.clone()
W_sp[CH], W_rt[CH] = W_scale, W_rot
Ws = (W_BASE, W_BASE, W_sp, W_rt)
Ss = [sim_cov(W, N_OBS, 151 + k) for k, W in enumerate(Ws)]
maps = [fit_map(S, N_OBS) for S in Ss]
isos = [fit_map(Ss[k], N_OBS, True) for k in (0, 2, 3)]
pairs = enumerate(zip(Ss, maps))
runs = [run_chain(S, N_OBS, Wi, seed=11 + k) for k, (S, Wi) in pairs]
(ch0, a0), (chn, _), (chsp, asp), (chrt, art) = runs

rng = np.random.default_rng(77)
i0, i1 = rng.choice(len(ch0), 600), rng.choice(len(chn), 600)
d_null = spd.airm_distance(ch0[i0], chn[i1]).numpy()
d_sp = spd.airm_distance(ch0[i0], chsp[i1]).numpy()
d_rt = spd.airm_distance(ch0[i0], chrt[i1]).numpy()
for dists in (d_sp, d_rt):
    r_e = (dists > d_null).mean(axis=0)
    assert r_e[CH] > 0.95 and max(r_e[e] for e in range(E) if e != CH) < 0.85


def rel_err(a, b, wt):
    dw = wt[CH] - W0
    return float((b[CH] - a[CH] - dw).norm() / dw.norm())


m_cm = (ch0.mean(0), chsp.mean(0), chrt.mean(0))
est = (m_cm, (maps[0], maps[2], maps[3]), isos)
errs = [[rel_err(a, b1, W_sp), rel_err(a, b2, W_rt)] for a, b1, b2 in est]
assert errs[0][0] < errs[2][0] and errs[0][1] < errs[2][1]

methods_eta = [
    (lb, *(float(v) for v in gevd_modes(a[CH], b[CH])[0].log()))
    for lb, a, b in (
        ("Planted truth", W_BASE, W_rt),
        ("ConeMALA", m_cm[0], m_cm[2]),
        ("Lebesgue MAP", maps[0], maps[3]),
        ("Isotropic BMWG", isos[0], isos[2]),
    )
]

######################################################################
# .. raw:: html
#
#    </details>

print(f"ConeMALA acc (C0 / scale / rot): {a0:.2f} / {asp:.2f} / {art:.2f}")
regimes = [
    ("One-direction scale shift", d_sp),
    ("45° orientation rotation (Δtr = 0)", d_rt),
]
figures.plot_localization(LABELS, d_null, regimes, D_STAR, CH)
plt.show()

######################################################################
# **Figure 2.** Notice first why null calibration matters: even under no change,
# the dashed grey 95th-percentile bar (:math:`q_{0.95}^{\mathrm{null}}`) is
# more than twice as high on diagonal chord M0–M2 (:math:`1.22`) as on cycle
# edges M0–M1 and M3–M0 (:math:`0.48\text{--}0.68` across the four cycle edges),
# so a fixed threshold like :math:`D_e > 0.8` would trigger false alarms under
# the null. Comparing candidate draws against each edge's own null distribution
# isolates M0–M2 cleanly (:math:`R_{e^*} = 1.00`) in *both* regimes while
# keeping all four unchanged edges near :math:`0.5` (:math:`R_e \in [0.30, 0.74]`,
# zero false positives).

print("Method           Scale err   Rot err   Rotated (η₁, η₂)")
for (nm, e1, e2), (es, er) in zip(methods_eta[1:], errs):
    print(f"{nm:14s}   {es:9.3f}   {er:7.3f}   ({e1:+.2f}, {e2:+.2f})")
figures.plot_recovery(methods_eta, errs)
plt.show()

######################################################################
# **Figure 3.** Comparing the three estimators brings out two distinct findings
# from Tables 10–12 of :cite:t:`dey2027bmwg`:
#
# 1. **Matrix vs. scalar edges.** Because Isotropic BMWG forces
#    :math:`W_e = w_e I_d`, its two GEVD modes are constrained to be equal
#    (:math:`\eta_1 = \eta_2 = +0.12`, overlapping grey markers near zero on
#    the left). On the trace-preserving rotation it recovers none of the change
#    (relative error 1.00, right at the dotted no-recovery baseline), and even
#    on a single-channel scale shift it incurs 0.92 error because scaling
#    :math:`I_2` over-perturbs the unchanged feature channel.
# 2. **Posterior sampling vs. point MAP.** On point matrix error alone,
#    **Lebesgue MAP and the ConeMALA posterior mean nearly tie** (0.03 vs. 0.04
#    on scaling; 0.18 vs. 0.20 on rotation). ConeMALA's essential role is not
#    beating MAP on point error—it is supplying the posterior draw distribution
#    required for null-calibrated localization (:math:`R_e` in Figure 2) and
#    non-asymptotic credible intervals on :math:`D_e` and :math:`(\eta_1, \eta_2)`.
#
# 5. What the author measured at full scale
# -----------------------------------------
#
# In the paper's full Experiment A (:math:`m = 5` gene modules, :math:`d = 3`
# pathways per module, :math:`E = 6` edges, 5 replicate seeds × 4 effect sizes
# :math:`D^* \in \{0.5, 0.75, 1.0, 1.5\}` = 120 conditions, 4 chains × 12,000
# retained transitions), Tables 10 and 12 report mean relative deformation error
# :math:`\|\widehat{\Delta W}_{e^*} - \Delta W_{e^*}^\star\|_F / \|\Delta W_{e^*}^\star\|_F`
# averaged across effect sizes:
#
# .. list-table:: Archived 120-condition Experiment A deformation error (Tables 10 & 12 of :cite:t:`dey2027bmwg`)
#    :header-rows: 1
#
#    * - Perturbation family
#      - Sample size n
#      - BMWG (ConeMALA)
#      - BMWG (Lebesgue MAP)
#      - Isotropic BMWG
#    * - One-direction (sparse)
#      - 200 / 500 / 1000
#      - 0.513 / 0.331 / 0.231
#      - 0.511 / 0.329 / 0.231
#      - 0.888 / 0.903 / 0.906
#    * - Pure orientation (Δtr = 0)
#      - 200 / 500 / 1000
#      - 0.789 / 0.458 / 0.339
#      - 0.777 / 0.454 / 0.337
#      - 1.040 / 1.037 / 1.012
#
# Three broader results from the `author's reproducibility archive
# <https://github.com/papridey/bayesian-matrix-weighted-graphs/tree/main/iclr2027>`__
# place our walkthrough in context:
#
# - **Scaling to 100-node graphs with zero false positives (Tables 4–5).**
#   Across cycle graphs with :math:`m \in \{5, 10, 20, 50, 100\}` nodes and
#   :math:`d = 3` (up to 600 scalar SPD parameters), ConeMALA reaches worst-case
#   rank-split :math:`\hat{R} \le 1.0065`, detects 25 of 25 planted changes, and
#   produces **0 false positives across 900 unchanged-edge opportunities**.
# - **When Gaussian Wald intervals around MAP break down (Table 2).** Under
#   heavy-tailed Student-:math:`t_5` observations (:math:`n = 2000`), empirical
#   MAP variance inflates to :math:`2.83\times` the inverse Fisher information,
#   dropping nominal 90% Fisher-Wald coverage to **69%** (sandwich-calibrated
#   intervals restore 89%).
# - **Real-world multivariate networks (Appendices E & F).** Applied to **8
#   Bay-Area Meteostat weather stations** (:math:`d = 4`: temperature, humidity,
#   wind speed, and pressure across 16 geographic edges and 4 seasonal regimes)
#   and **TCGA-BRCA breast-cancer expression** (ER-positive vs. ER-negative
#   tumors), GEVD directional spectra uncover seasonal thermodynamic rotations
#   and pathway-level rewirings that scalar edge weights collapse to zero.
#
# .. seealso::
#
#    - :ref:`tutorial-gevd-loewner` — single-GEVD AIRM geometry and
#      cancellation-free backpropagation (:cite:t:`congedo2026newlook`).
#    - :ref:`tutorial-imuon` — intrinsic coordinate invariance for SPD matrix
#      optimization (:cite:t:`li2026imuon`).
#    - :ref:`spd-concepts-tutorial` — geometric introduction to the SPD cone.
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
