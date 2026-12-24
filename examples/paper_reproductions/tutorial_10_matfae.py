# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-matfae:

MatFAE: Functional Representation Learning for SPD Trajectories
===============================================================

Slide a 30-second covariance window across a resting-state brain scan—or across
multichannel EEG during a cognitive task—and each participant becomes a
**continuous trajectory of SPD matrices** :math:`\mathbf{X}(t) \in \mathcal{S}_{++}^m`
over normalized scan time :math:`t \in [0, 1]`.

Now suppose Cohort 0 starts in brain state A and transitions halfway through
the scan into an orthogonal brain state B (:math:`\mathrm{A} \to \mathrm{B}`),
while Cohort 1 runs in reverse (:math:`\mathrm{B} \to \mathrm{A}`), against a
strong shared resting-state background rhythm. Two common shortcuts can lose
the information that separates them:

1. **Collapsing time.** Both cohorts spend 50% of the scan in A and 50% in B,
   so their frame-averaged SPD summaries are indistinguishable.
2. **A single global BiMap projection.** When :math:`\mathbf{X}(t_1)` and
   :math:`\mathbf{X}(t_2)` do not commute, their dominant subspaces can rotate
   over time; one thin orthonormal projection
   :math:`\mathbf{W}\mathbf{X}(t)\mathbf{W}^\top` may then fit some intervals
   and miss others.

Singh and Zhang introduce **MatFAE** to address both problems within a single
non-recurrent architecture :cite:p:`singh2027matfae`. MatFAE pairs a
diversity-regularized **multi-head BiMap** and **geodesic-shrinkage activated
pooling** on Cartan–Hadamard SPD charts with a **B-spline functional
autoencoder** whose smooth weight profile :math:`\boldsymbol{W}^{(1)}(t)` acts
as an intrinsic temporal saliency map.

We build each part with SPD Learn and test a compact version on synthetic
trajectories. On our small temporal-order problem the compact model succeeds
only for some initializations, and simple controls without training solve it.
We report every seed.

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **Fifteenth International Conference on Learning Representations** (ICLR 2027)

   **Samuel V. Singh** :sup:`1`, **Mimi Zhang** :sup:`1`

   | :sup:`1` School of Computer Science and Statistics, Trinity College Dublin

   `OpenReview (lRQA08VHtX) <https://openreview.net/forum?id=lRQA08VHtX>`__ ·
   `Preprint (arXiv 2609.30487) <https://arxiv.org/abs/2609.30487>`__ ·
   :func:`~spd_learn.functional.matrix_log` ·
   :func:`~spd_learn.functional.cholesky_log` ·
   :func:`~spd_learn.functional.sym_to_upper`

   Equation, table and appendix numbers below follow arXiv version 1
   (24 September 2026).

.. meta::
   :description: Work through Singh and Zhang's ICLR 2027 MatFAE paper in PyTorch with SPD Learn: multi-head BiMap diversity, geodesic-shrinkage activated pooling, functional B-spline autoencoders, and basis-corrected temporal saliency.

.. dropdown:: Run the walkthrough on your computer

   In a fresh Jupyter kernel, run the downloaded notebook from its first cell.
   It installs the matching SPD Learn source and loads the plotting helpers.
   All computations run on CPU in less than a minute.

   To run the Python script from a checkout, install the dependencies with
   ``python -m pip install -e . matplotlib scipy scikit-learn``. For a separate
   script download, place
   :download:`matfae_tutorial_utils.py <../../../../../examples/paper_reproductions/matfae_tutorial_utils.py>`
   and :download:`gevd_tutorial_utils.py <../../../../../examples/paper_reproductions/gevd_tutorial_utils.py>`
   alongside the script.

1. Why use several BiMap heads for rotating SPD subspaces?
----------------------------------------------------------

In :class:`~spd_learn.modules.BiMap` (:cite:t:`huang2017riemannian`), a thin
weight matrix :math:`\mathbf{W}_1 \in \mathbb{R}^{m_1 \times m}` with
orthonormal rows (:math:`\mathbf{W}_1 \mathbf{W}_1^\top = \mathbf{I}_{m_1}`,
:math:`m_1 < m`) compresses each covariance snapshot by congruence,
:math:`\mathbf{X}_1(t) = \mathbf{W}_1 \mathbf{X}(t)\mathbf{W}_1^\top \in \mathcal{S}_{++}^{m_1}`.
Because time-varying brain covariances rarely commute
(:math:`\mathbf{X}(t_1)\mathbf{X}(t_2) \neq \mathbf{X}(t_2)\mathbf{X}(t_1)`),
their active eigenspaces can drift across :math:`t`, while a single
:math:`\mathbf{W}_1` always drops what is orthogonal to its row space.

MatFAE replaces the single projection with :math:`H` parallel heads
:math:`\mathbf{X}_1^h(t) = \mathbf{W}_1^h \mathbf{X}(t)(\mathbf{W}_1^h)^\top`.
Left unregularized, multiple heads can learn the same subspace. Writing
:math:`\mathbf{P}_h = (\mathbf{W}_1^h)^\top \mathbf{W}_1^h` for
each head's rank-:math:`m_1` row-space projector, Singh and Zhang penalize
deviation from an isotropic cover of :math:`\mathbb{R}^m`:

.. math::

   \mathcal{L}_{\mathrm{div}}
   = \lambda \left\| \sum_{h=1}^H (\mathbf{W}_1^h)^\top \mathbf{W}_1^h
     - \frac{H m_1}{m}\,\mathbf{I}_m \right\|_F^2 .

Up to an additive constant, :math:`\mathcal{L}_{\mathrm{div}} / \lambda` is the
pairwise subspace overlap
:math:`2\sum_{h < k} \|\mathbf{W}_1^h (\mathbf{W}_1^k)^\top\|_F^2`; in the
overcomplete regime :math:`H m_1 > m`, where exact mutual orthogonality is
impossible, it spreads row spaces uniformly like a tight frame. The paper adds
the same penalty for the second ``BiMap`` weights :math:`\mathbf{W}_4^h`
(Appendix F). The function below omits :math:`\lambda`.
"""

# sphinx_gallery_thumbnail_number = 1

import matfae_tutorial_utils as figures
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from gevd_tutorial_utils import enable_style
from scipy.interpolate import BSpline
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

import spd_learn.functional as spd

from spd_learn.modules import ReEig


enable_style()
dt = torch.float64


def qr_rows(W_rows):
    """Project (..., out_d, in_d) onto orthonormal rows via signed thin QR."""
    Q, R = torch.linalg.qr(W_rows.mT)
    s = torch.diagonal(R, dim1=-2, dim2=-1).sign()
    s = torch.where(s == 0, torch.ones_like(s), s)
    return (Q * s.unsqueeze(-2)).mT


def div_penalty(W_heads):
    """Compute Singh & Zhang's isotropic projector-sum diversity penalty."""
    H_h, m_out, m_in = W_heads.shape
    P_sum = torch.einsum("hab,hac->bc", W_heads, W_heads)
    target = (H_h * m_out / m_in) * torch.eye(m_in, dtype=W_heads.dtype)
    return (P_sum - target).pow(2).sum()


torch.manual_seed(4)
W_dup = qr_rows(torch.randn(1, 2, 6, dtype=dt)).repeat(3, 1, 1)
W_orth = torch.eye(6, dtype=dt).reshape(3, 2, 6)
print(
    f"Diversity loss (3 identical heads vs. 3 complementary 2x6 heads):\n"
    f"  {div_penalty(W_dup).item():.3f} -> {div_penalty(W_orth).item():.3f}"
)

######################################################################
# Three identical :math:`2 \times 6` heads incur a diversity penalty of
# ``12.000``, whereas three mutually orthogonal heads partition
# :math:`\mathbb{R}^6` with exact zero residual (``0.000``).
#
# 2. Activated pooling: nonlinear without ReEig, shrunk toward identity
# ---------------------------------------------------------------------
#
# How should MatFAE fuse the :math:`H` SPD matrices
# :math:`\{\mathbf{X}_1^h(t)\}_{h=1}^H` and introduce nonlinearity? Working on
# the two zero-curvature Cartan–Hadamard charts implemented in SPD Learn—the
# **Log-Euclidean (LE)** chart :math:`\phi_{\mathrm{LE}}(\mathbf{X}) = \log(\mathbf{X})`
# (:cite:t:`arsigny2007geometric`, :func:`~spd_learn.functional.matrix_log`)
# and the **Log-Cholesky (LC)** chart
# :math:`\phi_{\mathrm{LC}}(\mathbf{X}) = \lfloor\mathfrak{L}(\mathbf{X})\rfloor + \operatorname{diag}(\log\operatorname{diag}\mathfrak{L}(\mathbf{X}))`
# (:cite:t:`lin2019riemannian`, :class:`~spd_learn.functional.cholesky_log`)—Singh
# and Zhang make three structural points:
#
# 1. **Fréchet pooling is already nonlinear (Proposition 4).** By the
#    eigenvalue interlacing theorem of Fan and Pall (1957), any single
#    orthonormal compression
#    :math:`\mathbf{W}\mathbf{X}\mathbf{W}^\top \in \mathcal{S}_{++}^{m_1}` must
#    satisfy :math:`\mu_1 \ge \lambda_{1 + m - m_1}(\mathbf{X})`. For
#    :math:`m_1 \ge 2` the set
#    :math:`\{\phi(\mathbf{W}\mathbf{X}\mathbf{W}^\top) : \mathbf{W}\mathbf{W}^\top = \mathbf{I}_{m_1}\}`
#    is in general not convex, so an average across heads can leave it, and
#    then no single ``BiMap`` gives the same output (Appendix D.3). The authors
#    conclude that two ``BiMap -> Fréchet Pooling`` blocks do not collapse to
#    one, even *without* an activation function.
# 2. **Plain pooling need not contract, and ReEig breaks scale homogeneity.**
#    LE pooling has Lipschitz constant :math:`L \le \beta / \alpha_{\min}` on
#    the spectral band
#    :math:`0 < \alpha_{\min} \le \beta < \infty` (Proposition 2). This bound
#    is at least 1, so it does not guarantee contraction. Thresholding
#    eigenvalues via :class:`~spd_learn.modules.ReEig` violates positive
#    homogeneity when a scaled eigenvalue crosses the threshold,
#    :math:`\operatorname{ReEig}_\epsilon(c\mathbf{X}) \neq c\operatorname{ReEig}_\epsilon(\mathbf{X})`.
# 3. **Fused geodesic-shrinkage Activated Pooling.** Because both charts send
#    the identity to the origin (:math:`\phi(\mathbf{I}) = \mathbf{0}`),
#    multiplying the chart average by :math:`\alpha \in (0, 1)` moves the
#    Fréchet mean :math:`\mathbf{X}_2` along the unique geodesic back toward
#    :math:`\mathbf{I}`:
#
#    .. math::
#
#       \mathbf{X}_3(t) = \phi^{-1}\!\left(
#         \frac{\alpha}{H}\sum_{h=1}^H
#         \phi\bigl(\mathbf{W}_1^h \mathbf{X}(t)(\mathbf{W}_1^h)^\top\bigr)
#       \right), \qquad
#       d_g\bigl(\mathbf{I}, \mathbf{X}_3(t)\bigr)
#       = \alpha\, d_g\bigl(\mathbf{I}, \mathbf{X}_2(t)\bigr) .
#
# Let us find one average that no single ``BiMap`` can produce, one scale gap
# of ``ReEig``, and inspect the contraction contours on
# :math:`\mathcal{S}_{++}^2`. The two heads of the first example are diagonal
# and commute: leaving the set does not require non-commuting heads.

# 1. Interlacing counterexample behind Proposition 4 (m = 4 -> m_1 = 2)
X_kf = torch.diag(torch.tensor([10.0, 10.0, 1.0, 0.01], dtype=dt))
W_kf = torch.tensor(
    [[[0, 0, 1, 0], [0, 0, 0, 1]], [[0, 0, 0, 1], [0, 0, 1, 0]]], dtype=dt
)
log_kf = spd.matrix_log.apply(W_kf @ X_kf @ W_kf.mT).mean(0)
X2_kf = spd.matrix_exp.apply(log_kf)
mu1_kf = float(torch.linalg.eigvalsh(X2_kf).max())
assert mu1_kf < 1.0  # below the interlacing bound lambda_3(X) = 1.0

# 2. ReEig scale-inhomogeneity vs. exact geodesic shrinkage contraction
reeig = ReEig(threshold=0.5)
scale_gap = float((reeig(4.0 * X2_kf) - 4.0 * reeig(X2_kf)).norm())
assert scale_gap > 0.5

W_demo = qr_rows(torch.randn(3, 2, 4, dtype=dt))
v_demo = [1.4, 0.55, 0.35, 0.25, 1.1, 0.45, -0.35, 0.95, 0.30, 0.80]
X_in = spd.matrix_exp.apply(spd.vec_to_sym(torch.tensor(v_demo, dtype=dt)))
X1_h = W_demo @ X_in @ W_demo.mT
ALPHA = 0.5
X2_le = spd.matrix_exp.apply(spd.matrix_log.apply(X1_h).mean(0))
X3_le = spd.matrix_exp.apply(ALPHA * spd.matrix_log.apply(X1_h).mean(0))
X2_lc = spd.cholesky_exp.apply(spd.cholesky_log.apply(X1_h).mean(0))
X3_lc = spd.cholesky_exp.apply(ALPHA * spd.cholesky_log.apply(X1_h).mean(0))

I2 = torch.eye(2, dtype=dt)
d_le3 = spd.log_euclidean_distance(I2, X3_le)
r_le = (d_le3 / spd.log_euclidean_distance(I2, X2_le)).item()
d_lc3 = spd.log_cholesky_distance(I2, X3_lc)
r_lc = (d_lc3 / spd.log_cholesky_distance(I2, X2_lc)).item()
assert abs(r_le - ALPHA) < 1e-13 and abs(r_lc - ALPHA) < 1e-13
print(f"Interlacing bound λ₃=1.000 vs. pooled μ₁={mu1_kf:.3f}")
print(f"ReEig scale gap: {scale_gap:.3f}")
print(f"Shrinkage LE={r_le:.3f}, LC={r_lc:.3f}")

figures.plot_activated_pooling(X1_h, X2_le, X3_le, X3_lc, ALPHA)
plt.show()

######################################################################
# **Figure 1.** Three :math:`2 \times 2` ``BiMap`` head outputs (dashed grey)
# fuse into the unregularized Fréchet mean (:math:`\alpha = 1`, purple
# dash-dot). Activated pooling at :math:`\alpha = 0.5` contracts geodesic
# distance to :math:`\mathbf{I}_2` (dotted circle) by an exact factor of
# :math:`0.5` under both Log-Euclidean (shaded blue) and Log-Cholesky (solid
# orange) geometry with a single scalar multiplication in chart space.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for the Activated Pooling shrinkage slider</summary>

m_le = spd.matrix_log.apply(X1_h).mean(0)
m_lc = spd.cholesky_log.apply(X1_h).mean(0)
pool_frames = []
for a_val in np.linspace(0.10, 1.00, 19):
    af = float(a_val)
    xe = spd.matrix_exp.apply(af * m_le)
    xc = spd.cholesky_exp.apply(af * m_lc)
    ev = torch.linalg.eigvalsh(xe)
    pool_frames.append(
        dict(
            alpha=af,
            x3_le=xe.numpy(),
            x3_lc=xc.numpy(),
            d_le=spd.log_euclidean_distance(I2, xe).item(),
            d_lc=spd.log_cholesky_distance(I2, xc).item(),
            kappa=float((ev.max() / ev.min()).item()),
        )
    )

######################################################################
# .. raw:: html
#
#    </details>

figures.activated_pooling_explorer(pool_frames)

######################################################################
# .. dropdown:: Why isometric vectorization and Log-Cholesky identity logs fit together
#
#    After a second multi-head ``BiMap`` compresses :math:`\mathbf{X}_3(t)` to
#    :math:`\mathbf{X}_4^h(t) \in \mathcal{S}_{++}^{m_2}`, MatFAE maps each
#    head into the tangent space at the identity :math:`\mathbf{I}_{m_2}`:
#
#    - Under **Log-Euclidean**, :math:`\operatorname{Log}_{\mathbf{I}}^{\mathrm{LE}}(\mathbf{Z}) = \log(\mathbf{Z})`.
#    - Under **Log-Cholesky** (Eq. 6 of :cite:t:`singh2027matfae`),
#      :math:`\operatorname{Log}_{\mathbf{I}}^{\mathrm{LC}}(\mathbf{Z}) = \lfloor\mathfrak{L}(\mathbf{Z})\rfloor + \lfloor\mathfrak{L}(\mathbf{Z})\rfloor^\top + 2\operatorname{diag}(\log\operatorname{diag}\mathfrak{L}(\mathbf{Z}))`,
#      which equals ``C + C.mT`` for ``C = spd.cholesky_log.apply(Z)``.
#
#    To pass symmetric matrices :math:`\mathbf{Y}^h(t) \in \operatorname{Sym}(m_2)`
#    into a Euclidean functional layer without distorting gradients, MatFAE
#    scales off-diagonal entries by :math:`\sqrt{2}`—implemented directly by
#    :func:`~spd_learn.functional.sym_to_upper` with ``preserve_norm=True``—so
#    :math:`\|\operatorname{vl}(\mathbf{Y})\|_2 = \|\mathbf{Y}\|_F` is an exact
#    Hilbert-space isometry whose adjoint equals its inverse
#    (:func:`~spd_learn.functional.vec_to_sym`).
#
# 3. Functional autoencoding of the order of two states
# -----------------------------------------------------
#
# Stacking the vectorized tangent heads across :math:`h = 1, \dots, H` yields a
# multivariate curve :math:`\boldsymbol{y}(t) \in \mathbb{R}^p`. Rather than
# feeding discrete frames into a recurrent cell, MatFAE projects the *entire
# continuous function* against smooth B-spline weight curves
# :math:`\boldsymbol{W}^{(1)}(t) = \sum_{k=1}^K \mathbf{C}_k B_k(t)` and
# reconstructs the full-dimensional SPD trajectory via a thin column-orthonormal
# tangent lift :math:`\mathbf{M}_2 \in \mathrm{St}(m, p_2)`. In our compact
# version:
#
# .. math::
#
#    \boldsymbol{x}^{(1)} = \operatorname{ELU}\!\left(
#      \int_0^1 \boldsymbol{W}^{(1)}(t)\,\boldsymbol{y}(t)\,dt + \boldsymbol{b}
#    \right), \qquad
#    \hat{\mathbf{X}}(t) = \operatorname{Exp}_{\mathbf{I}}\!\left(
#      \mathbf{M}_2\,\mathcal{V}^{-1}\bigl(\hat{\boldsymbol{y}}(t)\bigr)\,\mathbf{M}_2^\top
#    \right) .
#
# The matrix exponential guarantees :math:`\hat{\mathbf{X}}(t) \succ 0` at every
# time point. The decoder of the paper is deeper (Eqs. 3 and 4). A first
# functional layer produces a :math:`p_1 \times p_1` tangent matrix, a lift
# :math:`\mathbf{M}_1 \in \mathrm{St}(p_2, p_1)` and a second functional layer
# :math:`\boldsymbol{W}^{(2)}(t)` follow, and only then comes
# :math:`\mathbf{M}_2`. Decoding in these small tangent spaces cuts the size of a
# functional layer from :math:`\mathcal{O}(m^4)` to
# :math:`\mathcal{O}(p_2^4)`. We keep one functional layer and one lift, without
# functional biases, so our decoder tensor has only
# :math:`10 \times 10 \times 6` coefficients. We also set :math:`m_2 = m_1`
# (the paper has :math:`m_2 < m_1`), use the :math:`\sqrt{2}`-scaled
# vectorization in the decoder too, penalize the diversity of
# :math:`\mathbf{W}_1` only and the roughness and size of the encoder weights
# only. Widths, penalty weights, learning rates and epochs are our choices.
#
# Euclidean weights update with Adam while Stiefel weights
# (:math:`\mathbf{W}_1^h, \mathbf{W}_4^h, \mathbf{M}_2`) follow the Riemannian
# tangent gradient :math:`\Delta = \mathbf{D} - \frac{1}{2}\mathbf{M}(\mathbf{M}^\top\mathbf{D} + \mathbf{D}^\top\mathbf{M})`
# retracted via signed thin QR.
#
# Let us build a compact PyTorch ``MatFAE`` and test it on our own simulation,
# inspired by **Rung A** of the paper (Appendix G.3: 100 trajectories,
# :math:`m = 48` regions, :math:`q = 40` windows). We use 48 trajectories with
# :math:`m = 6` and :math:`q = 36`: Cohort 0 switches from State A (channels 0–1)
# to State B (channels 4–5) mid-scan (:math:`\mathrm{A} \to \mathrm{B}`), Cohort 1
# switches :math:`\mathrm{B} \to \mathrm{A}`, and channels 2–3 carry a stronger
# shared resting oscillation with a random phase.
#
# We train three variants with the seeds 0 to 9: the full compact model, one head
# only, and a model that sees each trajectory replaced by its time average. The
# one-head model has other tensor shapes, so the same seed gives it other
# initial weights and the runs are not paired. Three controls need no training: the frame mean of the
# log-matrices, their last frame minus their first, and one fixed head on
# channels 0–1 with temporal weight :math:`1 - 2t`. The last control uses our
# knowledge of the planted channels.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for the compact MatFAE model and the temporal-order comparison</summary>

Q_T, M, M1, M2, P_DEC, K_B = 36, 6, 2, 2, 4, 10
t_np = np.linspace(0.0, 1.0, Q_T)
in_kn = np.linspace(0.0, 1.0, K_B - 2)[1:-1]
knots = np.r_[np.zeros(4), in_kn, np.ones(4)]
B_np = BSpline.design_matrix(t_np, knots, 3).toarray()
B_mat = torch.tensor(B_np, dtype=dt)
B_env = B_mat.norm(dim=1).numpy()
D2 = torch.diff(torch.eye(K_B, dtype=dt), n=2, dim=0)


class CompactMatFAE(nn.Module):
    """Compact Log-Euclidean MatFAE with one decoder lift."""

    def __init__(self, n_heads=3, alpha=0.5, use_func=True):
        super().__init__()
        self.H, self.alpha, self.use_func = n_heads, alpha, use_func
        p_in, p_out = n_heads * 3, P_DEC * (P_DEC + 1) // 2
        self.W1 = qr_rows(torch.randn(n_heads, M1, M, dtype=dt))
        self.W4 = qr_rows(torch.randn(n_heads, M2, M1, dtype=dt))
        self.M2_lift = qr_rows(torch.randn(P_DEC, M, dtype=dt)).mT
        self.C_enc = nn.Parameter(torch.randn(K_B, 6, p_in, dtype=dt) * 0.12)
        self.b_enc = nn.Parameter(torch.zeros(6, dtype=dt))
        self.enc_mlp = nn.Linear(6, 3, dtype=dt)
        self.dec_mlp = nn.Linear(3, 6, dtype=dt)
        self.C_dec = nn.Parameter(torch.randn(K_B, p_out, 6, dtype=dt) * 0.12)

    def f_module(self, X):
        X1 = torch.einsum("hab,nqbc,hdc->nqhad", self.W1, X, self.W1)
        m_log = spd.matrix_log.apply(X1).mean(2)
        X3 = spd.matrix_exp.apply(self.alpha * m_log)
        X4 = torch.einsum("hab,nqbc,hdc->nqhad", self.W4, X3, self.W4)
        return spd.sym_to_upper(spd.matrix_log.apply(X4)).flatten(-2)

    def forward(self, X):
        y = self.f_module(X)
        W_t = torch.einsum("qk,koi->qoi", B_mat, self.C_enc)
        y_in = y if self.use_func else y.mean(1, keepdim=True).expand_as(y)
        integ = torch.einsum("qoi,nqi->no", W_t, y_in) / Q_T
        z = self.enc_mlp(nn.functional.elu(integ + self.b_enc))
        hd = nn.functional.elu(self.dec_mlp(z))
        y_hat = torch.einsum("qk,kpo,no->nqp", B_mat, self.C_dec, hd)
        U = self.M2_lift @ spd.vec_to_sym(y_hat) @ self.M2_lift.mT
        return z, U, y, W_t


def stiefel_step(M_col, G_col, lr=0.08):
    sym = M_col.mT @ G_col + G_col.mT @ M_col
    upd = M_col - lr * (G_col - 0.5 * (M_col @ sym))
    return qr_rows(upd.mT).mT


def fit_matfae(X, n_heads=3, use_func=True, epochs=80, seed=7):
    torch.manual_seed(seed)
    mod = CompactMatFAE(n_heads=n_heads, use_func=use_func)
    for S_p in (mod.W1, mod.W4, mod.M2_lift):
        S_p.requires_grad_(True)
    opt = torch.optim.Adam(mod.parameters(), lr=0.03)
    target = spd.matrix_log.apply(X).detach()
    for _ in range(epochs):
        opt.zero_grad()
        _, U, _, _ = mod(X)
        rec = (target - U).pow(2).mean()
        r_pen = torch.einsum("rk,koi->roi", D2, mod.C_enc).pow(2).mean()
        l2_c = mod.C_enc.pow(2).mean()
        reg = 0.03 * div_penalty(mod.W1) + 3e-3 * r_pen + 2e-3 * l2_c
        (rec + reg).backward()
        opt.step()
        with torch.no_grad():
            for W in (mod.W1, mod.W4):
                W.copy_(stiefel_step(W.mT, W.grad.mT).mT)
                W.grad.zero_()
            mod.M2_lift.copy_(stiefel_step(mod.M2_lift, mod.M2_lift.grad))
            mod.M2_lift.grad.zero_()
    with torch.no_grad():
        z, U, y, W_t = mod(X)
    for W in (mod.W1, mod.W4, mod.M2_lift.mT):  # still on Stiefel
        eye = torch.eye(W.shape[-2], dtype=dt).expand(*W.shape[:-1], -1)
        torch.testing.assert_close((W @ W.mT).detach(), eye)
    assert torch.linalg.eigvalsh(spd.matrix_exp.apply(U)).min() > 0
    return z.numpy(), y.numpy(), W_t.numpy()


rng = np.random.default_rng(14)
trajs_a, y_ord = [], []
for cls in (0, 1):
    for _ in range(24):
        jit = rng.uniform(-0.06, 0.06)
        ga = 0.5 * (1.0 - np.tanh(7.0 * (t_np - (0.5 + jit))))
        ga = 1.0 - ga if cls == 1 else ga
        gb = 1.0 - ga
        Y = rng.standard_normal((Q_T, M, M)) * 0.12
        Y = 0.5 * (Y + Y.swapaxes(-1, -2))
        bg = 1.35 * np.sin(2.0 * np.pi * t_np + rng.uniform(0.0, 2.0 * np.pi))
        Y[:, 2, 3] += bg
        Y[:, 3, 2] += bg
        Y[:, 0, 1] += 0.95 * ga
        Y[:, 1, 0] += 0.95 * ga
        Y[:, 4, 5] += 0.95 * gb
        Y[:, 5, 4] += 0.95 * gb
        trajs_a.append(spd.matrix_exp.apply(torch.tensor(Y, dtype=dt)))
        y_ord.append(cls)
X_ord, y_ord = torch.stack(trajs_a), np.array(y_ord)


def cluster_ari(feat, labels):
    pred = KMeans(2, n_init=10, random_state=0).fit_predict(feat)
    return float(adjusted_rand_score(labels, pred))


log_vec = spd.sym_to_upper(spd.matrix_log.apply(X_ord)).numpy()
fixed_head = torch.eye(M, dtype=dt)[:, :M1]
log_head = spd.matrix_log.apply(spd.bimap_transform(X_ord, fixed_head))
head_vec = spd.sym_to_upper(log_head).numpy()
fixed_feat = np.einsum("q,nqp->np", 1.0 - 2.0 * t_np, head_vec)
last_first = log_vec[:, -1] - log_vec[:, 0]

SEEDS = range(10)
variants = [
    ("Time-averaged input", dict(n_heads=3, use_func=False)),
    ("Single-head (H = 1)", dict(n_heads=1, use_func=True)),
    ("Compact MatFAE (H = 3)", dict(n_heads=3, use_func=True)),
]
ari_rows = [
    ("Frame-mean LogEig", [cluster_ari(log_vec.mean(1), y_ord)]),
    ("Last minus first frame", [cluster_ari(last_first, y_ord)]),
    ("Fixed head, weight 1 - 2t", [cluster_ari(fixed_feat, y_ord)]),
]
for name, kwargs in variants:
    fits = [fit_matfae(X_ord, seed=seed, **kwargs) for seed in SEEDS]
    ari_rows.append((name, [cluster_ari(fit[0], y_ord) for fit in fits]))

log_ord = spd.matrix_log.apply(X_ord).numpy()
c_ab = (log_ord[y_ord == 0, :, 0, 1] - log_ord[y_ord == 0, :, 4, 5]).mean(0)
c_ba = (log_ord[y_ord == 1, :, 0, 1] - log_ord[y_ord == 1, :, 4, 5]).mean(0)

######################################################################
# .. raw:: html
#
#    </details>

for name, scores in ari_rows:
    print(f"{name}\n  ARI = " + " ".join(f"{v:+.2f}" for v in scores))
figures.plot_regime_ablation(t_np, c_ab, c_ba, ari_rows)
plt.show()

######################################################################
# **Figure 2.** A: the two planted states in opposite order. B: grey diamonds are
# controls without training, blue dots are single initializations. Averaging
# over time removes the order, so ``Frame-mean LogEig`` and ``Time-averaged
# input`` stay at chance. With :math:`H = 3` heads the compact model separates
# the cohorts in 2 of 10 runs, and with one head in 1 of 10. The other runs stay
# near chance (``ARI`` at most 0.07), so this experiment gives no evidence that
# several heads help.
#
# Both controls that keep the order separate the cohorts perfectly without
# training. The planted states occupy separate channel pairs and commute apart
# from the noise, so one head on channels 0–1 is enough. This toy problem tests
# whether a method uses temporal order. It does not test rotating subspaces, and
# the compact model shows no advantage on it.
#
# 4. Basis-corrected temporal saliency
# ------------------------------------
#
# Because :math:`\boldsymbol{W}^{(1)}(t)` multiplies :math:`\boldsymbol{y}(t)`
# directly under the time integral, its Frobenius norm
# :math:`g(t) = \|\boldsymbol{W}^{(1)}(t)\|_F` measures how strongly the encoder
# weights each scan window. It is a proxy that reads only the weights, not the
# size of :math:`\boldsymbol{y}(t)`. Singh and Zhang point out a subtle pitfall
# with clamped open-uniform B-splines (Appendix G.6): at the scan
# boundaries :math:`t \in \{0, 1\}`, a single basis function takes value 1, so
# the basis :math:`\ell_2` envelope
#
# .. math::
#
#    e(t) = \sqrt{\sum_{k=1}^K B_k(t)^2}
#
# equals ``1.00`` at both endpoints and stays below 1 in the interior. For our
# cubic basis it dips to ``0.65``, a boundary inflation of up to
# ``1 / 0.65 ≈ 1.5x`` even for random coefficients without any temporal
# preference (the paper reports about :math:`1 / 0.68` for its basis). Dividing out that geometric envelope yields the
# **basis-corrected saliency profile** :math:`\tilde{g}(t) = g(t) / e(t)`.
#
# In Appendix G.6 the authors apply this profile to COBRE resting-state fMRI.
# We do not use these recordings. As a synthetic illustration, we plant a
# transient connectivity burst in Cohort 1 and check whether the maximum of
# :math:`\tilde{g}(t)` follows it. We place the burst at :math:`t = 0.50`, then at
# 0.25 and 0.75, because a profile that always peaks mid-scan would also match a
# central burst.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for the transient-burst simulation and basis-corrected saliency</summary>


def simulate_burst(center):
    """Return trajectories in which only Cohort 1 has a burst."""
    bump = np.exp(-0.5 * ((t_np - center) / 0.065) ** 2)
    trajs_b, y_burst = [], []
    for cls in (0, 1):
        for _ in range(24):
            Yb = rng.standard_normal((Q_T, M, M)) * 0.08
            Yb = 0.5 * (Yb + Yb.swapaxes(-1, -2))
            if cls == 1:
                Yb[:, 0, 1] += 1.30 * bump
                Yb[:, 1, 0] += 1.30 * bump
                Yb[:, 2, 3] -= 1.15 * bump
                Yb[:, 3, 2] -= 1.15 * bump
            trajs_b.append(spd.matrix_exp.apply(torch.tensor(Yb, dtype=dt)))
            y_burst.append(cls)
    return torch.stack(trajs_b), np.array(y_burst)


burst_rows = []
for center in (0.50, 0.25, 0.75):
    X_burst, y_burst = simulate_burst(center)
    fm_burst = spd.sym_to_upper(spd.matrix_log.apply(X_burst).mean(1)).numpy()
    ari_mean = cluster_ari(fm_burst, y_burst)
    runs = []
    for seed in SEEDS:
        z_b, y_f, W_enc = fit_matfae(X_burst, epochs=85, seed=seed)
        raw_g = np.linalg.norm(W_enc, axis=(1, 2))
        cohort_div = np.linalg.norm(
            y_f[y_burst == 1].mean(0) - y_f[y_burst == 0].mean(0), axis=1
        )
        # Weights outside the span of the features never reach the output
        feats = y_f.reshape(-1, y_f.shape[-1])
        _, sv, V_y = np.linalg.svd(feats, full_matrices=False)
        used_g = np.linalg.norm(W_enc @ V_y[sv > 1e-9 * sv[0]].T, axis=(1, 2))
        moved = np.argmax(used_g / B_env) != np.argmax(raw_g / B_env)
        ari = cluster_ari(z_b, y_burst)
        runs.append((ari, raw_g, raw_g / B_env, cohort_div, moved))
    burst_rows.append((center, ari_mean, runs))

######################################################################
# .. raw:: html
#
#    </details>

print(f"Spline envelope end/min: {B_env[0]:.2f} / {B_env.min():.2f}")
for center, ari_mean, runs in burst_rows:
    peaks = [t_np[np.argmax(run[2])] for run in runs]
    div_peaks = [t_np[np.argmax(run[3])] for run in runs]
    min_ari = min(run[0] for run in runs)
    n_moved = sum(run[4] for run in runs)
    print(
        f"Burst at {center:.2f}: min ARI {min_ari:.2f}, "
        f"frame-mean ARI {ari_mean:.2f}\n"
        f"  saliency peaks   {min(peaks):.3f}-{max(peaks):.3f}, "
        f"moved by unused weights: {n_moved}/{len(runs)}\n"
        f"  divergence peaks {min(div_peaks):.3f}-{max(div_peaks):.3f}"
    )
_, raw_g, corr_g, cohort_div, _ = burst_rows[0][2][0]
win = (0.40, 0.60)
figures.plot_temporal_saliency(t_np, B_env, raw_g, corr_g, cohort_div, win)
plt.show()

######################################################################
# **Figure 3.** Burst at :math:`t = 0.50`, seed 0. A: clamped cubic B-splines inflate
# the ends of the envelope (:math:`e(0) = e(1) = 1.00` vs. interior minimum
# :math:`0.65`, dashed grey). Dividing by :math:`e(t)` raises the interior
# relative to the ends, which look lower here because each curve is scaled to
# its own maximum. This burst is strong enough to dominate the raw profile too.
# B: the corrected profile :math:`\tilde{g}(t)` and the cohort divergence both
# peak inside the shaded :math:`[0.40, 0.60]` window, although no class labels
# enter the training. The saliency peak is much wider than the burst.
#
# Over ten seeds, the saliency peaks at 0.486–0.514 for a burst at 0.50, at
# 0.229 for a burst at 0.25, and at 0.771–0.800 for a burst at 0.75, so it
# follows the burst. All runs reach ``ARI = 1.00``, but so does the frame mean of
# the log-matrices: this burst is easy to cluster, and only the localization is
# of interest here.
#
# The norm also counts weights that cannot act. With :math:`m_1 = m_2 = 2`, the
# three heads of the second BiMap are rotated copies of one :math:`2 \times 2`
# tangent matrix, so the nine features have rank 3. Removing the weights on the
# other six directions leaves the peak in the same window in all 30 runs.
#
# 5. What the authors measured across simulations and 6 fMRI cohorts
# ------------------------------------------------------------------
#
# The paper evaluates the full model at a larger scale: 100 replications of
# each of 10 synthetic rungs with :math:`m = 48` Harvard-Oxford regions, and 6
# public resting-state fMRI cohorts with 30 s Ledoit–Wolf sliding windows. The
# cohorts use :math:`m = 100` Schaefer parcels, except ABIDE-I with 101
# Harvard-Oxford parcels. In unsupervised clustering, :cite:t:`singh2027matfae`
# report the best mean AMI on six rungs, a tie for the best on two (Table 1),
# and the best AMI on all six cohorts (Table 2). ``MatFAE-C``, the supervised
# variant, has the best mean 5-fold balanced accuracy on all six cohorts
# (Table 3). These folds are not stratified by site, so the authors read them
# as within-distribution results. We copy a selection of rows:
#
# .. list-table:: Reported clustering and fMRI classification results (selected from Tables 1 and 3 of :cite:t:`singh2027matfae`)
#    :header-rows: 1
#
#    * - Benchmark / Cohort
#      - Metric (chance)
#      - SPDNet / SPD-SRU
#      - PGA / STAGIN
#      - GeoAtt / BW-norm
#      - MatFAE / MatFAE-C
#    * - Rung A (temporal order)
#      - AMI (0.00)
#      - -0.000
#      - -0.000
#      - -0.001
#      - 1.000
#    * - Rung E (smoothness, ℓ=12 vs 2)
#      - AMI (0.00)
#      - 0.009
#      - 0.163
#      - 0.115
#      - 0.725
#    * - COBRE schizophrenia (n=144)
#      - Bal. Acc. (0.50)
#      - 0.541 ± 0.036
#      - 0.638 ± 0.036
#      - 0.604 ± 0.033
#      - 0.741 ± 0.047
#    * - CNP 4-diagnosis (n=257)
#      - Bal. Acc. (0.25)
#      - 0.245 ± 0.032
#      - 0.287 ± 0.028
#      - 0.338 ± 0.032
#      - 0.453 ± 0.048
#    * - ADHD-200 multi-site (n=138)
#      - Bal. Acc. (0.50)
#      - 0.519 ± 0.069
#      - 0.528 ± 0.042
#      - 0.571 ± 0.041
#      - 0.630 ± 0.072
#    * - ABIDE-I autism (n=846)
#      - Bal. Acc. (0.50)
#      - 0.495 ± 0.024
#      - 0.587 ± 0.030
#      - 0.525 ± 0.034
#      - 0.628 ± 0.063
#
# The table omits two baselines that also solve Rung A: TSRVF (AMI 0.998) and the
# autoencoder DC (0.989). Rung A alone therefore does not show an advantage of
# MatFAE.
#
# Three practical takeaways stand out from their ablation and neuroimaging
# analyses:
#
# - **Removing a module lowers the score (Table 7).** The paper ablates Rungs E,
#   G and J. On Rung E (*smoothness*), full
#   MatFAE reaches ``ARI = 0.808``; dropping multi-head ``BiMap`` (:math:`H \to 1`)
#   collapses ARI to ``0.031``, removing functional layers drops it to
#   ``0.021``, and omitting geodesic shrinkage (:math:`\alpha \to 1`) reduces
#   it to ``0.624``.
# - **Saliency overlaps the cohort divergence (Appendix G.6).** On
#   COBRE (:math:`n = 70` schizophrenia, :math:`n = 74` controls, :math:`q = 68`
#   windows), :math:`\tilde{g}(t)` peaks at window :math:`t = 35`. The authors
#   report the peak window :math:`[28, 41]`, which contains the maxima of two
#   cohort-divergence measures (:math:`t = 28` for the mean absolute Welch
#   statistic, :math:`t = 30` for the distance between cohort means). Restricting Log-Euclidean Fréchet pooling to that slice preserves
#   the Default-Mode / Salience / Frontoparietal hyperconnectivity pattern: the
#   60 strongest edges have :math:`|t_{\mathrm{Welch}}| \in [3.9, 5.1]` vs.
#   :math:`[4.0, 5.4]` across the full scan.
#   The stated rule, :math:`\lfloor 0.20\,T \rfloor = 13` windows centred on the
#   peak, would give :math:`[29, 41]`. The reported interval has 14 windows, and
#   the Welch maximum at :math:`t = 28` is its first one.
# - **Scaling bottleneck.** The matrix-to-vector module with its two multi-head
#   ``BiMap`` layers needs only :math:`H(m_1 m + m_2 m_1) + 1` parameters,
#   independent of sequence length. The second functional layer of the paper's
#   decoder, :math:`\boldsymbol{W}^{(2)}(t)`, scales as :math:`\mathcal{O}(K p_2^4)`, which
#   the authors name as the limit for finer parcellations (Appendix H).
#
# .. seealso::
#
#    - :ref:`tutorial-gevd-loewner` — single-GEVD AIRM geometry and Loewner
#      backpropagation (:cite:t:`congedo2026newlook`).
#    - :ref:`tutorial-imuon` — intrinsic spectral optimization on Riemannian
#      matrix manifolds (:cite:t:`li2026imuon`).
#    - :class:`~spd_learn.modules.BiMap` and :class:`~spd_learn.modules.ReEig` —
#      SPDNet building blocks (:cite:t:`huang2017riemannian`).
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
