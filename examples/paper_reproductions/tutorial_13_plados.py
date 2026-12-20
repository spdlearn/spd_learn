# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-plados:

PLADOS: Parameter-Free Decentralized Stiefel Landing Across Networks
====================================================================

Suppose :math:`n = 8` clinical EEG recording centers want to learn a shared
orthonormal spatial-filter subspace
:math:`\mathbf{X} \in \operatorname{St}(p, r) = \{\mathbf{X} \in \mathbb{R}^{p \times r} : \mathbf{X}^\top\mathbf{X} = \mathbf{I}_r\}`
(:class:`~spd_learn.modules.BiMap`) without sharing raw patient signals—exchanging
only matrix iterates with direct neighbors over a sparse communication graph
:math:`\mathbf{W}`:

.. math::

   \min_{\mathbf{X} \in \operatorname{St}(p, r)} \;
   f(\mathbf{X}) := \frac{1}{n}\sum_{i=1}^n f_i(\mathbf{X}) .

Decentralized optimization on :math:`\operatorname{St}(p, r)` faces an
immediate geometric conflict: **the Stiefel manifold is nonconvex, so the
neighbor average of orthonormal matrices leaves the manifold!** Retraction-based
methods such as DRSGD :cite:p:`chen2021drsgd` project every node back via polar
SVD or QR at every step, while classical penalty schemes require tuning
problem-dependent penalty weights.

Li and Hu introduce **PLADOS** (*Parameter-free Landing Algorithm for
Decentralized Optimization on the Stiefel Manifold*) :cite:p:`li2027plados`,
proving that a **universally fixed Landing coefficient**
:math:`\gamma = \tfrac{1}{3}` (:cite:t:`ablin2022landing`), one round of
doubly-stochastic gossip, and one projected local stochastic gradient step
simultaneously contract consensus and Stiefel errors *and* achieve **linear
multi-node speedup** under data heterogeneity—using pure :math:`\mathcal{O}(pr^2)`
matrix multiplications and zero per-step retractions.

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **Fifteenth International Conference on Learning Representations** (ICLR 2027)

   **Shu Li** :sup:`1`, **Jiang Hu** :sup:`2`

   | :sup:`1` Qiuzhen College, Tsinghua University
   | :sup:`2` Yau Mathematical Sciences Center, Tsinghua University

   `OpenReview (HwXLxgDn5l) <https://openreview.net/forum?id=HwXLxgDn5l>`__ ·
   `Preprint (arXiv 2610.07750) <https://arxiv.org/abs/2610.07750>`__ ·
   :func:`~spd_learn.functional.grassmann_distance` ·
   :func:`~spd_learn.functional.orthogonal_polar_factor` ·
   :class:`~spd_learn.modules.BiMap`

.. meta::
   :description: Work through Li and Hu's ICLR 2027 PLADOS paper in PyTorch with SPD Learn: parameter-free gamma=1/3 restricted secant contraction, retraction-free decentralized Stiefel learning, 1/n multi-node speedup, and non-IID heterogeneity plateaus.

.. dropdown:: Run the walkthrough on your computer

   In a fresh Jupyter kernel, run the downloaded notebook from its first cell.
   It installs the matching SPD Learn source and loads the plotting helpers.
   All computations run on CPU in a few seconds.

   To run the Python script from a checkout, install the dependencies with
   ``python -m pip install -e . matplotlib``. For a separate script download,
   place
   :download:`plados_tutorial_utils.py <../../../../../examples/paper_reproductions/plados_tutorial_utils.py>`
   and :download:`gevd_tutorial_utils.py <../../../../../examples/paper_reproductions/gevd_tutorial_utils.py>`
   alongside the script.

1. Why :math:`\gamma = 1/3` needs zero penalty tuning: orthogonal normal splitting
----------------------------------------------------------------------------------

For a node stack :math:`\mathbf{X} = (\mathbf{X}_1, \dots, \mathbf{X}_n)`, let
:math:`\widehat{\mathbf{X}} = \frac{1}{n}\sum_{i=1}^n \mathbf{X}_i` be the
network average, :math:`\bar{\mathbf{X}} = P_{\operatorname{St}}(\widehat{\mathbf{X}}) = \widehat{\mathbf{X}}(\widehat{\mathbf{X}}^\top\widehat{\mathbf{X}})^{-1/2}`
be its nearest polar Stiefel projection, and
:math:`d(\mathbf{X}) = \|\mathbf{X} - \mathbf{1} \otimes \bar{\mathbf{X}}\|_F`
measure total distance to the **consensus Stiefel manifold**
:math:`\mathcal{C} = \{\mathbf{1} \otimes \mathbf{Q} : \mathbf{Q} \in \operatorname{St}(p, r)\}`.

Why does combining the cubic Landing map
:math:`\phi_\gamma(\mathbf{X}_i) = \mathbf{X}_i - \gamma\,\mathbf{X}_i(\mathbf{X}_i^\top\mathbf{X}_i - \mathbf{I}_r)`
with a symmetric doubly-stochastic gossip matrix :math:`\mathbf{W}`
(:math:`\sigma_2(\mathbf{W}) = \|\mathbf{W} - \frac{1}{n}\mathbf{1}\mathbf{1}^\top\|_2 < 1`)
need no problem-dependent tuning? Lemma A.3 of :cite:t:`li2027plados` shows
that at any feasible consensus point :math:`\mathbf{1} \otimes \mathbf{Q} \in \mathcal{C}`,
the normal space splits **orthogonally**:

.. math::

   N_{\mathbf{1} \otimes \mathbf{Q}}\mathcal{C}
   = \underbrace{(\mathbf{1} \otimes N_{\mathbf{Q}}\operatorname{St})}_{\text{shared Stiefel normal error}}
     \;\oplus\;
     \underbrace{(\mathbf{1}^\perp \otimes \mathbb{R}^{p \times r})}_{\text{inter-node disagreement}} .

Linearizing the penalty-only operator
:math:`F_\gamma(\mathbf{X}) = (\mathbf{W} \otimes \mathbf{I}_p)\Phi_\gamma(\mathbf{X})`
at :math:`\mathbf{1} \otimes \mathbf{Q}` (Lemma A.4) reveals two completely
decoupled contractions:

- On the **consensus-normal fiber** :math:`\mathbf{1} \otimes \mathbf{Q}\mathbf{A}`
  (:math:`\mathbf{A} = \mathbf{A}^\top`), gossip fixes :math:`\mathbf{1}` while
  :math:`\mathrm{D}\phi_\gamma(\mathbf{Q})` multiplies by :math:`1 - 2\gamma`.
- On the **zero-average disagreement fiber**, :math:`\mathrm{D}\phi_\gamma(\mathbf{Q})`
  is nonexpansive and preserves zero mean, after which :math:`\mathbf{W}`
  contracts by :math:`\sigma_2(\mathbf{W})`.

Setting :math:`\gamma = \tfrac{1}{3}` fixes :math:`|1 - 2\gamma| = \tfrac{1}{3}`
universally—yielding a **Restricted Secant Inequality** (Lemma 3.1) and local
Q-linear contraction :math:`d(F(\mathbf{X})) \le \rho\,d(\mathbf{X})` for any
:math:`\rho > \rho_\star = \max\{\sigma_2(\mathbf{W}), \tfrac{1}{3}\}`
(Theorem 3.2), while keeping a wide nonlinear invariant tube!
"""

# sphinx_gallery_thumbnail_number = 1

import matplotlib.pyplot as plt
import numpy as np
import plados_tutorial_utils as figures
import torch

from gevd_tutorial_utils import enable_style

import spd_learn.functional as spd


enable_style()
dt = torch.float64


def polar_stiefel(mat):
    """Nearest Stiefel projection Y (Y^T Y)^{-1/2} via matrix_sqrt_inv."""
    _, inv_rt = spd.matrix_sqrt_inv.apply(mat.mT @ mat)
    return mat @ inv_rt


def metropolis_graph(adj):
    """Build symmetric doubly-stochastic Metropolis weights from adjacency."""
    deg = adj.sum(axis=1)
    n_v = len(adj)
    w_m = np.zeros((n_v, n_v))
    for i in range(n_v):
        for j in range(n_v):
            if i != j and adj[i, j] > 0:
                w_m[i, j] = 1.0 / (1.0 + max(deg[i], deg[j]))
        w_m[i, i] = 1.0 - w_m[i].sum()
    return torch.tensor(w_m, dtype=dt)


N_NODES, P_DIM, R_SUB = 8, 10, 4
W_comp = torch.full((N_NODES, N_NODES), 1.0 / N_NODES, dtype=dt)
adj_r = np.zeros((N_NODES, N_NODES))
for idx in range(N_NODES):
    adj_r[idx, (idx - 1) % N_NODES] = 1.0
    adj_r[idx, (idx + 1) % N_NODES] = 1.0
W_ring = metropolis_graph(adj_r)

adj_st = np.zeros((N_NODES, N_NODES))
adj_st[0, 1:] = adj_st[1:, 0] = 1.0
W_star = metropolis_graph(adj_st)

rng_g = np.random.default_rng(11)
u_sym = rng_g.uniform(size=(N_NODES, N_NODES))
u_sym = 0.5 * (u_sym + u_sym.T)
adj_er = ((u_sym < 0.65) & (np.eye(N_NODES) == 0)).astype(float)
W_er = metropolis_graph(adj_er)

s2_er = float(torch.linalg.matrix_norm(W_er - W_comp, ord=2).item())
s2_ring = float(torch.linalg.matrix_norm(W_ring - W_comp, ord=2).item())


def penalty_only_trace(w_mat, x_start, gamma=1.0 / 3.0, n_it=18):
    """Iterate F_gamma(X) = W Phi_gamma(X) and track distance d(X^t) to C."""
    xt = x_start.clone()
    i_r = torch.eye(xt.shape[-1], dtype=dt)
    dists = []
    for _ in range(n_it + 1):
        x_bar = polar_stiefel(xt.mean(0))
        dists.append(float(torch.linalg.norm(xt - x_bar.unsqueeze(0)).item()))
        yt = xt - gamma * (xt @ (xt.mT @ xt - i_r))
        xt = torch.einsum("ij,jpr->ipr", w_mat, yt)
    return np.array(dists)


torch.manual_seed(4)
Q_full = spd.orthogonal_polar_factor(torch.randn(P_DIM, P_DIM, dtype=dt))
Q_base = Q_full[:, :R_SUB]
X_pert = Q_base.unsqueeze(0).repeat(N_NODES, 1, 1)
X_pert = X_pert + 0.08 * torch.randn(N_NODES, P_DIM, R_SUB, dtype=dt)

d_comp = penalty_only_trace(W_comp, X_pert)
d_er = penalty_only_trace(W_er, X_pert)
d_ring = penalty_only_trace(W_ring, X_pert)

rate_c = (d_comp[-1] / d_comp[-5]) ** 0.25
rate_e = (d_er[-1] / d_er[-5]) ** 0.25
rate_r = (d_ring[-1] / d_ring[-5]) ** 0.25
assert abs(rate_c - 1.0 / 3.0) < 0.005 and abs(rate_e - s2_er) < 0.005
assert abs(rate_r - s2_ring) < 0.005
print(
    f"Measured vs theory ρ* = max(σ₂(W), 1/3):\n"
    f"  Complete: {rate_c:.4f} vs 0.3333 | "
    f"ER: {rate_e:.4f} vs {s2_er:.4f} | "
    f"Ring: {rate_r:.4f} vs {s2_ring:.4f}"
)
figures.plot_penalty_contraction(
    np.arange(len(d_comp)), d_comp, d_er, d_ring, s2_er, s2_ring
)
plt.show()

######################################################################
# **Figure 1.** Under the parameter-free penalty-only operator
# :math:`F(\mathbf{X}) = \mathbf{W}\Phi_{1/3}(\mathbf{X})`, total distance
# :math:`d(\mathbf{X}^t)` to the consensus Stiefel manifold contracts strictly
# Q-linearly at :math:`\rho_\star = \max\{\sigma_2(\mathbf{W}), 1/3\}`:
# Complete networks (:math:`\sigma_2 = 0`) hit the Landing factor ``0.3333``,
# while sparser Erdős–Rényi and Ring networks contract at their exact spectral
# factor :math:`\sigma_2(\mathbf{W})`.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for the interactive RSI contraction explorer across (W, γ)</summary>

slider_configs = [
    ("Complete · γ = 0.12", W_comp, 0.12),
    ("Complete · γ = 1/3 (PLADOS)", W_comp, 1.0 / 3.0),
    ("ER(0.65) · γ = 1/3 (PLADOS)", W_er, 1.0 / 3.0),
    ("8-node Ring · γ = 1/3 (PLADOS)", W_ring, 1.0 / 3.0),
    ("Star · γ = 1/3 (PLADOS)", W_star, 1.0 / 3.0),
    ("8-node Ring · γ = 0.82 (over-damped)", W_ring, 0.82),
]
explorer_frames = []
for lbl, wm, gm_v in slider_configs:
    s2_v = float(torch.linalg.matrix_norm(wm - W_comp, ord=2).item())
    nf_v = abs(1.0 - 2.0 * gm_v)
    rs_v = max(s2_v, nf_v)
    tr_d = penalty_only_trace(wm, X_pert, gamma=gm_v, n_it=18)
    emp_r = float((tr_d[-1] / tr_d[-5]) ** 0.25)
    th_d = tr_d[0] * (rs_v ** np.arange(len(tr_d), dtype=float))
    is_norm = nf_v >= s2_v - 1e-6
    dom = "Normal Landing |1 − 2γ|" if is_norm else "Graph gossip σ₂(W)"
    explorer_frames.append(
        dict(
            label=lbl,
            sigma2=s2_v,
            norm_factor=nf_v,
            rho_star=rs_v,
            emp_rate=emp_r,
            bottleneck=dom,
            log_emp=np.round(np.log10(np.maximum(tr_d, 1e-12)), 3).tolist(),
            log_th=np.round(np.log10(np.maximum(th_d, 1e-12)), 3).tolist(),
        )
    )

######################################################################
# .. raw:: html
#
#    </details>

figures.plados_contraction_explorer(explorer_frames)

######################################################################
# 2. Algorithm 1 in seven lines: matching retraction-based DRSGD without SVDs
# ---------------------------------------------------------------------------
#
# Write :math:`P_{\mathbf{X}}(\mathbf{U}) = \mathbf{U} - \mathbf{X}\operatorname{sym}(\mathbf{X}^\top\mathbf{U})`
# with :math:`\operatorname{sym}(\mathbf{A}) = \tfrac{1}{2}(\mathbf{A} + \mathbf{A}^\top)`.
# At iteration :math:`k`, each node :math:`i` evaluates its local mini-batch
# Euclidean gradient :math:`\widehat{\nabla}f_i(\mathbf{X}_{i,k})`, projects it
# via :math:`\mathbf{S}_{i,k} = P_{\mathbf{X}_{i,k}}\widehat{\nabla}f_i(\mathbf{X}_{i,k})`,
# applies :math:`\phi_{1/3}` locally, and exchanges :math:`\mathbf{Y}_{i,k}` in
# a **single communication round** (Algorithm 1 of :cite:t:`li2027plados`):
#
# .. math::
#
#    \mathbf{Y}_{i,k} = \mathbf{X}_{i,k}
#      - \frac{1}{3}\mathbf{X}_{i,k}\bigl(\mathbf{X}_{i,k}^\top\mathbf{X}_{i,k} - \mathbf{I}_r\bigr),
#    \qquad
#    \mathbf{X}_{i,k+1} = \sum_{j=1}^n w_{ij}\mathbf{Y}_{j,k}
#      - \alpha_k\mathbf{S}_{i,k} .
#
# Notice that **no polar decomposition, QR factorization, or eigendecomposition
# ever runs inside the training loop**—only :math:`\mathcal{O}(pr^2)` matrix
# products! Yet Lemma 3.3 proves that normal-fiber perturbations vanish to first
# order through :math:`P_{\operatorname{St}}`:
# :math:`P_{\operatorname{St}}(\widehat{\mathbf{X}} + \boldsymbol{\Delta}) - \bar{\mathbf{X}} = \mathcal{L}_{\widehat{\mathbf{X}}}[P_{\bar{\mathbf{X}}}\boldsymbol{\Delta}] + \mathcal{O}(\|P_{\bar{\mathbf{X}}}\boldsymbol{\Delta}\|_F\|\boldsymbol{\Delta}\|_F)`,
# while Lemma 3.5 bounds the tangent perturbation of the network-averaged
# Landing step to fourth order:
# :math:`\|P_{\bar{\mathbf{X}}_k}\widehat{\mathbf{F}}_k\|_F^2 \le \frac{C_a}{n^2}d(\mathbf{X}_k)^4`.
#
# Let us test PLADOS against retraction-based **DRSGD** :cite:p:`chen2021drsgd`
# and across all four communication topologies (Complete, Erdős–Rényi, Ring,
# Star) on decentralized principal-subspace estimation
# :math:`f_i(\mathbf{X}) = -\frac{1}{2}\operatorname{tr}(\mathbf{X}^\top\widehat{\mathbf{C}}_i\mathbf{X})`,
# measuring subspace error with
# :func:`~spd_learn.functional.grassmann_distance`.


def plados_step(x_nodes, grad_euc, w_mat, alpha):
    """One decentralized retraction-free PLADOS update (gamma = 1/3)."""
    xt_g = x_nodes.mT @ grad_euc
    s_proj = grad_euc - x_nodes @ (0.5 * (xt_g + xt_g.mT))
    i_r = torch.eye(x_nodes.shape[-1], dtype=x_nodes.dtype)
    y_land = x_nodes - (1.0 / 3.0) * (x_nodes @ (x_nodes.mT @ x_nodes - i_r))
    return torch.einsum("ij,jpr->ipr", w_mat, y_land) - alpha * s_proj


######################################################################
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for comparing PLADOS vs. DRSGD and 4 network topologies</summary>

torch.manual_seed(21)
P_S, R_S = 10, 3
U_true = spd.orthogonal_polar_factor(torch.randn(P_S, P_S, dtype=dt))
eig_pop = torch.tensor(
    [3.0, 2.2, 1.6, 0.45, 0.35, 0.28, 0.22, 0.18, 0.14, 0.10], dtype=dt
)
C_pop = (U_true * eig_pop) @ U_true.mT
L_pop = torch.linalg.cholesky(C_pop)
X_opt = U_true[:, :R_S]
Q_init = spd.orthogonal_polar_factor(torch.randn(P_S, P_S, dtype=dt))
X0_shared = Q_init[:, :R_S]


def run_stochastic_pca(w_mat, use_retraction=False, n_steps=200, alpha0=0.22):
    gen = torch.Generator().manual_seed(77)
    xt = X0_shared.unsqueeze(0).repeat(N_NODES, 1, 1)
    errs = []
    for k in range(n_steps):
        xb = polar_stiefel(xt.mean(0))
        errs.append(float(spd.grassmann_distance(xb, X_opt).item()))
        eps_mb = torch.randn((N_NODES, 16, P_S), generator=gen, dtype=dt)
        z_mb = eps_mb @ L_pop.mT
        g_mb = -((z_mb.mT @ z_mb) / 16.0) @ xt
        ak = alpha0 / np.sqrt(k + 1.0)
        if not use_retraction:
            xt = plados_step(xt, g_mb, w_mat, ak)
        else:
            xt_g = xt.mT @ g_mb
            s_mb = g_mb - xt @ (0.5 * (xt_g + xt_g.mT))
            mix = torch.einsum("ij,jpr->ipr", w_mat, xt) - ak * s_mb
            xt = torch.stack([polar_stiefel(mix[i]) for i in range(N_NODES)])
    return np.array(errs)


e_plados = run_stochastic_pca(W_ring, use_retraction=False)
e_drsgd = run_stochastic_pca(W_ring, use_retraction=True)
topo_curves = [
    ("Complete", run_stochastic_pca(W_comp)),
    ("ER(0.65)", run_stochastic_pca(W_er)),
    ("8-node Ring", e_plados),
    ("Star", run_stochastic_pca(W_star)),
]
rel_gap = abs(e_plados[-1] - e_drsgd[-1]) / e_drsgd[-1]
assert rel_gap < 0.05 and max(c[-1] for _, c in topo_curves) < 0.08

######################################################################
# .. raw:: html
#
#    </details>

print(
    f"Final Ring Grassmann err — PLADOS: {e_plados[-1]:.4f} vs "
    f"DRSGD: {e_drsgd[-1]:.4f} (gap {100.0 * rel_gap:.2f}%)\n"
    f"Topology spread (Complete..Star): "
    f"{min(c[-1] for _, c in topo_curves):.4f} .. "
    f"{max(c[-1] for _, c in topo_curves):.4f}"
)
figures.plot_drsgd_and_topologies(
    np.arange(len(e_plados)), e_plados, e_drsgd, topo_curves
)
plt.show()

######################################################################
# **Figure 2.** Left: On the 8-node Ring with identical mini-batch streams and
# diminishing stepsize :math:`\alpha_k = \alpha_0 / \sqrt{k + 1}`,
# retraction-free **PLADOS** tracks retraction-based **DRSGD** almost
# indistinguishably while avoiding :math:`n` polar SVDs at every iteration.
# Right: Reproducing Figure 2c–d of :cite:t:`li2027plados`, trajectories across
# Complete, Erdős–Rényi, Ring, and Star graphs collapse onto a single curve.
#
# 3. Linear multi-node speedup and non-IID heterogeneity plateaus
# ---------------------------------------------------------------
#
# Theorem 3.6 and Corollary 3.8 of :cite:t:`li2027plados` establish the unified
# decentralized stochastic convergence rate across :math:`n` nodes with local
# batch size :math:`b`, gradient variance :math:`\sigma^2`, and cross-node
# gradient heterogeneity :math:`\xi^2`:
#
# .. math::
#
#    \frac{1}{K}\sum_{k < K}\mathbb{E}\|\operatorname{grad} f(\bar{\mathbf{X}}_k)\|_F^2
#    = \mathcal{O}\!\left(
#      \frac{\sigma}{\sqrt{nbK}}
#      + \frac{(n\xi^2)^{1/3}}{K^{2/3}}
#      + \frac{n^2}{K}
#    \right) .
#
# Two directly testable predictions follow from that bound:
#
# 1. **Linear multi-node variance reduction.** Because independent local
#    mini-batches average down stochastic noise to :math:`\sigma^2 / (nb)`,
#    fixing a constant stepsize :math:`\alpha` shrinks the steady-state
#    squared subspace error :math:`\mathbb{E}[d_{\mathrm{Gr}}^2]`
#    proportionally to :math:`1 / n` as we scale from :math:`n = 1` to
#    :math:`n = 16` nodes!
# 2. **Constant-step heterogeneity residual** :math:`\mathcal{O}(n\alpha^2\xi^2)`
#    **(Appendix D.4).** Partitioning a fixed global sample pool across
#    :math:`n = 8` Ring nodes with retained block-skew fraction
#    :math:`\rho_{\mathrm{het}} \in \{0.0, 0.6, 1.0\}` keeps the global
#    empirical objective :math:`\frac{1}{n}\sum_i \mathbf{C}_i = \mathbf{C}_{\mathrm{glob}}`
#    *identical*, while exact local gradients (:math:`\sigma = 0`) at constant
#    :math:`\alpha` settle onto nonzero plateaus ordered strictly by
#    :math:`\rho_{\mathrm{het}}`.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for testing 1/n multi-node variance scaling and non-IID plateaus</summary>


def ring_or_avg(n_v):
    if n_v <= 2:
        return torch.full((n_v, n_v), 1.0 / n_v, dtype=dt)
    adj_n = np.zeros((n_v, n_v))
    for i in range(n_v):
        adj_n[i, (i - 1) % n_v] = adj_n[i, (i + 1) % n_v] = 1.0
    return metropolis_graph(adj_n)


node_counts = [1, 2, 4, 8, 16]
mse_by_n = []
for n_cur in node_counts:
    w_n = ring_or_avg(n_cur)
    gen_n = torch.Generator().manual_seed(300 + n_cur)
    xt = X_opt.unsqueeze(0).repeat(n_cur, 1, 1)
    tail_sq = []
    for k in range(220):
        eps_b = torch.randn((n_cur, 8, P_S), generator=gen_n, dtype=dt)
        z_b = eps_b @ L_pop.mT
        g_b = -((z_b.mT @ z_b) / 8.0) @ xt
        xt = plados_step(xt, g_b, w_n, alpha=0.045)
        if k >= 80:
            xb = polar_stiefel(xt.mean(0))
            d_gr = float(spd.grassmann_distance(xb, X_opt).item())
            tail_sq.append(d_gr**2)
    mse_by_n.append(float(np.mean(tail_sq)))

speedup_16 = mse_by_n[0] / mse_by_n[-1]
assert 12.0 < speedup_16 < 21.0

# Non-IID block-skew partitioning (Hsieh et al. / Appendix D.4) on 8-node Ring
gen_h = torch.Generator().manual_seed(55)
blocks = []
for i in range(N_NODES):
    ev_i = eig_pop.clone()
    ev_i[i % P_S] *= 5.0
    l_i = torch.linalg.cholesky((U_true * ev_i) @ U_true.mT)
    blocks.append(torch.randn((80, P_S), generator=gen_h, dtype=dt) @ l_i.mT)
pool_all = torch.cat(blocks, dim=0)
C_glob = (pool_all.mT @ pool_all) / len(pool_all)

het_curves = {}
for rho_h in (0.0, 0.6, 1.0):
    n_keep = int(80 * rho_h)
    rem = torch.cat([b[n_keep:] for b in blocks], dim=0)
    gen_p = torch.Generator().manual_seed(9)
    rem = rem[torch.randperm(len(rem), generator=gen_p)]
    n_sh = 80 - n_keep
    c_nodes = []
    for i in range(N_NODES):
        sh_i = rem[i * n_sh : (i + 1) * n_sh]
        part = torch.cat([blocks[i][:n_keep], sh_i], dim=0)
        c_nodes.append((part.mT @ part) / 80.0)
    c_stack = torch.stack(c_nodes)
    assert float(torch.linalg.matrix_norm(c_stack.mean(0) - C_glob)) < 1e-13

    xt = X0_shared.unsqueeze(0).repeat(N_NODES, 1, 1)
    g_hist = []
    for _ in range(520):
        xb = polar_stiefel(xt.mean(0))
        gf = -(C_glob @ xb)
        rgf = gf - xb @ (0.5 * (xb.mT @ gf + gf.mT @ xb))
        g_hist.append(float(torch.linalg.matrix_norm(rgf).item()))
        xt = plados_step(xt, -(c_stack @ xt), W_ring, alpha=0.05)
    het_curves[rho_h] = np.array(g_hist)

assert het_curves[0.0][-1] < het_curves[0.6][-1] < het_curves[1.0][-1]

######################################################################
# .. raw:: html
#
#    </details>

print(
    f"1 -> 16 nodes variance reduction: {speedup_16:.1f}x (ideal = 16.0x)\n"
    f"Non-IID grad plateaus (ρ=0 / 0.6 / 1.0): "
    f"{het_curves[0.0][-1]:.2e} / {het_curves[0.6][-1]:.2e} / "
    f"{het_curves[1.0][-1]:.2e}"
)
figures.plot_speedup_and_heterogeneity(
    node_counts, mse_by_n, np.arange(520), het_curves
)
plt.show()

######################################################################
# **Figure 3.** Left: Scaling from :math:`n = 1` to :math:`n = 16` nodes cuts
# steady-state squared Grassmann error by ``~16×``, matching the ideal
# :math:`1 / n` linear variance-reduction slope. Right: Under identical global
# covariance :math:`\mathbf{C}_{\mathrm{glob}}` and constant stepsize
# (:math:`\sigma = 0`), IID nodes (:math:`\rho_{\mathrm{het}} = 0`) continue
# decaying while skewed local partitions (:math:`\rho_{\mathrm{het}} = 0.6, 1.0`)
# plateau at the :math:`\mathcal{O}(n\alpha^2\xi^2)` neighborhood predicted by
# Appendix D.4.
#
# 4. What the authors measured on 60k MNIST PCA and Matrix Completion
# -------------------------------------------------------------------
#
# Across multi-core MPI scalability and robustness benchmarks—**Synthetic PCA**
# (:math:`p = 100, r = 5, M = 60{,}000`), **60,000-image MNIST PCA**
# (:math:`p = 784, r = 5` across :math:`n \in \{8, 16, 32\}` Ring MPI workers),
# **label-skewed MNIST heterogeneity** (:math:`\rho \in [0, 1]`, 15,000 updates),
# and **Decentralized Low-Rank Matrix Completion** (:math:`p = 100, m = 12{,}000, r = 5`,
# 20% observed entries)—Li and Hu report:
#
# .. list-table:: Summary of decentralized Stiefel benchmarks (:cite:t:`li2027plados`)
#    :header-rows: 1
#
#    * - Experiment & Dimension
#      - Network & Nodes
#      - Landing Param
#      - Per-Step Retraction
#      - Key Measured Finding
#    * - Synthetic PCA (p=10, r=5)
#      - ER / Star / Complete (n=8)
#      - γ = 1/3 (fixed)
#      - None (GEMM only)
#      - Faster wall-clock than DRSGD; overlapping curves across 5 graphs
#    * - MNIST PCA (p=784, M=60k)
#      - MPI Ring (n = 8, 16, 32)
#      - γ = 1/3 (fixed)
#      - None (GEMM only)
#      - Near-linear wall-clock speedup (:math:`d_s \le 0.01`)
#    * - Matrix Completion (100×12k)
#      - MPI Ring (n = 8, 16, 32)
#      - γ = 1/3 (fixed)
#      - None (GEMM only)
#      - Near-linear speedup to :math:`\|\operatorname{grad} f(\bar{\mathbf{X}})\|_F \le 10^{-3}`
#    * - Non-IID MNIST PCA (p=784)
#      - 8-node Ring (ρ ∈ [0, 1])
#      - γ = 1/3 (fixed)
#      - None (GEMM only)
#      - Exact :math:`\mathcal{O}(n\alpha^2\xi^2)` plateau ordering across 6 skew levels
#
# For federated and multi-site neuroimaging pipelines in ``spd_learn``, PLADOS
# offers a direct recipe: every hospital or edge device can update its local
# orthonormal :class:`~spd_learn.modules.BiMap` spatial filter via
# ``plados_step`` with fixed :math:`\gamma = 1/3`—no central server, no penalty
# hyperparameter sweep, and no per-round SVD/QR factorizations.
#
# .. seealso::
#
#    - :ref:`tutorial-imuon` — intrinsic spectral optimization on Riemannian
#      matrix manifolds (:func:`~spd_learn.functional.orthogonal_polar_factor`).
#    - :func:`~spd_learn.functional.grassmann_distance` — subspace distance
#      between orthonormal bases.
#    - :class:`~spd_learn.modules.BiMap` — Stiefel-parametrized bilinear spatial
#      projections on SPD covariance matrices.
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
