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
neighbor average of orthonormal matrices generally leaves the manifold!**
Retraction-based methods such as DRSGD :cite:p:`chen2021drsgd` map every node
back with a retraction (e.g. polar or QR) at every step, while classical penalty
schemes require tuning problem-dependent penalty weights. Landing methods
:cite:p:`ablin2022landing` replace the retraction by a correction that pulls the
iterates toward the manifold.

Li and Hu introduce **PLADOS** (*Parameter-free Landing Algorithm for
Decentralized Optimization on the Stiefel Manifold*) :cite:p:`li2027plados`,
combining a **universally fixed Landing coefficient**
:math:`\gamma = \tfrac{1}{3}`, one round of doubly-stochastic gossip, and one
projected local stochastic gradient step. They prove that the penalty-only part
(gossip and Landing) locally contracts consensus and Stiefel errors, *and* that
the full method achieves **linear multi-node speedup** under data heterogeneity.
The Landing correction costs :math:`\mathcal{O}(pr^2)` in matrix
multiplications, with zero per-step retractions.

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **Fifteenth International Conference on Learning Representations** (ICLR 2027)

   **Shu Li** :sup:`1`, **Jiang Hu** :sup:`2`

   | :sup:`1` Qiuzhen College, Tsinghua University
   | :sup:`2` Yau Mathematical Sciences Center, Tsinghua University

   `OpenReview (HwXLxgDn5l) <https://openreview.net/forum?id=HwXLxgDn5l>`__ ·
   `Preprint (arXiv 2610.07750) <https://arxiv.org/abs/2610.07750>`__ ·
   :func:`~spd_learn.functional.stiefel_landing` ·
   :func:`~spd_learn.functional.stiefel_tangent_projection` ·
   :class:`~spd_learn.modules.BiMap`

.. meta::
   :description: Work through Li and Hu's ICLR 2027 PLADOS paper in PyTorch with SPD Learn: parameter-free gamma=1/3 restricted secant contraction, retraction-free decentralized Stiefel learning, and small synthetic experiments on multi-node noise averaging and non-IID heterogeneity plateaus.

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
be its nearest polar Stiefel projection (for :math:`\widehat{\mathbf{X}}` of full
column rank), and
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
Q-linear contraction (Theorem 3.2): for any :math:`\rho \in (\rho_\star, 1)` with
:math:`\rho_\star = \max\{\sigma_2(\mathbf{W}), \tfrac{1}{3}\}`, there is a radius
:math:`R > 0` such that :math:`d(F(\mathbf{X})) \le \rho\,d(\mathbf{X})` whenever
:math:`d(\mathbf{X}) \le R`. The factor :math:`\rho_\star` itself belongs to the
linearization; it is not a bound at finite distance.
"""

# sphinx_gallery_thumbnail_number = 1

import matplotlib.pyplot as plt
import numpy as np
import plados_tutorial_utils as figures
import torch

from gevd_tutorial_utils import enable_style

import spd_learn.functional as spd

from spd_learn.init import stiefel_


enable_style()
torch.set_default_dtype(torch.float64)


def polar_stiefel(mat):
    """Nearest Stiefel projection Y (Y^T Y)^{-1/2}.

    A rank-deficient Y has no unique projection: refused. Y^T Y squares the
    singular values, so values below 1e-5 already count as zero.
    """
    if torch.linalg.matrix_rank(mat, atol=1e-5) < mat.shape[1]:
        raise ValueError("mat must have full column rank")
    return spd.orthogonal_polar_factor(mat)


def metropolis_graph(adj):
    """Build symmetric doubly-stochastic Metropolis weights from adjacency.

    Linked nodes i and j get 1 / (1 + max(d_i, d_j)), where d is the degree.
    """
    degree = adj.sum(axis=1)
    weights = adj / (1.0 + np.maximum.outer(degree, degree))
    return torch.tensor(weights + np.diag(1.0 - weights.sum(axis=1)))


def ring_graph(n_nodes):
    """Metropolis weights of a ring (plain averaging for one or two nodes)."""
    links = np.roll(np.eye(n_nodes, dtype=bool), 1, axis=1)
    return metropolis_graph(links | links.T)


N_NODES, P_DIM, R_SUB = 8, 10, 4
W_comp = torch.full((N_NODES, N_NODES), 1.0 / N_NODES)
W_ring = ring_graph(N_NODES)

adj_st = np.zeros((N_NODES, N_NODES))
adj_st[0, 1:] = adj_st[1:, 0] = 1.0
W_star = metropolis_graph(adj_st)

rng_g = np.random.default_rng(11)
# one uniform draw per undirected edge
links = np.triu(rng_g.uniform(size=(N_NODES, N_NODES)) < 0.65, 1)
W_er = metropolis_graph(links | links.T)
for gossip_matrix in (W_ring, W_star, W_er):
    assert torch.allclose(gossip_matrix, gossip_matrix.mT)
    assert torch.allclose(gossip_matrix.sum(1), torch.ones(N_NODES))

sigma_2_er = torch.linalg.matrix_norm(W_er - W_comp, ord=2).item()
sigma_2_ring = torch.linalg.matrix_norm(W_ring - W_comp, ord=2).item()


def penalty_only_trace(gossip_matrix, x_nodes, gamma=1.0 / 3.0, n_it=18):
    """Distances d(X^t) under F_gamma(X) = W Phi_gamma(X), and tail rate."""
    distances = []
    for _ in range(n_it + 1):
        mean_basis = polar_stiefel(x_nodes.mean(0))
        distances.append(torch.linalg.norm(x_nodes - mean_basis).item())
        landed_nodes = spd.stiefel_landing(x_nodes, gamma)
        x_nodes = torch.einsum("ij,jpr->ipr", gossip_matrix, landed_nodes)
    tail_rate = (distances[-1] / distances[-5]) ** 0.25
    return np.array(distances), tail_rate


torch.manual_seed(4)
Q_base = stiefel_(torch.empty(P_DIM, P_DIM))[:, :R_SUB]
X_pert = Q_base + 0.08 * torch.randn(N_NODES, P_DIM, R_SUB)

d_comp, rate_comp = penalty_only_trace(W_comp, X_pert)
d_er, rate_er = penalty_only_trace(W_er, X_pert)
d_ring, rate_ring = penalty_only_trace(W_ring, X_pert)
assert abs(rate_comp - 1 / 3) < 0.005 and abs(rate_er - sigma_2_er) < 0.005
assert abs(rate_ring - sigma_2_ring) < 0.005
print(
    f"Measured tail rate vs linearized ρ* = max(σ₂(W), 1/3):\n"
    f"  Complete: {rate_comp:.4f} vs 0.3333 | "
    f"ER: {rate_er:.4f} vs {sigma_2_er:.4f}\n"
    f"  Ring: {rate_ring:.4f} vs {sigma_2_ring:.4f}"
)
figures.plot_penalty_contraction(
    np.arange(len(d_comp)), d_comp, d_er, d_ring, sigma_2_er, sigma_2_ring
)
plt.show()

######################################################################
# **Figure 1.** Under the parameter-free penalty-only operator
# :math:`F(\mathbf{X}) = \mathbf{W}\Phi_{1/3}(\mathbf{X})`, total distance
# :math:`d(\mathbf{X}^t)` to the consensus Stiefel manifold (markers) contracts
# at a tail rate that matches the linearized factor
# :math:`\rho_\star = \max\{\sigma_2(\mathbf{W}), 1/3\}` (dashed:
# :math:`\rho_\star^t d(\mathbf{X}^0)`). The Complete network
# (:math:`\sigma_2 = 0`) is limited by the Landing factor ``0.3333``, the sparser
# Erdős–Rényi and Ring networks by their spectral factor
# :math:`\sigma_2(\mathbf{W})`.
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
    ("8-node Ring · γ = 0.82 (overshoots)", W_ring, 0.82),
]
explorer_frames = []
for label, gossip_matrix, gamma in slider_configs:
    sigma_2 = torch.linalg.matrix_norm(gossip_matrix - W_comp, ord=2).item()
    normal_factor = abs(1.0 - 2.0 * gamma)
    rho_star = max(sigma_2, normal_factor)
    measured, tail_rate = penalty_only_trace(gossip_matrix, X_pert, gamma)
    linearized = measured[0] * rho_star ** np.arange(len(measured))
    bottleneck = "Graph gossip σ₂(W)"
    if normal_factor > sigma_2:
        bottleneck = "Normal Landing |1 − 2γ|"
    explorer_frames.append(
        dict(
            label=label,
            sigma2=sigma_2,
            norm_factor=normal_factor,
            rho_star=rho_star,
            emp_rate=tail_rate,
            bottleneck=bottleneck,
            log_emp=np.log10(measured).round(3).tolist(),
            log_th=np.log10(linearized).round(3).tolist(),
        )
    )

######################################################################
# .. raw:: html
#
#    </details>

figures.plados_contraction_explorer(explorer_frames)

######################################################################
# 2. Algorithm 1 in six lines, next to retraction-based DRSGD
# -----------------------------------------------------------
#
# Write :math:`P_{\mathbf{X}}(\mathbf{U}) = \mathbf{U} - \mathbf{X}\operatorname{sym}(\mathbf{X}^\top\mathbf{U})`
# with :math:`\operatorname{sym}(\mathbf{A}) = \tfrac{1}{2}(\mathbf{A} + \mathbf{A}^\top)`.
# When :math:`\mathbf{X}` has orthonormal columns, this is the projection onto the
# tangent space. PLADOS uses the same formula at its iterates, although they can
# leave the manifold.
# At iteration :math:`k`, each node :math:`i` evaluates its local mini-batch
# Euclidean gradient :math:`\widehat{\nabla}f_i(\mathbf{X}_{i,k})`, projects it
# via :math:`\mathbf{S}_{i,k} = P_{\mathbf{X}_{i,k}}\widehat{\nabla}f_i(\mathbf{X}_{i,k})`
# (:func:`~spd_learn.functional.stiefel_tangent_projection`), applies
# :math:`\phi_{1/3}` locally (:func:`~spd_learn.functional.stiefel_landing`), and
# exchanges :math:`\mathbf{Y}_{i,k}` in a **single communication round**
# (Algorithm 1 of :cite:t:`li2027plados`):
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
# is needed by the update**—only matrix products! (The loops below do call
# ``polar_stiefel``, but only to *measure* the error of
# :math:`\bar{\mathbf{X}}_k`.) Yet Lemma 3.3 proves that, when the singular values
# of :math:`\widehat{\mathbf{X}}` stay in a compact interval of
# :math:`(0, \infty)`, small normal-fiber perturbations vanish to first
# order through :math:`P_{\operatorname{St}}`:
# :math:`P_{\operatorname{St}}(\widehat{\mathbf{X}} + \boldsymbol{\Delta}) - \bar{\mathbf{X}} = \mathcal{L}_{\widehat{\mathbf{X}}}[P_{\bar{\mathbf{X}}}\boldsymbol{\Delta}] + \mathcal{O}(\|P_{\bar{\mathbf{X}}}\boldsymbol{\Delta}\|_F\|\boldsymbol{\Delta}\|_F)`,
# while Lemma 3.5 bounds the tangent part of the network-averaged Landing step
# :math:`\widehat{\mathbf{F}}_k = \frac{1}{n}\sum_i \phi_{1/3}(\mathbf{X}_{i,k}) - \widehat{\mathbf{X}}_k`
# inside the tube :math:`d(\mathbf{X}_k) \le R`:
# :math:`\|P_{\bar{\mathbf{X}}_k}\widehat{\mathbf{F}}_k\|_F^2 \le \frac{C_a}{n^2}d(\mathbf{X}_k)^4`.
#
# Let us run PLADOS next to retraction-based **DRSGD** :cite:p:`chen2021drsgd`
# (one gossip round, unit consensus step, polar retraction, as in Appendix D.1)
# and across four communication topologies (Complete, Erdős–Rényi, Ring,
# Star) on decentralized principal-subspace estimation
# :math:`f_i(\mathbf{X}) = -\frac{1}{2}\operatorname{tr}(\mathbf{X}^\top\widehat{\mathbf{C}}_i\mathbf{X})`,
# measuring subspace error with
# :func:`~spd_learn.functional.grassmann_distance`.
#
# This is a small synthetic adaptation of the paper's Figure 2, not a
# reproduction. The paper uses :math:`r = 5`, 1,000 fixed samples per node,
# batches of 100 and 60,000 updates; we use :math:`r = 3`, fresh Gaussian batches
# of 16 and 200 updates, and repeat every run over ten seeds (random start and
# batches; the population covariance is fixed).


def plados_step(x_nodes, gradient, gossip_matrix, alpha):
    """One decentralized retraction-free PLADOS update (gamma = 1/3)."""
    tangent_gradient = spd.stiefel_tangent_projection(x_nodes, gradient)
    landed_nodes = spd.stiefel_landing(x_nodes, 1.0 / 3.0)
    averaged = torch.einsum("ij,j...->i...", gossip_matrix, landed_nodes)
    return averaged - alpha * tangent_gradient


######################################################################
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for comparing PLADOS vs. DRSGD and 4 network topologies</summary>

torch.manual_seed(21)
P_S, R_S = 10, 3
U_true = stiefel_(torch.empty(P_S, P_S))
eig_pop = torch.tensor(
    [3.0, 2.2, 1.6, 0.45, 0.35, 0.28, 0.22, 0.18, 0.14, 0.10],
)
C_pop = (U_true * eig_pop) @ U_true.mT
L_pop = torch.linalg.cholesky(C_pop)
X_opt = U_true[:, :R_S]
SEEDS = range(10)


def shared_start(gen):
    """Random Stiefel starting point, the same on every node."""
    return stiefel_(torch.empty(P_S, R_S), gen).repeat(N_NODES, 1, 1)


def run_stochastic_pca(seed, gossip_matrix, use_retraction, n_steps=200):
    """Subspace error of the network average, and node distance d(X)."""
    gen = torch.Generator().manual_seed(seed)
    x_nodes = shared_start(gen)
    errors, distances = [], []
    for k in range(n_steps + 1):
        mean_basis = polar_stiefel(x_nodes.mean(0))
        errors.append(spd.grassmann_distance(mean_basis, X_opt).item())
        distances.append(torch.linalg.norm(x_nodes - mean_basis).item())
        samples = torch.randn(N_NODES, 16, P_S, generator=gen) @ L_pop.mT
        gradient = -spd.real_covariance(samples.mT) @ x_nodes
        step_size = 0.22 / np.sqrt(k + 1.0)
        if use_retraction:
            # Project gossip and gradient on the tangent space, then retract
            averaged = torch.einsum("ij,jpr->ipr", gossip_matrix, x_nodes)
            step = spd.stiefel_tangent_projection(
                x_nodes, averaged - step_size * gradient
            )
            x_nodes = spd.orthogonal_polar_factor(x_nodes + step)
        else:
            x_nodes = plados_step(x_nodes, gradient, gossip_matrix, step_size)
    return np.array([errors, distances])


def run_seeds(gossip_matrix, use_retraction=False):
    return np.stack(
        [run_stochastic_pca(s, gossip_matrix, use_retraction) for s in SEEDS]
    )


r_plados = run_seeds(W_ring)
r_drsgd = run_seeds(W_ring, use_retraction=True)
topo_runs = [
    ("Complete", run_seeds(W_comp)),
    ("ER(0.65)", run_seeds(W_er)),
    ("8-node Ring", r_plados),
    ("Star", run_seeds(W_star)),
]

######################################################################
# .. raw:: html
#
#    </details>

print("Median over 10 seeds    subspace error    node distance d(X)")
for name, res in [("DRSGD, 8-node Ring", r_drsgd)] + [
    (f"PLADOS, {name}", res) for name, res in topo_runs
]:
    err_k, dist_k = np.median(res[:, :, -1], axis=0)
    print(f"{name:20s}    {err_k:14.4f}    {dist_k:18.4f}")
rel_gap = np.abs(r_plados[:, 0, -1] / r_drsgd[:, 0, -1] - 1.0)
print(
    f"PLADOS vs DRSGD relative gap per seed: median "
    f"{100.0 * np.median(rel_gap):.2f}%, largest {100.0 * rel_gap.max():.0f}%"
)
figures.plot_drsgd_and_topologies(
    np.arange(r_plados.shape[-1]),
    r_plados[:, 0],
    r_drsgd[:, 0],
    [(name, res[:, 0]) for name, res in topo_runs],
)
plt.show()

######################################################################
# **Figure 2.** Median over ten seeds; bands in **A** are interquartile ranges.
# **A**, on the 8-node Ring with identical starts, mini-batch streams and
# diminishing stepsize :math:`\alpha_k = \alpha_0 / \sqrt{k + 1}`,
# retraction-free **PLADOS** tracks retraction-based **DRSGD** closely, without
# :math:`n` polar retractions at every iteration. The exception is one seed that
# is still converging slowly at step 200, where the PLADOS error is ``25%``
# higher. We do not measure run time here. **B**, the PLADOS error of the
# *network average* also nearly overlaps, in median, across Complete,
# Erdős–Rényi, Ring, and Star graphs. The individual nodes do feel the topology:
# their final distance
# :math:`d(\mathbf{X})` to consensus, printed above, is larger on sparser graphs.
#
# 3. Multi-node noise averaging and non-IID heterogeneity plateaus
# ----------------------------------------------------------------
#
# Theorem 3.7 and Corollary 3.9 of :cite:t:`li2027plados` establish the unified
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
# The rate needs smooth local objectives, bounded gradients, unbiased noise of
# bounded variance and bounded heterogeneity (Assumptions 2.1–2.3), a start with
# :math:`d(\mathbf{X}_0) \le R/2`, the horizon-dependent constant stepsize of
# Eq. (20), and a fixed network or a family with a uniform spectral gap and
# uniformly bounded problem and oracle constants. The linear speedup in
# :math:`n` appears once the first term dominates.
#
# Two small experiments illustrate the mechanisms behind the first two terms.
# They use other error measures, stepsizes chosen by hand and (unbounded)
# Gaussian samples, so they do not test the rate:
#
# 1. **Multi-node variance reduction.** Independent local mini-batches average
#    stochastic noise down to at most :math:`\sigma^2 / (nb)`. Starting at the
#    optimum with a constant stepsize :math:`\alpha`, we measure how the
#    steady-state squared subspace error :math:`\mathbb{E}[d_{\mathrm{Gr}}^2]`
#    changes as we scale from :math:`n = 1` to :math:`n = 16` nodes. The theorem
#    bounds the gradient norm, not this error.
# 2. **Constant-step heterogeneity residual (Appendix D.4).** For exact local
#    gradients (:math:`\sigma = 0`), the same assumptions and start, and a constant
#    :math:`\alpha` below the paper's cap :math:`\bar\alpha`, the *average
#    squared* gradient norm is at most
#    :math:`C_0 E_0 / (\alpha K) + C_2 n \alpha^2 \xi^2`; the second term does not
#    vanish with :math:`K`. We partition a fixed global sample pool across
#    :math:`n = 8` Ring nodes with retained block-skew fraction
#    :math:`\rho_{\mathrm{het}} \in \{0.0, 0.6, 1.0\}`, which keeps the global
#    empirical objective :math:`\frac{1}{n}\sum_i \mathbf{C}_i = \mathbf{C}_{\mathrm{glob}}`
#    *identical*, and look at the gradient norm that remains.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for the multi-node variance and non-IID plateau experiments</summary>


def tail_error(seed, n_nodes):
    """Squared subspace error at constant step (mean of last 140 steps)."""
    gen = torch.Generator().manual_seed(1000 * seed + n_nodes)
    gossip_matrix = ring_graph(n_nodes)
    x_nodes = X_opt.repeat(n_nodes, 1, 1)
    squared_errors = []
    for k in range(220):
        samples = torch.randn(n_nodes, 8, P_S, generator=gen) @ L_pop.mT
        gradient = -spd.real_covariance(samples.mT) @ x_nodes
        x_nodes = plados_step(x_nodes, gradient, gossip_matrix, alpha=0.045)
        if k >= 80:
            mean_basis = polar_stiefel(x_nodes.mean(0))
            error = spd.grassmann_distance(mean_basis, X_opt).item()
            squared_errors.append(error**2)
    return np.mean(squared_errors)


node_counts = [1, 2, 4, 8, 16]
mse_by_n = np.array([[tail_error(s, n) for n in node_counts] for s in SEEDS])
speedup_16 = mse_by_n[:, 0] / mse_by_n[:, -1]


def run_heterogeneous(seed, alpha=0.02, n_steps=800):
    """Global gradient norm for three non-IID splits of one sample pool."""
    gen = torch.Generator().manual_seed(seed)
    x_start = shared_start(gen)
    # Block skew, after Appendix D.4: variance i is 5 times larger on node i
    eig_nodes = eig_pop * (1.0 + 4.0 * torch.eye(N_NODES, P_S))
    chol = torch.linalg.cholesky((U_true * eig_nodes[:, None]) @ U_true.mT)
    blocks = torch.randn(N_NODES, 80, P_S, generator=gen) @ chol.mT
    C_glob = spd.real_covariance(blocks.flatten(0, 1).mT)

    curves = []
    for rho_het in (0.0, 0.6, 1.0):
        n_keep = int(80 * rho_het)
        shared = blocks[:, n_keep:]
        order = torch.randperm(N_NODES * (80 - n_keep), generator=gen)
        shuffled = shared.flatten(0, 1)[order].view_as(shared)
        samples = torch.cat([blocks[:, :n_keep], shuffled], dim=1)
        C_nodes = spd.real_covariance(samples.mT)
        assert torch.linalg.norm(C_nodes.mean(0) - C_glob) < 1e-12

        x_nodes = x_start
        grad_norms = []
        for _ in range(n_steps):
            mean_basis = polar_stiefel(x_nodes.mean(0))
            euclidean_gradient = -C_glob @ mean_basis
            riemannian_gradient = spd.stiefel_tangent_projection(
                mean_basis, euclidean_gradient
            )
            grad_norms.append(torch.linalg.norm(riemannian_gradient).item())
            x_nodes = plados_step(x_nodes, -C_nodes @ x_nodes, W_ring, alpha)
        curves.append(grad_norms)
    return np.array(curves)


het_runs = np.stack([run_heterogeneous(s) for s in SEEDS])
# Settled plateaus: larger steps (e.g. 0.03) leave one seed oscillating
assert np.ptp(het_runs[:, :, -100:], axis=-1).max() < 1e-5
plateau = np.median(het_runs[:, :, -1], axis=0)
n_ordered = int((np.diff(het_runs[:, :, -1], axis=1) > 0).all(axis=1).sum())

######################################################################
# .. raw:: html
#
#    </details>

print(
    f"1 -> 16 nodes error reduction over 10 seeds:\n"
    f"  median {np.median(speedup_16):.1f}x, "
    f"range {speedup_16.min():.1f}-{speedup_16.max():.1f}x\n"
    f"Median non-IID grad plateaus (ρ=0 / 0.6 / 1.0):\n"
    f"  {plateau[0]:.2e} / {plateau[1]:.2e} / {plateau[2]:.2e}\n"
    f"Plateaus increase with ρ in {n_ordered} of {len(SEEDS)} seeds"
)
figures.plot_speedup_and_heterogeneity(
    node_counts, mse_by_n, np.arange(het_runs.shape[-1]), het_runs
)
plt.show()

######################################################################
# **Figure 3.** Medians over ten seeds; bands are interquartile ranges. **A**,
# scaling from :math:`n = 1` to :math:`n = 16` nodes cuts the steady-state squared
# Grassmann error ``15.7×`` (median of the ten per-seed ratios; range
# ``15.0–18.1×``), close to the
# :math:`1 / n` reference. **B**, under identical global covariance
# :math:`\mathbf{C}_{\mathrm{glob}}` and constant stepsize (:math:`\sigma = 0`),
# every split settles on a nonzero plateau, higher for more skewed partitions in
# all ten seeds. The random split (:math:`\rho_{\mathrm{het}} = 0`) does not
# decay to zero either: finite random shares still give the nodes different
# covariances. This is consistent with the residual term of Appendix D.4, but
# does not measure its :math:`\mathcal{O}(n\alpha^2\xi^2)` scaling.
#
# 4. What the authors measured on 60k MNIST PCA and Matrix Completion
# -------------------------------------------------------------------
#
# Across scalability (multi-core MPI) and robustness benchmarks—**Synthetic PCA**
# (:math:`p = 100, r = 5, M = 60{,}000`), **60,000-image MNIST PCA**
# (:math:`p = 784, r = 5` across :math:`n \in \{8, 16, 32\}` Ring MPI workers),
# **label-skewed MNIST heterogeneity** (50,000 images, :math:`\rho \in [0, 1]`,
# 15,000 updates),
# and **Decentralized Low-Rank Matrix Completion** (:math:`p = 100, m = 12{,}000, r = 5`,
# each entry observed with probability 0.2)—Li and Hu report:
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
#      - None
#      - Errors comparable to DRSGD in less wall-clock time on ER(0.6);
#        nearly overlapping curves across 5 graphs
#    * - MNIST PCA (p=784, M=60k)
#      - MPI Ring (n = 8, 16, 32)
#      - γ = 1/3 (fixed)
#      - None
#      - Near-linear wall-clock speedup (:math:`d_s \le 0.01`)
#    * - Matrix Completion (100×12k)
#      - MPI Ring (n = 8, 16, 32)
#      - γ = 1/3 (fixed)
#      - None (the gradient still solves small least-squares problems)
#      - Near-linear speedup to :math:`\|\operatorname{grad} f(\bar{\mathbf{X}})\|_F \le 10^{-3}`
#    * - Non-IID MNIST PCA (p=784)
#      - 8-node Ring (ρ ∈ [0, 1])
#      - γ = 1/3 (fixed)
#      - None
#      - Larger skew *generally* leaves larger nonzero plateaus (6 skew levels)
#
# For federated and multi-site neuroimaging pipelines in ``spd_learn``, PLADOS
# suggests a recipe: every hospital or edge device updates its local
# :class:`~spd_learn.modules.BiMap` spatial filter via ``plados_step`` with fixed
# :math:`\gamma = 1/3`—no central server, no penalty hyperparameter sweep, and no
# per-round SVD/QR factorizations. The stepsize still needs tuning. PLADOS
# iterates are only *approximately* orthonormal, so they need
# ``BiMap(..., parametrized=False)`` with one orthonormal start shared by all
# nodes: the default layer re-orthogonalizes its weight. We have not tested this
# on EEG data.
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
