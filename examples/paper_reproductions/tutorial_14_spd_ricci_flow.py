# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-spd-ricci-flow:

SPD Ricci Flow: Graph Representation Learning via Node Metric Evolution
=======================================================================

Classical graph neural networks aggregate Euclidean vectors across edges, and
even Ollivier or Forman graph Ricci flows only reweight *scalar* edge lengths.
On **heterophilic** (disassortative) graphs—such as WebKB university networks
where faculty pages link primarily to student and course pages—isotropic
message passing can over-smooth distinct classes into an indistinguishable
average.

**SPD Ricci Flow** :cite:p:`peng2027spdricci` takes a fundamentally different
geometric view inspired by Hamilton's Ricci flow :cite:p:`hamilton1982three`:
**every node** :math:`i \in \mathcal{V}` **carries its own local Riemannian
metric tensor** :math:`\mathbf{G}_i \in \mathcal{S}_{++}^d` (such as a regional
sensor covariance or learned SPD fiber), and representation learning *is*
curvature-driven evolution of those node metrics!

Constructed directly from **Affine-Invariant Riemannian Metric (AIRM)**
discrepancies (:func:`~spd_learn.functional.airm_distance`,
:func:`~spd_learn.functional.matrix_log`,
:func:`~spd_learn.functional.bimap_transform`), the framework combines:

1. **Matrix-valued AIRM Ricci curvature** :math:`\operatorname{Ric}_i(\mathbf{G})`
   gated by heat-kernel edge weights
   :math:`w_{ij} = \exp\bigl(-\beta\,\delta_{\mathrm{AI}}^2(\mathbf{G}_i, \mathbf{G}_j)\bigr)`,
   which dissipates a Dirichlet metric energy in continuous time and slows
   mixing across dissimilar neighbors.
2. **Linearized heat limit**, recovering the graph Laplacian heat operator
   :math:`-(\mathbf{L}\mathbf{H})_i` around the identity metric. The paper's
   abstract relates its continuum limit to Ricci–DeTurck evolution.
3. **Invertible** :class:`~spd_learn.modules.BiMap`\ **-style conjugation**
   paired with a **tangent-spaced** ``TGReLU`` **activation** that spreads the
   eigenvalues a clamp would merge.

The equations below follow the abstract and the
`authors' public code <https://github.com/Yuhan0524/SPDRicci>`__; they have not
been checked against the text of the paper. All graphs and features here are
small and synthetic, so nothing on this page reproduces a published result.

.. card::
   :class-card: sd-border-1 sd-shadow-sm sd-mb-4

   **Fifteenth International Conference on Learning Representations** (ICLR 2027)

   **Yuhan Peng** and collaborators

   | Geometric Graph Learning · ICLR 2027 Accepted Paper

   `OpenReview (gMH3HlPBhO) <https://openreview.net/forum?id=gMH3HlPBhO>`__ ·
   :func:`~spd_learn.functional.airm_distance` ·
   :func:`~spd_learn.functional.bimap_transform` ·
   :func:`~spd_learn.functional.matrix_log` ·
   :func:`~spd_learn.functional.sym_to_upper`

.. meta::
   :description: Work through the ICLR 2027 SPD Ricci Flow paper in PyTorch with SPD Learn: AIRM matrix-valued graph Ricci curvature, energy dissipation, linearized heat limit, TGReLU spectral spacing, and node classification with a no-message control.

.. dropdown:: Run the walkthrough on your computer

   In a fresh Jupyter kernel, run the downloaded notebook from its first cell.
   It installs the matching SPD Learn source and loads the plotting helpers.
   All computations run on CPU in well under a minute.

   To run the Python script from a checkout, install the dependencies with
   ``python -m pip install -e . matplotlib``. For a separate script download,
   place
   :download:`spd_ricci_tutorial_utils.py <../../../../../examples/paper_reproductions/spd_ricci_tutorial_utils.py>`
   and :download:`gevd_tutorial_utils.py <../../../../../examples/paper_reproductions/gevd_tutorial_utils.py>`
   alongside the script.

1. Matrix-valued AIRM Ricci flow, energy dissipation, and heterophilic gating
-----------------------------------------------------------------------------

Assign each node :math:`i \in \{1, \dots, N\}` an SPD metric tensor
:math:`\mathbf{G}_i \in \mathcal{S}_{++}^d`. Along every directed edge
:math:`(i, j) \in \mathcal{E}`, measure neighbor :math:`j` in node :math:`i`'s
whitened local frame via the relative logarithmic map:

.. math::

   \mathbf{R}_{ij}
   = \log\!\bigl(\mathbf{G}_i^{-1/2}\mathbf{G}_j\mathbf{G}_i^{-1/2}\bigr),
   \qquad
   \delta_{\mathrm{AI}}^2(\mathbf{G}_i, \mathbf{G}_j)
   = \|\mathbf{R}_{ij}\|_F^2,
   \qquad
   w_{ij}(\mathbf{G})
   = \exp\!\bigl(-\beta\,\|\mathbf{R}_{ij}\|_F^2\bigr) .

Aggregating the heat-kernel-weighted relative flux
:math:`\boldsymbol{\Phi}_i = \sum_{j \in \mathcal{N}(i)} w_{ij}(\mathbf{G})\,\mathbf{R}_{ij}`
and symmetrizing back in the ambient metric defines the **node-wise SPD Ricci
operator** and its discrete forward evolution (:math:`\epsilon > 0`):

.. math::

   \operatorname{Ric}_i(\mathbf{G})
   = -\frac{1}{2}\operatorname{sym}\!\bigl(
       \mathbf{G}_i\boldsymbol{\Phi}_i + \boldsymbol{\Phi}_i\mathbf{G}_i
     \bigr),
   \qquad
   \mathbf{G}_i^{(t+1)}
   = \mathcal{A}_{\mathrm{SPD}}\!\bigl(
       \mathbf{G}_i^{(t)} - \epsilon\,\operatorname{Ric}_i(\mathbf{G}^{(t)})
     \bigr) .

On an undirected graph, the continuous-time flow
:math:`\dot{\mathbf{G}}_i = -\operatorname{Ric}_i(\mathbf{G})` dissipates the
bounded AIRM Dirichlet energy
:math:`\mathcal{E}_\beta(\mathbf{G}) = \frac{1}{4\beta}\sum_{(i, j) \in \mathcal{E}}\bigl(1 - e^{-\beta\,\delta_{\mathrm{AI}}^2(\mathbf{G}_i, \mathbf{G}_j)}\bigr)`
(:math:`\to \frac{1}{4}\sum \delta_{\mathrm{AI}}^2` as :math:`\beta \to 0`),
where each undirected edge is counted in both directions:

.. math::

   \frac{d\mathcal{E}_\beta}{dt}
   = -\sum_i \operatorname{tr}\!\bigl(
       \mathbf{G}_i^{1/2}\boldsymbol{\Phi}_i
       \mathbf{G}_i^{-1/2}\boldsymbol{\Phi}_i
     \bigr)
   \le -\sum_i \|\boldsymbol{\Phi}_i\|_F^2 \le 0 .

The discrete step inherits this decrease only when :math:`\epsilon` is small
enough for the graph: we check it along each trajectory and show a step that
breaks it. On a connected **heterophilic** graph (more cross-class bridges than
within-class edges), small steps at :math:`\beta = 0` pull all node metrics
together, whereas :math:`\beta > 0` exponentially attenuates high-discrepancy
cross-class bridges while still smoothing within-class neighborhoods!
"""

# sphinx_gallery_thumbnail_number = 1

import matplotlib.pyplot as plt
import numpy as np
import spd_ricci_tutorial_utils as figures
import torch
import torch.nn as nn
import torch.nn.functional as F

from gevd_tutorial_utils import enable_style

import spd_learn.functional as spd

from spd_learn.modules import LogEig, ReEig


enable_style()
torch.set_default_dtype(torch.float64)
sym = spd.ensure_sym


def spd_ricci_operator(g_nodes, src, dst, beta=2.5):
    """Compute the AIRM Ricci tensors Ric_i(G) and the edge weights w_ij."""
    inv_rt = spd.matrix_inv_sqrt.apply(g_nodes[src])
    relative_log = spd.matrix_log.apply(sym(inv_rt @ g_nodes[dst] @ inv_rt))
    squared_distance = relative_log.pow(2).sum(dim=(-2, -1), keepdim=True)
    w_edge = torch.exp(-beta * squared_distance)
    flux = torch.zeros_like(g_nodes).index_add_(0, src, w_edge * relative_log)
    return -0.5 * sym(g_nodes @ flux + flux @ g_nodes), w_edge


def dirichlet_energy_airm(g_nodes, src, dst, beta):
    """Evaluate bounded AIRM graph potential E_beta(G)."""
    squared_distance = spd.airm_distance(g_nodes[src], g_nodes[dst]) ** 2
    if beta < 1e-8:
        return 0.25 * squared_distance.sum()
    return (1.0 - torch.exp(-beta * squared_distance)).sum() / (4.0 * beta)


def evolve_metrics(g_nodes, src, dst, beta, eps=0.06, n_steps=20):
    """Run discrete SPD Ricci flow and record energy + class distances."""
    n_nodes = len(g_nodes)
    p_i, p_j = torch.triu_indices(n_nodes, n_nodes, offset=1)
    same_class = cls_v[p_i] == cls_v[p_j]
    energy, within, between = [], [], []
    for step in range(n_steps + 1):
        if step > 0:
            ric, _ = spd_ricci_operator(g_nodes, src, dst, beta)
            g_nodes = spd.clamp_eigvals.apply(sym(g_nodes - eps * ric), 1e-4)
        energy.append(dirichlet_energy_airm(g_nodes, src, dst, beta).item())
        distance = spd.airm_distance(g_nodes[p_i], g_nodes[p_j])
        within.append(distance[same_class].mean().item())
        between.append(distance[~same_class].mean().item())
    return g_nodes, np.array(energy), np.array(within), np.array(between)


def sample_graph(labels, p_within, p_between, seed):
    """Draw undirected edges and return each one in both directions."""
    n_nodes = len(labels)
    i, j = torch.triu_indices(n_nodes, n_nodes, offset=1)
    p_edge = torch.where(labels[i] == labels[j], p_within, p_between)
    draws = np.random.default_rng(seed).uniform(size=len(i))
    adjacency = torch.zeros(n_nodes, n_nodes, dtype=torch.bool)
    adjacency[i, j] = torch.tensor(draws) < p_edge
    return torch.where(adjacency | adjacency.mT)


# Build a disassortative 16-node graph (cross-edge p=0.55 > within p=0.35)
N_V, D_M = 16, 4
cls_v = torch.arange(2).repeat_interleave(N_V // 2)
src_v, dst_v = sample_graph(cls_v, p_within=0.35, p_between=0.55, seed=7)

torch.manual_seed(3)
U_a = torch.tensor(
    [
        [0.7, 0.2, 0.0, 0.0],
        [0.2, -0.5, 0.1, 0.0],
        [0.0, 0.1, 0.3, 0.0],
        [0.0, 0.0, 0.0, -0.5],
    ]
)
U_a = U_a / torch.linalg.matrix_norm(U_a)
V_diag = torch.diag(torch.tensor([0.5, 0.5, -0.5, -0.5]))
class_sign = 1 - 2 * cls_v[:, None, None]
noise = sym(torch.randn(N_V, D_M, D_M))
G_init = spd.matrix_exp.apply(1.05 * class_sign * U_a + 0.30 * noise)

g_ricci, energy_ricci, within_ricci, between_ricci = evolve_metrics(
    G_init, src_v, dst_v, beta=2.5
)
_, energy_isotropic, within_isotropic, between_isotropic = evolve_metrics(
    G_init, src_v, dst_v, beta=0.0
)
assert (np.diff([energy_ricci, energy_isotropic]) <= 1e-9).all()
assert (torch.linalg.eigvalsh(g_ricci) > 0).all()
bridge = cls_v[src_v] != cls_v[dst_v]
d_bridge = spd.airm_distance(g_ricci[src_v[bridge]], g_ricci[dst_v[bridge]])

# Check the continuous-time identity dE/dt = -sum tr(G^½ Φ G^-½ Φ) at t = 0
beta_c = 2.5
g_req = G_init.clone().requires_grad_(True)
energy = dirichlet_energy_airm(g_req, src_v, dst_v, beta_c)
(grad_e,) = torch.autograd.grad(energy, g_req)
ric_0, _ = spd_ricci_operator(G_init, src_v, dst_v, beta_c)
de_dt = -(grad_e * ric_0).sum()
rt, inv_rt = spd.matrix_sqrt_inv.apply(G_init)
whitened = inv_rt[src_v] @ G_init[dst_v] @ inv_rt[src_v]
relative_log = spd.matrix_log.apply(sym(whitened))
w_edge = torch.exp(-beta_c * relative_log.pow(2).sum((-2, -1), keepdim=True))
phi = torch.zeros_like(G_init).index_add_(0, src_v, w_edge * relative_log)
rate = -torch.einsum("nab,nbc,ncd,nda->", rt, phi, inv_rt, phi)
assert torch.isclose(de_dt, rate) and rate <= -(phi**2).sum()

# Two limits: a long run at moderate beta, and an oversized Euler step
*_, between_long = evolve_metrics(G_init, src_v, dst_v, 1.2, n_steps=200)
_, energy_big, _, _ = evolve_metrics(G_init, src_v, dst_v, 0.0, eps=0.4)
print(
    f"β=2.5: E_β {energy_ricci[0]:.2f} -> {energy_ricci[-1]:.2f} | "
    f"within {within_ricci[0]:.2f} -> {within_ricci[-1]:.2f}\n"
    f"  cross {between_ricci[0]:.2f} -> {between_ricci[-1]:.2f}\n"
    f"β=0.0: E_0 {energy_isotropic[0]:.1f} -> {energy_isotropic[-1]:.2f} | "
    f"within {within_isotropic[0]:.2f} -> {within_isotropic[-1]:.2f}\n"
    f"  cross {between_isotropic[0]:.2f} -> {between_isotropic[-1]:.2f}\n"
    f"β=2.5, closest cross-class edge after 20 steps: {d_bridge.min():.2f}\n"
    f"β=2.5, dE/dt at t=0: {de_dt:.4f} (formula {rate:.4f})\n"
    f"β=1.2, cross after 20 / 200 steps: "
    f"{between_long[20]:.2f} / {between_long[-1]:.2f}\n"
    f"β=0.0, ε=0.4: E_0 {energy_big[0]:.0f} -> {energy_big[1]:.0f} "
    f"in one step"
)
steps = np.arange(len(between_ricci))
figures.plot_metric_evolution_vs_oversmoothing(
    steps, between_ricci, within_ricci, between_isotropic, within_isotropic
)
plt.show()

######################################################################
# **Figure 1.** Mean AIRM distance over all within-class and all between-class
# node pairs of a disassortative 2-community graph. Isotropic metric diffusion
# (:math:`\beta = 0`, orange) drives both to ``0.01`` within 20 steps (complete
# over-smoothing). **SPD Ricci Flow** (:math:`\beta = 2.5`, blue) cuts
# within-class scatter from ``1.19`` to ``0.98`` while the between-class mean
# only moves from ``2.53`` to ``2.46``; the closest cross-class edge ends at
# ``2.09``.
#
# The gate slows mixing; it does not forbid it. At :math:`\beta = 1.2` the
# between-class mean is still ``2.30`` after 20 steps but ``0.00`` after 200.
# The step size matters too: at :math:`\beta = 0`, one step with
# :math:`\epsilon = 0.4` raises the energy from ``133`` to ``7304``.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for sweeping AIRM curvature-gating sharpness β in the interactive explorer</summary>

directions = torch.stack([U_a, V_diag])
beta_frames = []
for beta in (0.0, 0.4, 1.2, 2.5, 4.0, 6.0):
    g_20, energy, within, between = evolve_metrics(G_init, src_v, dst_v, beta)
    log_g = spd.matrix_log.apply(g_20)
    points = torch.einsum("nab,kab->nk", log_g, directions).numpy().round(3)
    if between[-1] < 0.5 * between[0]:
        regime = "Both classes merged"
    elif within[-1] < 0.9 * within[0]:
        regime = "Within-class smoothing, gap kept"
    else:
        regime = "Nearly frozen (gate shuts diffusion)"
    beta_frames.append(
        dict(
            beta=beta,
            c0=points[:8].tolist(),
            c1=points[8:].tolist(),
            e_start=energy[0],
            e_end=energy[-1],
            within_0=within[0],
            within_d=within[-1],
            cross_d=between[-1],
            regime=regime,
        )
    )

######################################################################
# .. raw:: html
#
#    </details>

figures.spd_ricci_beta_explorer(beta_frames)

######################################################################
# 2. Linearized heat limit and what ``TGReLU`` does to the spectrum
# -----------------------------------------------------------------
#
# Two ingredients of SPD Ricci Flow :cite:p:`peng2027spdricci` can be checked
# directly on small matrices:
#
# 1. **Linearized heat limit.** Perturb the identity metric
#    as :math:`\mathbf{G}_i(\eta) = \exp(\eta\,\mathbf{H}_i)` with symmetric
#    tangent tensors :math:`\mathbf{H}_i` and graph Laplacian
#    :math:`(\mathbf{L}\mathbf{H})_i = \sum_{j \in \mathcal{N}(i)}(\mathbf{H}_i - \mathbf{H}_j)`.
#    Since :math:`\mathbf{R}_{ij} = \eta(\mathbf{H}_j - \mathbf{H}_i) + \mathcal{O}(\eta^2)`
#    and :math:`w_{ij} = 1 + \mathcal{O}(\eta^2)`, we obtain
#    :math:`\operatorname{Ric}_i(\mathbf{G}(\eta)) = \eta\,(\mathbf{L}\mathbf{H})_i + \mathcal{O}(\eta^2)`,
#    so :math:`-\operatorname{Ric}_i` is the graph **heat term**
#    :math:`-\eta\,(\mathbf{L}\mathbf{H})_i` up to a quadratic error. This is a
#    finite-graph Taylor expansion. The abstract goes further: under
#    graph-Laplacian consistency, the continuum limit matches the heat-type
#    principal part of Ricci–DeTurck evolution, which we do not test here.
# 2. **Tangent-spaced** ``TGReLU`` **vs. clamped** :class:`~spd_learn.modules.ReEig`.
#    After an explicit Euler step :math:`\mathbf{G}_i - \epsilon\operatorname{Ric}_i`,
#    clamping sub-threshold eigenvalues to a constant floor creates **repeated
#    eigenvalues** (:math:`\lambda_j = \lambda_k`). If the *next* layer
#    differentiates a plain ``eigh``, its backward formula
#    :math:`1 / (\lambda_j - \lambda_k)` divides by zero! ``TGReLU`` instead
#    replaces negative log-eigenvalues with a tangent ladder
#    :math:`0, \Delta, 2\Delta, \dots` before exponentiating back onto
#    :math:`\mathcal{S}_{++}^d`.
#
#    This helps the next layer but is not a guarantee. A ladder value can land
#    on an eigenvalue that was kept, and ``TGReLU`` itself still differentiates
#    ``eigh`` at its *input*, where repeated eigenvalues break it. SPD Learn's
#    own spectral functions avoid the problem differently: their backward pass
#    uses Loewner divided differences, which stay finite at repeated
#    eigenvalues (see :ref:`tutorial-gevd-loewner`).


def tgrelu_spd(mat, floor=1e-4, delta=0.2):
    """Tangent-spaced SPD rectifier spreading clamped eigenvalues apart."""
    ev, vc = torch.linalg.eigh(sym(mat))
    log_eig = ev.clamp_min(floor).log()
    ladder = delta * torch.arange(mat.shape[-1])
    ev_out = torch.where(log_eig > 0.0, log_eig, ladder).exp()
    return sym((vc * ev_out.unsqueeze(-2)) @ vc.mT)


######################################################################
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for checking the O(η²) heat limit and the TGReLU spectral gap</summary>

torch.manual_seed(5)
N_L, D_L = 8, 3
# Ring graph: node i is linked to i ± 1 and i ± 2
adj_l = sum(torch.eye(N_L).roll(off, dims=1) for off in (-2, -1, 1, 2))
src_l, dst_l = torch.where(adj_l > 0)
L_lap = torch.diag(adj_l.sum(1)) - adj_l
H_pert = sym(torch.randn(N_L, D_L, D_L))
LH_heat = torch.einsum("ij,jab->iab", L_lap, H_pert)

etas = [0.006, 0.012, 0.025, 0.050, 0.100]
lin_errs = []
for et in etas:
    g_et = spd.matrix_exp.apply(et * H_pert)
    ric_et, _ = spd_ricci_operator(g_et, src_l, dst_l, beta=2.0)
    lin_errs.append(torch.linalg.norm(ric_et - et * LH_heat).item())

slope_dt = np.log(lin_errs[2] / lin_errs[0]) / np.log(etas[2] / etas[0])
assert 1.93 < slope_dt < 2.08

Q_rot = spd.orthogonal_polar_factor(torch.randn(4, 4))
log_eigenvalues = torch.tensor([-0.7, -0.4, -0.1, 1.25])
X_distinct = sym(Q_rot @ torch.diag(log_eigenvalues.exp()) @ Q_rot.mT)
deltas = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.625, 0.70, 0.80]
out_tg = torch.stack([tgrelu_spd(X_distinct, delta=d) for d in deltas])
gaps_tg = torch.linalg.eigh(out_tg).eigenvalues.diff().amin(-1).tolist()
# ReEig with threshold 1 clamps where TGReLU does, at log-eigenvalue 0
reeig = ReEig(threshold=1.0)
gap_re = torch.linalg.eigvalsh(reeig(X_distinct)).diff().min().item()
gaps_re = [gap_re] * len(deltas)


# Compare backward passes on distinct and on repeated *input* eigenvalues
def grad_norm(rectify, mat):
    x_req = mat.clone().requires_grad_(True)
    (rectify(x_req) * G_init[0]).sum().backward()
    return torch.linalg.norm(x_req.grad).item()


X_repeated = torch.diag(torch.tensor([0.5, 0.5, 2.0, 3.0]))
g_tg = [grad_norm(tgrelu_spd, x) for x in (X_distinct, X_repeated)]
g_re = [grad_norm(reeig, x) for x in (X_distinct, X_repeated)]
assert np.isfinite([*g_re, g_tg[0]]).all() and not np.isfinite(g_tg[1])
assert gap_re < 1e-12 and gaps_tg[deltas.index(0.625)] < 1e-12

######################################################################
# .. raw:: html
#
#    </details>

print(
    f"Heat-limit linearization slope: {slope_dt:.3f} (theory = 2.000)\n"
    f"Min output gap: TGReLU = {gaps_tg[2]:.4f} (Δ=0.2), "
    f"{gaps_tg[6]:.0e} (Δ=0.625)\n"
    f"  ReEig (threshold 1) = {gap_re:.1e}\n"
    f"Gradient norm, distinct inputs: TGReLU {g_tg[0]:.2f} | "
    f"ReEig {g_re[0]:.2f}\n"
    f"Gradient norm, repeated inputs: TGReLU {g_tg[1]} | ReEig {g_re[1]:.2f}"
)
figures.plot_deturck_and_tgrelu(etas, lin_errs, deltas, gaps_tg, gaps_re)
plt.show()

######################################################################
# **Figure 2.** Left: Around :math:`\mathbf{G}_0 = \mathbf{I}`, the discrepancy
# between :math:`\operatorname{Ric}(\exp(\eta\mathbf{H}))` and the graph
# Laplacian heat term :math:`\eta\,\mathbf{L}\mathbf{H}` vanishes as
# :math:`\mathcal{O}(\eta^2)` (slope ``1.98``). Right: Clamping sub-threshold
# modes collapses three eigenvalues to a single repeated value (zero spectral
# gap, orange; we clamp at ``1``, where ``TGReLU`` cuts, while the small default
# threshold of ``ReEig`` would leave this matrix unchanged), whereas ``TGReLU``
# opens a gap of :math:`e^\Delta - 1` for small :math:`\Delta`. The gap closes
# again at :math:`\Delta = 0.625`, where :math:`2\Delta` equals the kept
# log-eigenvalue ``1.25``.
#
# The printed gradients tell the other half: on distinct input eigenvalues both
# rectifiers are finite, but on a repeated input eigenvalue ``TGReLU`` returns
# ``nan`` while the Loewner-based :class:`~spd_learn.modules.ReEig` stays finite.
#
# 3. Heterophilic node classification with invertible ``BiMap`` frames
# --------------------------------------------------------------------
#
# A full **SPD Ricci Flow** network maps node features onto
# :math:`\mathcal{S}_{++}^d` via :func:`~spd_learn.functional.matrix_exp`,
# conjugates each layer into a learned gauge frame
# :math:`\mathbf{W}_\ell = \mathbf{I}_d + \delta_{\max}\tanh(\boldsymbol{\Theta}_\ell)`
# via :func:`~spd_learn.functional.bimap_transform`, evolves one AIRM Ricci +
# ``TGReLU`` step, pulls back via :math:`\mathbf{W}_\ell^{-1}`, and classifies
# log-tangent coordinates (:class:`~spd_learn.modules.LogEig`:
# :func:`~spd_learn.functional.matrix_log` +
# :func:`~spd_learn.functional.sym_to_upper`).
#
# The frame matters because :math:`\operatorname{Ric}` commutes with rotations
# :math:`\mathbf{G} \mapsto \mathbf{Q}^\top\mathbf{G}\mathbf{Q}` but not with a
# general congruence, although :math:`\delta_{\mathrm{AI}}` is invariant under
# both. The code checks this on the metrics of Section 1.
#
# Let us train a 2-layer SPD Ricci Flow network (:math:`d = 4, \beta = 12`) on
# a **synthetic** 60-node, 3-class **disassortative graph** (edge homophily
# ``0.145``), comparing against **isotropic SPD diffusion** (:math:`\beta = 0`)
# and a **2-layer Euclidean GCN**, while inspecting each node's neighbor AIRM
# metric discrepancy! The node features are drawn around well-separated class
# means, so we also need a control: the **same network with** :math:`\epsilon = 0`,
# which never sees an edge. Every model runs on the same ten seeds (0 to 9),
# which redraw the features and the initialization on one fixed graph.
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for training 2-layer SPD Ricci Flow, its no-message control, isotropic SPD and GCN</summary>

N_N, N_CL, F_DIM, D_S = 60, 3, 12, 4
y_lbl = torch.arange(N_CL).repeat_interleave(N_N // N_CL)
src_n, dst_n = sample_graph(y_lbl, p_within=0.05, p_between=0.14, seed=17)
same_n = (y_lbl[src_n] == y_lbl[dst_n]).double()

tr_mask = torch.arange(0, N_N, 2)
te_mask = torch.arange(1, N_N, 2)


# Does the Ricci operator commute with a change of frame W?
def frame_mismatch(frame):
    ric_g, _ = spd_ricci_operator(G_init, src_v, dst_v)
    g_w = spd.bimap_transform(G_init, frame)
    ric_w, _ = spd_ricci_operator(g_w, src_v, dst_v)
    pulled = spd.bimap_transform(ric_w, torch.linalg.inv(frame))
    norm = torch.linalg.norm
    return float(norm(pulled - ric_g) / norm(ric_g))


W_shear = torch.eye(4)
W_shear[0, 1] = 0.07
err_rot, err_shear = frame_mismatch(Q_rot), frame_mismatch(W_shear)
assert err_rot < 1e-10 and err_shear > 1e-3
print(f"Ric mismatch: rotation {err_rot:.0e} | shear {100 * err_shear:.2f}%")


class SPDRicciNet(nn.Module):
    """Two framed Ricci steps with TGReLU between a lift and a readout."""

    def __init__(self, beta, eps):
        super().__init__()
        self.beta, self.eps = beta, eps
        self.lift = nn.Linear(F_DIM, D_S * D_S)
        self.frame_params = nn.Parameter(torch.zeros(2, D_S, D_S))
        self.logeig = LogEig()
        self.classifier = nn.Linear(spd.triangular_dimension(D_S), N_CL)
        # Records per step: largest edge weight, share of nodes off the cone
        self.gates, self.off_cone = [], []

    def forward(self, features):
        tangent = self.lift(features).unflatten(-1, (D_S, D_S))
        metrics = spd.matrix_exp.apply(sym(tangent))
        for frame in torch.eye(D_S) + 0.08 * torch.tanh(self.frame_params):
            framed = spd.bimap_transform(metrics, frame)
            ric, w_edge = spd_ricci_operator(framed, src_n, dst_n, self.beta)
            stepped = framed - self.eps * ric
            self.gates.append(w_edge.max().item())
            smallest = torch.linalg.eigvalsh(stepped.detach())[:, 0]
            self.off_cone.append((smallest <= 0).double().mean().item())
            rectified = tgrelu_spd(stepped, delta=0.2)
            metrics = spd.bimap_transform(rectified, torch.linalg.inv(frame))
        self.node_metrics = metrics.detach()
        return self.classifier(self.logeig(metrics))


class EuclideanGCN(nn.Module):
    """Two propagation steps with the symmetrically normalized adjacency."""

    def __init__(self):
        super().__init__()
        self.lift = nn.Linear(F_DIM, D_S * D_S)
        self.classifier = nn.Linear(D_S * D_S, N_CL)
        adjacency = torch.eye(N_N)
        adjacency[src_n, dst_n] = 1.0
        scale = adjacency.sum(1).pow(-0.5)
        self.register_buffer("propagation", scale.outer(scale) * adjacency)

    def forward(self, features):
        hidden = F.relu(self.propagation @ self.lift(features))
        return self.classifier(self.propagation @ hidden)


def train_graph_model(seed, model_class, epochs=70, **settings):
    """Train on one feature and initialization seed."""
    torch.manual_seed(seed)
    class_means = 1.15 * torch.randn(N_CL, F_DIM)
    features = class_means[y_lbl] + 0.85 * torch.randn(N_N, F_DIM)
    model = model_class(**settings)
    opt = torch.optim.Adam(model.parameters(), lr=0.04, weight_decay=5e-4)
    accuracies = []
    # Pass k evaluates the parameters after k updates, for k = 0, ..., epochs
    for epoch in range(epochs + 1):
        opt.zero_grad()
        logits = model(features)
        correct = logits[te_mask].argmax(dim=-1) == y_lbl[te_mask]
        accuracies.append(100.0 * correct.float().mean().item())
        if epoch < epochs:
            loss = F.cross_entropy(logits[tr_mask], y_lbl[tr_mask])
            loss.backward()
            opt.step()
    return accuracies, model


def train_on_seeds(model_class, **settings):
    """Accuracy of each seed and epoch, and the trained models."""
    runs = [train_graph_model(s, model_class, **settings) for s in SEEDS]
    accuracies, models = zip(*runs)
    return np.array(accuracies), models


SEEDS = range(10)
acc_ricci, nets_ricci = train_on_seeds(SPDRicciNet, beta=12.0, eps=0.12)
# With eps = 0 the same network sends no messages
acc_none, nets_none = train_on_seeds(SPDRicciNet, beta=12.0, eps=0.0)
ISO_STEPS = (0.12, 0.012, 0.0012, 0.00012)
runs_iso = {}
for eps in ISO_STEPS:
    runs_iso[eps] = train_on_seeds(SPDRicciNet, beta=0.0, eps=eps)
acc_iso, _ = runs_iso[0.12]
acc_gcn, _ = train_on_seeds(EuclideanGCN)

# Per-node homophilic neighbor fraction vs mean neighbor AIRM discrepancy
deg_n = torch.bincount(src_n, minlength=N_N)
assert (deg_n > 0).all()


def node_mean(edge_vals):
    """Average the values on the edges of each node."""
    return (torch.bincount(src_n, weights=edge_vals) / deg_n).numpy()


def neighbor_discrepancy(net):
    metrics = net.node_metrics
    return node_mean(spd.airm_distance(metrics[src_n], metrics[dst_n]))


hom_node = node_mean(same_n)
corr_ricci, corr_none = (
    np.corrcoef([hom_node, *map(neighbor_discrepancy, nets)])[0, 1:]
    for nets in (nets_ricci, nets_none)
)

######################################################################
# .. raw:: html
#
#    </details>


def mean_sd(vals):
    return f"{np.mean(vals):.1f} ± {np.std(vals, ddof=1):.1f}%"


def off_cone(nets):
    return f"{100.0 * np.mean([net.off_cone for net in nets]):.0f}%"


# Largest edge weight of each seed, pass and step
gate_all = np.reshape([net.gates for net in nets_ricci], (len(SEEDS), -1, 2))
print(
    f"Graph homophily = {same_n.mean():.3f}\n"
    f"Final test accuracy, mean ± SD over {len(SEEDS)} seeds:\n"
    f"  SPD Ricci (β=12): {mean_sd(acc_ricci[:, -1])}\n"
    f"  Same network, no messages: {mean_sd(acc_none[:, -1])}\n"
    f"  Isotropic SPD (β=0): {mean_sd(acc_iso[:, -1])}\n"
    f"  GCN: {mean_sd(acc_gcn[:, -1])}\n"
    f"Isotropic SPD by step size (updates off the cone in the whole run):"
)
for eps, (acc, nets) in runs_iso.items():
    print(f"  ε={eps}: {mean_sd(acc[:, -1])} ({off_cone(nets)})")
print(
    f"  Ricci, ε=0.12, for comparison: ({off_cone(nets_ricci)})\n"
    f"Largest gap, Ricci vs no messages, in points:\n"
    f"  any epoch {np.abs(acc_ricci - acc_none).max():.1f} | "
    f"last epoch {np.abs(acc_ricci - acc_none)[:, -1].max():.1f}\n"
    f"Largest gate weight: {gate_all.max():.2f} in training, "
    f"{gate_all[:, 20:].max():.0e} after 20 updates,\n"
    f"  {gate_all[:, -1].max():.0e} in the trained networks\n"
    f"Homophily vs neighbor discrepancy r (seed 0: {corr_ricci[0]:.2f}):\n"
    f"  Ricci {corr_ricci.mean():.2f} "
    f"[{corr_ricci.min():.2f}, {corr_ricci.max():.2f}]\n"
    f"  No messages {corr_none.mean():.2f} "
    f"[{corr_none.min():.2f}, {corr_none.max():.2f}]"
)
figures.plot_heterophilic_classification(
    np.arange(acc_ricci.shape[1]),
    acc_ricci,
    acc_none,
    acc_iso,
    acc_gcn,
    hom_node,
    neighbor_discrepancy(nets_ricci[0]),
)
plt.show()

######################################################################
# **Figure 3.** Left: Held-out accuracy on a disassortative 3-class graph
# (homophily ``0.145``), mean and SD over ten seeds (band cut at 100%). After 70
# updates, **SPD Ricci Flow** (:math:`\beta = 12`) and the same network without
# messages both reach about 98%; no seed differs by more than ``3.3`` points, one
# test node. At the same step :math:`\epsilon = 0.12`,
# isotropic SPD diffusion reaches ``81.7 ± 8.6%``, and the Euclidean GCN
# ``73.0 ± 9.7%``. Right: Mean neighbor AIRM discrepancy
# :math:`\bar{\delta}_{\mathrm{AI}}(i)` against the same-class neighbor
# fraction for seed 0 (:math:`r = -0.23`).
#
# **The messages add almost nothing on this task.** The features alone separate
# the classes. The gate lets some messages through early in training (weights up
# to ``0.61``), but it is shut after 20 updates, and every edge weight is below
# ``1e-28`` in the trained networks. The edges do carry label information
# (classes avoid each other), but it does not improve the accuracy here, so the
# experiment shows that the gate can *ignore* neighbors, not that it learns from
# them.
#
# **The gap to isotropic diffusion depends on the step size.** At
# :math:`\epsilon = 0.12`, ``90%`` of the isotropic updates during the run leave
# the SPD cone and must be repaired by ``TGReLU``, against ``0%`` for the gated
# flow. With :math:`\epsilon = 0.012` isotropic diffusion reaches
# ``94.3 ± 5.0%``. With :math:`\epsilon = 0.00012` no update leaves the cone, but
# it hardly mixes neighbors, and it reaches about 98% like the gated flow.
#
# The discrepancy is a weak heterophily diagnostic: across seeds :math:`r`
# averages ``-0.34`` with or without messages, and reaches only ``-0.04`` in the
# weakest Ricci run.
#
# 4. Reference hyperparameters and multi-domain scope
# ---------------------------------------------------
#
# According to its abstract, :cite:t:`peng2027spdricci` evaluate SPD Ricci Flow
# on **node classification**, **molecular property prediction**, and
# **financial spillover prediction**. The settings below come from the authors'
# `public Wisconsin code <https://github.com/Yuhan0524/SPDRicci>`__, whose
# stored results average ``89.80 ± 3.52%`` over 10 split and training seeds
# (population SD). We did not rerun that experiment:
#
# .. list-table:: Reference Wisconsin architecture and geometric mechanisms (authors' public code)
#    :header-rows: 1
#
#    * - Component
#      - Formulation / Setting
#      - SPD Learn Primitive
#      - Geometric Role
#    * - Metric Lift
#      - Linear → sym → Exp_I (d = 16)
#      - :func:`~spd_learn.functional.matrix_exp`
#      - Maps Euclidean node features onto SPD metric cone
#    * - Gauge Frame
#      - W = I + 0.08 tanh(Θ), singular values floored at 0.1
#      - :func:`~spd_learn.functional.bimap_transform`
#      - Invertible congruence WᵀGW → Ricci → W⁻ᵀ(·)W⁻¹
#    * - AIRM Ricci Step
#      - L = 2 layers, β = 300, ε = 0.1
#      - :func:`~spd_learn.functional.matrix_log`
#      - Heat-kernel-gated curvature flow slowing over-smoothing
#    * - Spectral Rectifier
#      - TGReLU (Δ = 0.2, floor = 1e-4)
#      - None (``tgrelu_spd`` above); compare :class:`~spd_learn.modules.ReEig`
#      - Spreads clamped log-eigenvalues apart
#    * - Tangent Readout
#      - Log_I → upper-triangle Classifier
#      - :func:`~spd_learn.functional.sym_to_upper`
#      - Tangent coordinates (√2 off-diagonal scaling here, none in the authors' code)
#
# The floor on the singular values is a separate step: for :math:`d = 16`,
# :math:`\mathbf{I} + 0.08\tanh(\boldsymbol{\Theta})` alone can become singular.
# At :math:`d = 4` it cannot, because the perturbation has norm below
# :math:`4 \times 0.08 = 0.32`, so this tutorial omits it.
#
# For brain-graph decoding in ``spd_learn``, SPD Ricci Flow offers an
# alternative to fixed-weight propagation
# (:func:`~spd_learn.functional.spd_graph_aggregate`): the edge weights follow
# the AIRM distance between regional covariance metrics.
#
# .. seealso::
#
#    - :ref:`tutorial-gevd-loewner` — AIRM geodesics, generalized eigenvalues,
#      and Loewner backpropagation (:cite:t:`congedo2026newlook`).
#    - :func:`~spd_learn.functional.spd_graph_aggregate` — graph neighborhood
#      aggregation over SPD tensor features.
#    - :class:`~spd_learn.modules.BiMap` — bilinear congruence layers on the
#      SPD manifold.
#
# References
# ----------
#
# .. bibliography::
#    :filter: docname in docnames
