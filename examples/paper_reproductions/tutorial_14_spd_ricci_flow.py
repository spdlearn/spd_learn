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


enable_style()
dt = torch.float64
sym = spd.ensure_sym


def spd_ricci_operator(g_nodes, src, dst, beta=2.5):
    """Compute matrix-valued AIRM graph Ricci tensor Ric_i(G) on all nodes."""
    _, inv_rt = spd.matrix_sqrt_inv.apply(g_nodes[src])
    r_log = spd.matrix_log.apply(sym(inv_rt @ g_nodes[dst] @ inv_rt))
    d2 = (r_log * r_log).sum(dim=(-1, -2))
    w_edge = torch.exp(-beta * d2)
    flux = torch.zeros_like(g_nodes)
    flux.index_add_(0, src, r_log * w_edge[:, None, None])
    return sym(-0.5 * (g_nodes @ flux + flux @ g_nodes)), d2


def dirichlet_energy_airm(g_nodes, src, dst, beta):
    """Evaluate bounded AIRM graph potential E_beta(G)."""
    d2 = spd.airm_distance(g_nodes[src], g_nodes[dst]) ** 2
    if beta < 1e-8:
        return float((0.25 * d2.sum()).item())
    return float(((1.0 - torch.exp(-beta * d2)).sum() / (4.0 * beta)).item())


def evolve_metrics(g_init, src, dst, beta, eps=0.06, n_steps=20):
    """Run discrete SPD Ricci flow and record energy + class distances."""
    gt = g_init.clone()
    es, in_d, cr_d = [], [], []
    n_nodes = len(gt)
    cls = torch.arange(n_nodes) >= n_nodes // 2
    p_i, p_j = torch.triu_indices(n_nodes, n_nodes, offset=1)
    within = cls[p_i] == cls[p_j]
    for step in range(n_steps + 1):
        if step > 0:
            ric, _ = spd_ricci_operator(gt, src, dst, beta=beta)
            gt = spd.clamp_eigvals.apply(sym(gt - eps * ric), 1e-4)
        es.append(dirichlet_energy_airm(gt, src, dst, beta))
        d_all = spd.airm_distance(gt[p_i], gt[p_j])
        in_d.append(float(d_all[within].mean().item()))
        cr_d.append(float(d_all[~within].mean().item()))
    return gt, np.array(es), np.array(in_d), np.array(cr_d)


# Build a disassortative 16-node graph (cross-edge p=0.55 > within p=0.35)
rng_h = np.random.default_rng(7)
N_V, D_M = 16, 4
cls_v = np.array([0] * 8 + [1] * 8)
edge_pairs = []
for i in range(N_V):
    for j in range(i + 1, N_V):
        p_ij = 0.35 if cls_v[i] == cls_v[j] else 0.55
        if rng_h.uniform() < p_ij:
            edge_pairs.extend([(i, j), (j, i)])
src_v = torch.tensor([e[0] for e in edge_pairs], dtype=torch.long)
dst_v = torch.tensor([e[1] for e in edge_pairs], dtype=torch.long)

torch.manual_seed(3)
U_a = sym(
    torch.tensor(
        [
            [0.7, 0.2, 0.0, 0.0],
            [0.2, -0.5, 0.1, 0.0],
            [0.0, 0.1, 0.3, 0.0],
            [0.0, 0.0, 0.0, -0.5],
        ],
        dtype=dt,
    )
)
U_a = U_a / torch.linalg.matrix_norm(U_a)
V_orth = sym(torch.diag(torch.tensor([0.5, 0.5, -0.5, -0.5], dtype=dt)))
G_init = torch.stack(
    [
        spd.matrix_exp.apply(
            (1.05 * U_a if cls_v[i] == 0 else -1.05 * U_a)
            + 0.30 * sym(torch.randn(D_M, D_M, dtype=dt))
        )
        for i in range(N_V)
    ]
)

g_ric, e_ric, in_ric, cr_ric = evolve_metrics(G_init, src_v, dst_v, beta=2.5)
_, e_iso, in_iso, cr_iso = evolve_metrics(G_init, src_v, dst_v, beta=0.0)
assert bool(np.all(np.diff(e_ric) <= 1e-9))
assert bool(np.all(np.diff(e_iso) <= 1e-9))
assert bool((torch.linalg.eigvalsh(g_ric) > 0).all())
bridge = torch.tensor(cls_v)[src_v] != torch.tensor(cls_v)[dst_v]
d_bridge = spd.airm_distance(g_ric[src_v[bridge]], g_ric[dst_v[bridge]])

# Check the continuous-time identity dE/dt = -sum tr(G^½ Φ G^-½ Φ) at t = 0
beta_c = 2.5
g_req = G_init.clone().requires_grad_(True)
d2_req = spd.airm_distance(g_req[src_v], g_req[dst_v]) ** 2
e_req = (1.0 - torch.exp(-beta_c * d2_req)).sum() / (4.0 * beta_c)
(grad_e,) = torch.autograd.grad(e_req, g_req)
ric_0, _ = spd_ricci_operator(G_init, src_v, dst_v, beta=beta_c)
de_dt = -(grad_e * ric_0).sum()
rt, inv_rt = spd.matrix_sqrt_inv.apply(G_init)
whitened = inv_rt[src_v] @ G_init[dst_v] @ inv_rt[src_v]
r_edge = spd.matrix_log.apply(sym(whitened))
w_edge = torch.exp(-beta_c * d2_req.detach())[:, None, None]
phi = torch.zeros_like(G_init).index_add_(0, src_v, w_edge * r_edge)
rate = -torch.einsum("nab,nbc,ncd,nda->", rt, phi, inv_rt, phi)
assert torch.isclose(de_dt, rate) and rate <= -(phi**2).sum()

# Two limits: a long run at moderate beta, and an oversized Euler step
_, _, _, cr_long = evolve_metrics(G_init, src_v, dst_v, 1.2, n_steps=200)
_, e_big, _, _ = evolve_metrics(G_init, src_v, dst_v, 0.0, eps=0.4)
print(
    f"β=2.5: E_β {e_ric[0]:.2f} -> {e_ric[-1]:.2f} | "
    f"within {in_ric[0]:.2f} -> {in_ric[-1]:.2f}\n"
    f"  cross {cr_ric[0]:.2f} -> {cr_ric[-1]:.2f}\n"
    f"β=0.0: E_0 {e_iso[0]:.1f} -> {e_iso[-1]:.2f} | "
    f"within {in_iso[0]:.2f} -> {in_iso[-1]:.2f}\n"
    f"  cross {cr_iso[0]:.2f} -> {cr_iso[-1]:.2f}\n"
    f"β=2.5, closest cross-class edge after 20 steps: {d_bridge.min():.2f}\n"
    f"β=2.5, dE/dt at t=0: {de_dt:.4f} (formula {rate:.4f})\n"
    f"β=1.2, cross after 20 / 200 steps: "
    f"{cr_long[20]:.2f} / {cr_long[-1]:.2f}\n"
    f"β=0.0, ε=0.4: E_0 {e_big[0]:.0f} -> {e_big[1]:.0f} in one step"
)
figures.plot_metric_evolution_vs_oversmoothing(
    np.arange(len(cr_ric)), cr_ric, in_ric, cr_iso, in_iso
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

beta_frames = []
for b_cur in (0.0, 0.4, 1.2, 2.5, 4.0, 6.0):
    bf = float(b_cur)
    g_end, e_tr, in_tr, cr_tr = evolve_metrics(G_init, src_v, dst_v, beta=bf)
    logs_end = spd.matrix_log.apply(g_end)
    x_proj = (logs_end * U_a).sum(dim=(-1, -2)).numpy()
    y_proj = (logs_end * V_orth).sum(dim=(-1, -2)).numpy()
    pts_2d = np.column_stack([x_proj, y_proj])
    if cr_tr[-1] < 0.5 * cr_tr[0]:
        reg = "Both classes merged"
    elif in_tr[-1] < 0.9 * in_tr[0]:
        reg = "Within-class smoothing, gap kept"
    else:
        reg = "Nearly frozen (gate shuts diffusion)"
    beta_frames.append(
        dict(
            beta=bf,
            c0=np.round(pts_2d[:8], 3).tolist(),
            c1=np.round(pts_2d[8:], 3).tolist(),
            e_start=float(e_tr[0]),
            e_end=float(e_tr[-1]),
            within_0=float(in_tr[0]),
            within_d=float(in_tr[-1]),
            cross_d=float(cr_tr[-1]),
            regime=reg,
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
    lg = ev.clamp_min(floor).log()
    ladder = delta * torch.arange(mat.shape[-1], dtype=mat.dtype)
    ev_out = torch.where(lg > 0.0, lg, ladder.expand_as(lg)).exp()
    return sym((vc * ev_out.unsqueeze(-2)) @ vc.mT)


######################################################################
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for checking the O(η²) heat limit and the TGReLU spectral gap</summary>

torch.manual_seed(5)
N_L, D_L = 8, 3
adj_l = torch.zeros((N_L, N_L), dtype=dt)
for i in range(N_L):
    for off in (1, 2):
        j = (i + off) % N_L
        adj_l[i, j] = adj_l[j, i] = 1.0
src_l, dst_l = torch.where(adj_l > 0)
L_lap = torch.diag(adj_l.sum(1)) - adj_l
H_pert = sym(torch.randn(N_L, D_L, D_L, dtype=dt))
LH_heat = torch.einsum("ij,jab->iab", L_lap, H_pert)

etas = [0.006, 0.012, 0.025, 0.050, 0.100]
lin_errs = []
for et in etas:
    g_et = spd.matrix_exp.apply(et * H_pert)
    ric_et, _ = spd_ricci_operator(g_et, src_l, dst_l, beta=2.0)
    lin_errs.append(float(torch.linalg.norm(ric_et - et * LH_heat).item()))

slope_dt = np.log(lin_errs[2] / lin_errs[0]) / np.log(etas[2] / etas[0])
assert 1.93 < slope_dt < 2.08

Q_rot = spd.orthogonal_polar_factor(torch.randn(4, 4, dtype=dt))
M_sub = spd.matrix_exp.apply(
    torch.diag(torch.tensor([-0.7, -0.4, -0.1, 1.25], dtype=dt))
)
X_deg = sym(Q_rot @ M_sub @ Q_rot.mT)
deltas = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.625, 0.70, 0.80]
gaps_tg, gaps_re = [], []
ev_raw, _ = torch.linalg.eigh(X_deg)
# ReEig with threshold 1 clamps where TGReLU does, at log-eigenvalue 0
ev_re = torch.linalg.eigvalsh(spd.clamp_eigvals.apply(X_deg, 1.0))
gap_re_val = float(torch.pdist(ev_re.unsqueeze(1)).min().item())
for dl in deltas:
    out_tg = tgrelu_spd(X_deg, delta=dl)
    ev_t, _ = torch.linalg.eigh(out_tg)
    gaps_tg.append(float(torch.pdist(ev_t.unsqueeze(1)).min().item()))
    gaps_re.append(gap_re_val)


# Compare backward passes on distinct and on repeated *input* eigenvalues
def grad_norm(rectify, mat):
    x_req = mat.clone().requires_grad_(True)
    (rectify(x_req) * G_init[0]).sum().backward()
    return float(torch.linalg.norm(x_req.grad).item())


def reeig_at_one(mat):
    return spd.clamp_eigvals.apply(mat, 1.0)


X_rep = torch.diag(torch.tensor([0.5, 0.5, 2.0, 3.0], dtype=dt))
g_tg = [grad_norm(tgrelu_spd, x) for x in (X_deg, X_rep)]
g_re = [grad_norm(reeig_at_one, x) for x in (X_deg, X_rep)]
assert np.isfinite([*g_re, g_tg[0]]).all() and not np.isfinite(g_tg[1])
assert gap_re_val < 1e-12 and gaps_tg[deltas.index(0.625)] < 1e-12

######################################################################
# .. raw:: html
#
#    </details>

print(
    f"Heat-limit linearization slope: {slope_dt:.3f} (theory = 2.000)\n"
    f"Min output gap: TGReLU = {gaps_tg[2]:.4f} (Δ=0.2), "
    f"{gaps_tg[6]:.0e} (Δ=0.625)\n"
    f"  ReEig (threshold 1) = {gap_re_val:.1e}\n"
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
# log-tangent coordinates (:func:`~spd_learn.functional.matrix_log` +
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

rng_w = np.random.default_rng(17)
N_N, N_CL, F_DIM, D_S = 60, 3, 12, 4
cls_rep = np.repeat(np.arange(N_CL), N_N // N_CL)
y_lbl = torch.tensor(cls_rep, dtype=torch.long)
e_web, same_e, tot_e = [], 0, 0
for i in range(N_N):
    for j in range(i + 1, N_N):
        is_same = int(y_lbl[i] == y_lbl[j])
        if rng_w.uniform() < (0.05 if is_same else 0.14):
            e_web.extend([(i, j), (j, i)])
            same_e += is_same
            tot_e += 1
hom_ratio = same_e / tot_e
src_n = torch.tensor([e[0] for e in e_web], dtype=torch.long)
dst_n = torch.tensor([e[1] for e in e_web], dtype=torch.long)

tr_mask = torch.arange(0, N_N, 2)
te_mask = torch.arange(1, N_N, 2)


# Does the Ricci operator commute with a change of frame W?
def frame_mismatch(w_g):
    ric_g, _ = spd_ricci_operator(G_init, src_v, dst_v)
    g_w = spd.bimap_transform(G_init, w_g)
    ric_w, _ = spd_ricci_operator(g_w, src_v, dst_v)
    pulled = spd.bimap_transform(ric_w, torch.linalg.inv(w_g))
    norm = torch.linalg.norm
    return float(norm(pulled - ric_g) / norm(ric_g))


W_shear = torch.eye(4, dtype=dt)
W_shear[0, 1] = 0.07
err_rot, err_shear = frame_mismatch(Q_rot), frame_mismatch(W_shear)
assert err_rot < 1e-10 and err_shear > 1e-3
print(f"Ric mismatch: rotation {err_rot:.0e} | shear {100 * err_shear:.2f}%")


def train_graph_model(seed, beta_val, eps=0.12, use_spd=True, epochs=70):
    """Train on one feature/initialization seed; eps=0 sends no messages."""
    torch.manual_seed(seed)
    mu_cl = 1.15 * torch.randn(N_CL, F_DIM, dtype=dt)
    X_node = mu_cl[y_lbl] + 0.85 * torch.randn(N_N, F_DIM, dtype=dt)
    proj_in = nn.Linear(F_DIM, D_S * D_S, dtype=dt)
    gauge_p = nn.Parameter(torch.zeros(2, D_S, D_S, dtype=dt))
    n_hidden = D_S * (D_S + 1) // 2 if use_spd else D_S * D_S
    clf = nn.Linear(n_hidden, N_CL, dtype=dt)
    params = list(proj_in.parameters()) + [gauge_p] + list(clf.parameters())
    opt = torch.optim.Adam(params, lr=0.04, weight_decay=5e-4)
    i_d = torch.eye(D_S, dtype=dt)
    a_gcn = torch.eye(N_N, dtype=dt)
    a_gcn[src_n, dst_n] = 1.0
    d_inv = a_gcn.sum(1).pow(-0.5)
    p_gcn = d_inv[:, None] * a_gcn * d_inv[None, :]
    te_accs, gates, n_indefinite, g_lat_last = [], [], 0, None

    # Pass k evaluates the parameters after k updates, for k = 0, ..., epochs
    for epoch in range(epochs + 1):
        opt.zero_grad()
        gate_max = 0.0
        if use_spd:
            t_0 = sym(proj_in(X_node).reshape(N_N, D_S, D_S))
            g_cur = spd.matrix_exp.apply(t_0)
            for l_i in range(2):
                w_g = i_d + 0.08 * torch.tanh(gauge_p[l_i])
                g_lat = spd.bimap_transform(g_cur, w_g)
                ric_l, d2 = spd_ricci_operator(g_lat, src_n, dst_n, beta_val)
                g_step = g_lat - eps * ric_l
                gate_max = max(
                    gate_max, float(torch.exp(-beta_val * d2.detach().min()))
                )
                ev_min = torch.linalg.eigvalsh(g_step.detach())[:, 0]
                n_indefinite += int((ev_min <= 0).sum())
                g_act = tgrelu_spd(g_step, delta=0.2)
                g_cur = spd.bimap_transform(g_act, torch.linalg.inv(w_g))
            g_lat_last = g_cur.detach()
            logits = clf(spd.sym_to_upper(spd.matrix_log.apply(g_cur)))
        else:
            h_1 = F.relu(p_gcn @ proj_in(X_node))
            logits = clf(p_gcn @ h_1)
        pred_te = logits[te_mask].argmax(dim=-1)
        acc = float((pred_te == y_lbl[te_mask]).float().mean().item())
        te_accs.append(100.0 * acc)
        gates.append(gate_max)
        if epoch < epochs:
            loss = F.cross_entropy(logits[tr_mask], y_lbl[tr_mask])
            loss.backward()
            opt.step()
    n_updates = 2 * N_N * (epochs + 1)  # two layers, every node, every pass
    stats = dict(gate=gates, indefinite=100.0 * n_indefinite / n_updates)
    return np.array(te_accs), g_lat_last, stats


SEEDS = range(10)
runs_ricci = [train_graph_model(s, 12.0) for s in SEEDS]
runs_none = [train_graph_model(s, 12.0, eps=0.0) for s in SEEDS]
ISO_STEPS = (0.12, 0.012, 0.0012, 0.00012)
runs_iso = {}
for e in ISO_STEPS:
    runs_iso[e] = [train_graph_model(s, 0.0, eps=e) for s in SEEDS]
runs_gcn = [train_graph_model(s, 0.0, use_spd=False) for s in SEEDS]
acc_ricci = np.array([run[0] for run in runs_ricci])
acc_none = np.array([run[0] for run in runs_none])
acc_iso = np.array([run[0] for run in runs_iso[0.12]])
acc_gcn = np.array([run[0] for run in runs_gcn])

# Per-node homophilic neighbor fraction vs mean neighbor AIRM discrepancy
deg_n = torch.bincount(src_n, minlength=N_N).to(dt)
assert bool((deg_n > 0).all())
same_n = (y_lbl[src_n] == y_lbl[dst_n]).to(dt)


def node_mean(edge_vals):
    """Average the values on the edges of each node."""
    total = torch.zeros(N_N, dtype=dt).index_add_(0, src_n, edge_vals)
    return (total / deg_n).numpy()


def neighbor_tension(g_learned):
    return node_mean(spd.airm_distance(g_learned[src_n], g_learned[dst_n]))


hom_node = node_mean(same_n)
corr_ricci, corr_none = (
    np.corrcoef([hom_node, *(neighbor_tension(r[1]) for r in runs)])[0, 1:]
    for runs in (runs_ricci, runs_none)
)

######################################################################
# .. raw:: html
#
#    </details>


def mean_sd(vals):
    return f"{np.mean(vals):.1f} ± {np.std(vals, ddof=1):.1f}%"


def indefinite(runs):
    return f"{np.mean([run[2]['indefinite'] for run in runs]):.0f}%"


gate_all = np.array([run[2]["gate"] for run in runs_ricci])
print(
    f"Graph homophily = {hom_ratio:.3f}\n"
    f"Final test accuracy, mean ± SD over {len(SEEDS)} seeds:\n"
    f"  SPD Ricci (β=12): {mean_sd(acc_ricci[:, -1])}\n"
    f"  Same network, no messages: {mean_sd(acc_none[:, -1])}\n"
    f"  Isotropic SPD (β=0): {mean_sd(acc_iso[:, -1])}\n"
    f"  GCN: {mean_sd(acc_gcn[:, -1])}\n"
    f"Isotropic SPD by step size (updates off the cone in the whole run):"
)
for e, runs in runs_iso.items():
    accs = [run[0][-1] for run in runs]
    print(f"  ε={e}: {mean_sd(accs)} ({indefinite(runs)})")
print(
    f"  Ricci, ε=0.12, for comparison: ({indefinite(runs_ricci)})\n"
    f"Largest gap, Ricci vs no messages, in points:\n"
    f"  any epoch {np.abs(acc_ricci - acc_none).max():.1f} | "
    f"last epoch {np.abs(acc_ricci - acc_none)[:, -1].max():.1f}\n"
    f"Largest gate weight: {gate_all.max():.2f} in training, "
    f"{gate_all[:, 20:].max():.0e} after 20 updates,\n"
    f"  {gate_all[:, -1].max():.0e} in the trained networks\n"
    f"Homophily vs tension r (seed 0: {corr_ricci[0]:.2f}):\n"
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
    neighbor_tension(runs_ricci[0][1]),
)
plt.show()

######################################################################
# **Figure 3.** Left: Held-out accuracy on a disassortative 3-class graph
# (homophily ``0.145``), mean and SD over ten seeds (band cut at 100%). After 70
# updates, **SPD Ricci Flow** (:math:`\beta = 12`) reaches ``98.0 ± 2.3%``. The
# same network without messages reaches ``97.7 ± 3.2%``; no seed differs by more
# than ``3.3`` points, one test node. At the same step :math:`\epsilon = 0.12`,
# isotropic SPD diffusion reaches ``81.7 ± 8.6%``, and the Euclidean GCN
# ``73.0 ± 9.7%``. Right: Mean neighbor AIRM discrepancy
# :math:`\bar{\delta}_{\mathrm{AI}}(i)` against the same-class neighbor
# fraction for seed 0 (:math:`r = -0.23`).
#
# **The messages add almost nothing on this task.** The features alone separate
# the classes. The gate lets some messages through early in training (weights up
# to ``0.61``), but it is shut after 20 updates, and no edge weight exceeds
# ``2e-29`` in the trained networks. The edges do carry label information
# (classes avoid each other), but it does not improve the accuracy here, so the
# experiment shows that the gate can *ignore* neighbors, not that it learns from
# them.
#
# **The gap to isotropic diffusion depends on the step size.** At
# :math:`\epsilon = 0.12`, ``90%`` of the isotropic updates during the run leave
# the SPD cone and must be repaired by ``TGReLU``, against ``0%`` for the gated
# flow. With :math:`\epsilon = 0.012` isotropic diffusion reaches
# ``94.3 ± 5.0%``. With :math:`\epsilon = 0.00012` no update leaves the cone, but
# it hardly mixes neighbors, and it reaches ``98.0 ± 2.3%`` like the gated flow.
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
