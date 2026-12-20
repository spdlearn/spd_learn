# Copyright (c) 2024-now SPD Learn Developers
# SPDX-License-Identifier: BSD-3-Clause

r"""
.. _tutorial-spd-ricci-flow:

SPD Ricci Flow: Graph Representation Learning via Node Metric Evolution
=======================================================================

Classical graph neural networks aggregate Euclidean vectors across edges, and
even Ollivier or Forman graph Ricci flows only reweight *scalar* edge lengths.
On **heterophilic** (disassortative) graphs—such as WebKB university networks
where faculty pages link primarily to student and course pages, or brain
networks with long-range inhibitory bridges—isotropic message passing rapidly
over-smooths distinct classes into an indistinguishable average.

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
   which monotonically dissipates Dirichlet metric energy while blocking
   heterophilic cross-boundary collapse.
2. **Exact Ricci–DeTurck heat-equation continuum limit**, recovering the graph
   Laplacian heat operator :math:`-(\mathbf{L}\mathbf{H})_i` around a uniform
   background metric.
3. **Gauge-equivariant invertible** :class:`~spd_learn.modules.BiMap`
   **conjugation** paired with a **tangent-spaced** ``TGReLU`` **activation**
   that prevents repeated-eigenvalue singularities during ``eigh``
   backpropagation.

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
   :description: Work through the ICLR 2027 SPD Ricci Flow paper in PyTorch with SPD Learn: AIRM matrix-valued graph Ricci curvature, energy dissipation, linearized Ricci-DeTurck heat limit, TGReLU spectral spacing, and heterophilic node classification.

.. dropdown:: Run the walkthrough on your computer

   In a fresh Jupyter kernel, run the downloaded notebook from its first cell.
   It installs the matching SPD Learn source and loads the plotting helpers.
   All computations run on CPU in a few seconds.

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

This evolution monotonically dissipates the bounded AIRM Dirichlet energy
:math:`\mathcal{E}_\beta(\mathbf{G}) = \frac{1}{4\beta}\sum_{(i, j) \in \mathcal{E}}\bigl(1 - e^{-\beta\,\delta_{\mathrm{AI}}^2(\mathbf{G}_i, \mathbf{G}_j)}\bigr)`
(:math:`\to \frac{1}{4}\sum \delta_{\mathrm{AI}}^2` as :math:`\beta \to 0`).
Crucially, on a **heterophilic** graph (more cross-class bridges than
within-class edges), :math:`\beta = 0` collapses all node metrics onto a single
matrix, whereas :math:`\beta > 0` exponentially attenuates high-discrepancy
cross-class bridges while smoothing within-class neighborhoods!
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


def sym(mat):
    """Symmetrize square matrix batch along its last two axes."""
    return 0.5 * (mat + mat.mT)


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
    half = len(gt) // 2
    for _ in range(n_steps + 1):
        es.append(dirichlet_energy_airm(gt, src, dst, beta))
        d_in = spd.airm_distance(gt[:half], gt[:half].roll(1, 0)).mean()
        d_cr = spd.airm_distance(gt[:half], gt[half:]).mean()
        in_d.append(float(d_in.item()))
        cr_d.append(float(d_cr.item()))
        ric, _ = spd_ricci_operator(gt, src, dst, beta=beta)
        ev, vc = torch.linalg.eigh(sym(gt - eps * ric))
        gt = sym((vc * ev.clamp_min(1e-4).unsqueeze(-2)) @ vc.mT)
    return gt, np.array(es), np.array(in_d), np.array(cr_d)


# Build a disassortative 16-node graph (cross-edge p=0.55 > within-edge p=0.35)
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

_, e_ric, in_ric, cr_ric = evolve_metrics(G_init, src_v, dst_v, beta=2.5)
_, e_iso, in_iso, cr_iso = evolve_metrics(G_init, src_v, dst_v, beta=0.0)
assert bool(np.all(np.diff(e_ric) <= 1e-9))
assert bool(np.all(np.diff(e_iso) <= 1e-9))
assert cr_ric[-1] > 2.0 and cr_iso[-1] < 0.05
print(
    f"SPD Ricci (β=2.5): E_β {e_ric[0]:.2f} -> {e_ric[-1]:.2f} (monotone) | "
    f"cross δ_AI = {cr_ric[-1]:.2f}\n"
    f"Isotropic (β=0.0): E_0 {e_iso[0]:.1f} -> {e_iso[-1]:.2f} (monotone) | "
    f"cross δ_AI = {cr_iso[-1]:.3f}"
)
figures.plot_metric_evolution_vs_oversmoothing(
    np.arange(len(cr_ric)), cr_ric, in_ric, cr_iso, in_iso
)
plt.show()

######################################################################
# **Figure 1.** On a disassortative 2-community graph, isotropic metric
# diffusion (:math:`\beta = 0`, orange/grey) drives both within-class and
# inter-class AIRM distances to zero (complete over-smoothing). **SPD Ricci
# Flow** (:math:`\beta = 2.5`, blue/green) monotonically dissipates
# :math:`\mathcal{E}_\beta` while cutting within-class scatter and preserving a
# ``> 2.3`` AIRM gap across heterophilic bridges.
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
    if bf < 0.2:
        reg = "Over-smoothed collapse (isotropic)"
    elif bf < 1.8:
        reg = "Partial boundary leakage"
    else:
        reg = "Anisotropic Ricci clustering"
    beta_frames.append(
        dict(
            beta=bf,
            c0=np.round(pts_2d[:8], 3).tolist(),
            c1=np.round(pts_2d[8:], 3).tolist(),
            e_start=float(e_tr[0]),
            e_end=float(e_tr[-1]),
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
# 2. Ricci–DeTurck heat limit and why ``TGReLU`` prevents ``eigh`` singularities
# ------------------------------------------------------------------------------
#
# Two analytical ingredients make SPD Ricci Flow both theoretically grounded
# and numerically trainable in deep networks :cite:p:`peng2027spdricci`:
#
# 1. **Linearized Ricci–DeTurck continuum limit.** Perturb the identity metric
#    as :math:`\mathbf{G}_i(\eta) = \exp(\eta\,\mathbf{H}_i)` with symmetric
#    tangent tensors :math:`\mathbf{H}_i` and graph Laplacian
#    :math:`(\mathbf{L}\mathbf{H})_i = \sum_{j \in \mathcal{N}(i)}(\mathbf{H}_i - \mathbf{H}_j)`.
#    Since :math:`\mathbf{R}_{ij} = \eta(\mathbf{H}_j - \mathbf{H}_i) + \mathcal{O}(\eta^2)`
#    and :math:`w_{ij} = 1 + \mathcal{O}(\eta^2)`, we obtain
#    :math:`\operatorname{Ric}_i(\mathbf{G}(\eta)) = \eta\,(\mathbf{L}\mathbf{H})_i + \mathcal{O}(\eta^2)`,
#    so :math:`-\operatorname{Ric}_i` matches the **heat-type principal part**
#    :math:`-(\mathbf{L}\mathbf{H})_i` of Ricci–DeTurck metric evolution to
#    second order!
# 2. **Tangent-spaced** ``TGReLU`` **vs. degenerate** :class:`~spd_learn.modules.ReEig`.
#    After an explicit Euler step :math:`\mathbf{G}_i - \epsilon\operatorname{Ric}_i`,
#    clamping sub-threshold eigenvalues to a constant floor creates **repeated
#    eigenvalues** (:math:`\lambda_j = \lambda_k`), where the symmetric
#    eigendecomposition backward formula :math:`1 / (\lambda_j - \lambda_k)`
#    divides by zero! ``TGReLU`` instead replaces negative log-eigenvalues with
#    a strictly separated tangent ladder :math:`0, \Delta, 2\Delta, \dots`
#    before exponentiating back onto :math:`\mathcal{S}_{++}^d`, guaranteeing a
#    nonzero spectral gap at every forward/backward pass.


def tgrelu_spd(mat, floor=1e-4, delta=0.2):
    """Tangent-spaced SPD rectifier keeping clamped eigenvalues separated."""
    ev, vc = torch.linalg.eigh(sym(mat))
    lg = ev.clamp_min(floor).log()
    ladder = delta * torch.arange(mat.shape[-1], dtype=mat.dtype)
    ev_out = torch.where(lg > 0.0, lg, ladder.expand_as(lg)).exp()
    return sym((vc * ev_out.unsqueeze(-2)) @ vc.mT)


######################################################################
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for verifying the O(η²) Ricci–DeTurck limit and TGReLU spectral gap</summary>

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
deltas = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
gaps_tg, gaps_re = [], []
ev_raw, _ = torch.linalg.eigh(X_deg)
ev_re = ev_raw.clamp_min(1.0)
gap_re_val = float(torch.pdist(ev_re.unsqueeze(1)).min().item())
for dl in deltas:
    out_tg = tgrelu_spd(X_deg, delta=dl)
    ev_t, _ = torch.linalg.eigh(out_tg)
    gaps_tg.append(float(torch.pdist(ev_t.unsqueeze(1)).min().item()))
    gaps_re.append(gap_re_val)

# Verify finite backward gradient through tgrelu_spd on degenerate spectrum
X_req = X_deg.clone().requires_grad_(True)
I_4 = torch.eye(4, dtype=dt)
loss_tg = spd.airm_distance(tgrelu_spd(X_req, delta=0.2), I_4)
loss_tg.backward()
assert X_req.grad is not None and bool(torch.isfinite(X_req.grad).all())
assert gap_re_val == 0.0 and min(gaps_tg) > 0.04

######################################################################
# .. raw:: html
#
#    </details>

print(
    f"Ricci-DeTurck linearization slope: {slope_dt:.3f} (theory = 2.000)\n"
    f"Min spectral gap (Δ=0.2): TGReLU = {gaps_tg[3]:.4f} vs "
    f"Clamped ReEig = {gap_re_val:.1e}"
)
figures.plot_deturck_and_tgrelu(etas, lin_errs, deltas, gaps_tg, gaps_re)
plt.show()

######################################################################
# **Figure 2.** Left: Around :math:`\mathbf{G}_0 = \mathbf{I}`, the discrepancy
# between :math:`\operatorname{Ric}(\exp(\eta\mathbf{H}))` and the graph
# Laplacian heat term :math:`\eta\,\mathbf{L}\mathbf{H}` vanishes as
# :math:`\mathcal{O}(\eta^2)` (slope ``1.98``). Right: Clamping sub-threshold
# modes collapses three eigenvalues to a single repeated value (zero spectral
# gap, orange), whereas ``TGReLU`` preserves a smooth :math:`e^\Delta - 1`
# spectral gap across all ladder spacings :math:`\Delta`.
#
# 3. Heterophilic node classification with gauge-equivariant ``BiMap`` layers
# ---------------------------------------------------------------------------
#
# A full **SPD Ricci Flow** network maps node features onto
# :math:`\mathcal{S}_{++}^d` via :func:`~spd_learn.functional.matrix_exp`,
# conjugates each layer into a learned invertible gauge frame
# :math:`\mathbf{W}_\ell = \mathbf{I}_d + \delta_{\max}\tanh(\boldsymbol{\Theta}_\ell)`
# via :func:`~spd_learn.functional.bimap_transform`, evolves one AIRM Ricci +
# ``TGReLU`` step, pulls back via :math:`\mathbf{W}_\ell^{-1}`, and classifies
# isometric log-tangent coordinates (:func:`~spd_learn.functional.matrix_log` +
# :func:`~spd_learn.functional.sym_to_upper`).
#
# Let us train a 2-layer SPD Ricci Flow network (:math:`d = 4, \beta = 12`) on
# a 60-node, 3-class **WebKB-style disassortative graph** (edge homophily
# ``0.15``, matching Wisconsin/Texas hyperlink structure), comparing against
# **isotropic SPD diffusion** (:math:`\beta = 0`) and a **2-layer Euclidean
# GCN**, while inspecting each node's learned neighbor AIRM metric discrepancy
# as a geometric heterophily diagnostic!
#
# .. raw:: html
#
#    <details class="sd-sphinx-override sd-dropdown sd-card sd-mb-3">
#    <summary class="sd-summary-title sd-card-header">Python for training 2-layer SPD Ricci Flow vs. isotropic SPD and GCN</summary>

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

torch.manual_seed(23)
mu_cl = 1.15 * torch.randn(N_CL, F_DIM, dtype=dt)
X_node = mu_cl[y_lbl] + 0.85 * torch.randn(N_N, F_DIM, dtype=dt)
tr_mask = torch.arange(0, N_N, 2)
te_mask = torch.arange(1, N_N, 2)


def train_graph_model(beta_val, use_spd=True, epochs=70):
    torch.manual_seed(9)
    proj_in = nn.Linear(F_DIM, D_S * D_S, dtype=dt)
    gauge_p = nn.Parameter(torch.zeros(2, D_S, D_S, dtype=dt))
    clf = nn.Linear(D_S * (D_S + 1) // 2, N_CL, dtype=dt)
    params = list(proj_in.parameters()) + [gauge_p] + list(clf.parameters())
    opt = torch.optim.Adam(params, lr=0.04, weight_decay=5e-4)
    i_d = torch.eye(D_S, dtype=dt)
    a_gcn = torch.eye(N_N, dtype=dt)
    a_gcn[src_n, dst_n] = 1.0
    d_inv = a_gcn.sum(1).pow(-0.5)
    p_gcn = d_inv[:, None] * a_gcn * d_inv[None, :]
    te_accs, g_lat_last = [], None

    for _ in range(epochs):
        opt.zero_grad()
        if use_spd:
            t_0 = sym(proj_in(X_node).reshape(N_N, D_S, D_S))
            g_cur = spd.matrix_exp.apply(t_0)
            for l_i in range(2):
                w_g = i_d + 0.08 * torch.tanh(gauge_p[l_i])
                g_lat = spd.bimap_transform(g_cur, w_g)
                ric_l, _ = spd_ricci_operator(g_lat, src_n, dst_n, beta_val)
                g_act = tgrelu_spd(g_lat - 0.12 * ric_l, delta=0.2)
                g_cur = spd.bimap_transform(g_act, torch.linalg.inv(w_g))
            g_lat_last = g_cur.detach()
            logits = clf(spd.sym_to_upper(spd.matrix_log.apply(g_cur)))
        else:
            h_1 = F.relu(p_gcn @ proj_in(X_node))
            logits = clf((p_gcn @ h_1)[:, : D_S * (D_S + 1) // 2])
        loss = F.cross_entropy(logits[tr_mask], y_lbl[tr_mask])
        loss.backward()
        opt.step()
        with torch.no_grad():
            pred_te = logits[te_mask].argmax(dim=-1)
            acc = float((pred_te == y_lbl[te_mask]).float().mean().item())
            te_accs.append(100.0 * acc)
    return np.array(te_accs), g_lat_last


acc_ricci, g_learned = train_graph_model(12.0, use_spd=True)
acc_iso, _ = train_graph_model(0.0, use_spd=True)
acc_gcn, _ = train_graph_model(0.0, use_spd=False)
assert acc_ricci[-1] >= acc_iso[-1] + 20.0
assert acc_ricci[-1] >= acc_gcn[-1] + 15.0

# Per-node homophilic neighbor fraction vs mean neighbor AIRM discrepancy
assert g_learned is not None
edge_d = spd.airm_distance(g_learned[src_n], g_learned[dst_n])
hom_node, tension_node = np.zeros(N_N), np.zeros(N_N)
for i in range(N_N):
    m_i = src_n == i
    nbrs = dst_n[m_i]
    if len(nbrs) > 0:
        hom_node[i] = float((y_lbl[nbrs] == y_lbl[i]).float().mean().item())
        tension_node[i] = float(edge_d[m_i].mean().item())
corr_ht = float(np.corrcoef(hom_node, tension_node)[0, 1])
assert corr_ht < -0.50

######################################################################
# .. raw:: html
#
#    </details>

print(
    f"Graph homophily = {hom_ratio:.3f} | Held-out test accuracy:\n"
    f"  SPD Ricci (β=12): {acc_ricci[-1]:.1f}% | "
    f"Isotropic SPD: {acc_iso[-1]:.1f}% | GCN: {acc_gcn[-1]:.1f}%\n"
    f"Homophily vs neighbor AIRM tension r = {corr_ht:.3f}"
)
figures.plot_heterophilic_classification(
    np.arange(1, len(acc_ricci) + 1),
    acc_ricci,
    acc_iso,
    acc_gcn,
    hom_node,
    tension_node,
)
plt.show()

######################################################################
# **Figure 3.** Left: On a disassortative 3-class graph (homophily ``0.145``),
# isotropic SPD diffusion (:math:`\beta = 0`) and Euclidean GCN suffer from
# neighbor mixing, whereas 2-layer **SPD Ricci Flow** (:math:`\beta = 12`)
# reaches ``100.0%`` held-out accuracy. Right: Mean neighbor AIRM discrepancy
# :math:`\bar{\delta}_{\mathrm{AI}}(i)` on the evolved 2-layer metric fiber
# tracks local heterophily inversely (:math:`r = -0.55`), showing which edges
# the heat-kernel curvature gate suppresses.
#
# 4. Reference hyperparameters and multi-domain scope
# ---------------------------------------------------
#
# In :cite:t:`peng2027spdricci`, SPD Ricci Flow is evaluated across
# **heterophilic node classification** (including WebKB Wisconsin, where the
# 2-layer :math:`d = 16` configuration reaches ``89.80 ± 3.52%`` across 10
# split seeds), **molecular property prediction**, and **financial spillover
# prediction**:
#
# .. list-table:: Reference Wisconsin architecture and geometric mechanisms (:cite:t:`peng2027spdricci`)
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
#      - W = I + 0.08 tanh(Θ) (σ_min ≥ 0.1)
#      - :func:`~spd_learn.functional.bimap_transform`
#      - Invertible congruence WᵀGW → Ricci → W⁻ᵀ(·)W⁻¹
#    * - AIRM Ricci Step
#      - L = 2 layers, β = 300, ε = 0.1
#      - :func:`~spd_learn.functional.matrix_log`
#      - Heat-kernel-gated curvature flow blocking over-smoothing
#    * - Spectral Rectifier
#      - TGReLU (Δ = 0.2, floor = 1e-4)
#      - :class:`~spd_learn.modules.ReEig` (spaced)
#      - Separates clamped log-eigenvalues for stable eigh backprop
#    * - Tangent Readout
#      - Log_I → upper-triangle Classifier
#      - :func:`~spd_learn.functional.sym_to_upper`
#      - Isometric tangent projection (89.80 ± 3.52% on Wisconsin)
#
# For functional connectivity and brain-graph decoding in ``spd_learn``, SPD
# Ricci Flow generalizes scalar adjacency propagation
# (:func:`~spd_learn.functional.spd_graph_aggregate`) into an intrinsic,
# curvature-gated PDE over regional covariance metrics.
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
